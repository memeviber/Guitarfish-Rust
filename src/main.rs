//! Guitarfish native Rust UCI executable.
mod board;
mod eval_stack;
mod features;
mod magics;
mod model;
mod search;
mod see;
mod simd;

use cozy_chess::util::parse_uci_move;
use cozy_chess::{Board, Color, Move};
use model::Model;
use search::{format_move, Limits, SearchState, Table};
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    mpsc, Arc,
};
use std::thread;
use std::time::Instant;

const VERSION: &str = "0.4.0-rust";

fn say(text: impl AsRef<str>) {
    println!("{}", text.as_ref());
    let _ = io::stdout().flush();
}

fn exe_dir() -> PathBuf {
    std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf))
        .unwrap_or_else(|| PathBuf::from("."))
}

fn scan_dir_for_gfnet(dir: &Path) -> Option<PathBuf> {
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_file()
                && p.extension()
                    .is_some_and(|e| e.eq_ignore_ascii_case("gfnet"))
            {
                return Some(p);
            }
        }
    }
    None
}

fn resolve_model_path(path_str: &str) -> PathBuf {
    let trimmed = path_str.trim();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("default")
        || trimmed.eq_ignore_ascii_case("embedded")
        || trimmed == "<empty>"
    {
        return PathBuf::from("embedded");
    }

    let p = PathBuf::from(trimmed);
    if p.is_file() {
        return p;
    }
    if p.extension().is_none() {
        let with_ext = p.with_extension("gfnet");
        if with_ext.is_file() {
            return with_ext;
        }
    }

    let from_exe = exe_dir().join(trimmed);
    if from_exe.is_file() {
        return from_exe;
    }
    if from_exe.extension().is_none() {
        let with_ext = from_exe.with_extension("gfnet");
        if with_ext.is_file() {
            return with_ext;
        }
    }

    let candidate_dirs = [
        PathBuf::from("."),
        exe_dir(),
        PathBuf::from("models"),
        exe_dir().join("models"),
    ];

    if let Some(fname) = p.file_name() {
        for dir in &candidate_dirs {
            let candidate = dir.join(fname);
            if candidate.is_file() {
                return candidate;
            }
            let candidate_ext = candidate.with_extension("gfnet");
            if candidate_ext.is_file() {
                return candidate_ext;
            }
        }
    }

    for dir in &candidate_dirs {
        if let Some(found) = scan_dir_for_gfnet(dir) {
            say(format!(
                "info string Auto-discovered NNUE: {}",
                found.display()
            ));
            return found;
        }
    }

    PathBuf::from("embedded")
}

fn parse_args() -> Option<String> {
    let mut eval_file = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--model" => {
                eprintln!("--model is no longer supported; V9 is the only available model. Use --eval PATH.gfnet.");
                std::process::exit(2);
            }
            "--eval" | "--network" => eval_file = args.next(),
            "--help" | "-h" => {
                eprintln!("Guitarfish native UCI {VERSION}\n  --eval PATH.gfnet\nV9 is the only supported model. UCI EvalFile can load another V9 network.");
                std::process::exit(0);
            }
            _ => eprintln!("Unknown argument: {arg}"),
        }
    }
    eval_file
}

#[inline]
fn parse_move_flex(board: &Board, move_str: &str, chess960: bool) -> Result<Move, ()> {
    if chess960 {
        if let Ok(mv) = move_str.parse::<Move>() {
            if board.is_legal(mv) {
                return Ok(mv);
            }
        }
    }
    let mv = parse_uci_move(board, move_str).map_err(|_| ())?;
    if board.is_legal(mv) {
        Ok(mv)
    } else {
        Err(())
    }
}

fn parse_position(command: &str, chess960: bool) -> Result<(Board, Vec<u64>), String> {
    let args: Vec<&str> = command.split_whitespace().collect();
    if args.len() < 2 {
        return Err("Expected position startpos|fen".into());
    }
    let mut i = 2;
    let mut board = if args[1] == "startpos" {
        Board::default()
    } else if args[1] == "fen" {
        let mut fen = Vec::new();
        while i < args.len() && args[i] != "moves" {
            fen.push(args[i]);
            i += 1;
        }
        if fen.len() < 4 {
            return Err("FEN requires at least four fields".into());
        }
        if fen.len() == 4 {
            fen.push("0");
            fen.push("1");
        } else if fen.len() == 5 {
            fen.push("1");
        }
        fen.join(" ")
            .parse::<Board>()
            .map_err(|e| format!("FEN: {e}"))?
    } else {
        return Err("Expected position startpos|fen".into());
    };
    if i < args.len() && args[i] == "moves" {
        i += 1;
    } else if i < args.len() {
        return Err("Unexpected token after FEN".into());
    }
    let mut hashes = vec![search::repetition_key(&board)];
    for move_str in &args[i..] {
        let mv = parse_move_flex(&board, move_str, chess960)
            .map_err(|_| format!("Illegal/bad UCI move: {move_str}"))?;
        board.play_unchecked(mv);
        hashes.push(search::repetition_key(&board));
    }
    Ok((board, hashes))
}

fn option_parts(cmd: &str) -> Option<(String, String)> {
    let v = cmd.trim().strip_prefix("setoption")?.trim();
    let v = v.strip_prefix("name ")?;
    let (name, value) = v.split_once(" value ").unwrap_or((v, ""));
    Some((name.trim().to_ascii_lowercase(), value.trim().to_string()))
}

fn parse_go(cmd: &str, board: &Board, overhead: u64, chess960: bool, threads: usize) -> Limits {
    let mut l = Limits::default();
    l.chess960 = chess960;
    l.threads = threads;
    let mut wtime = None;
    let mut btime = None;
    let mut winc = 0u64;
    let mut binc = 0u64;
    let mut movestogo = 0u64;
    let args: Vec<&str> = cmd.split_whitespace().collect();
    let mut i = 1;
    while i < args.len() {
        let name = args[i];
        if name == "infinite" || name == "ponder" {
            l.infinite = true;
            i += 1;
            continue;
        }
        if name == "searchmoves" {
            i += 1;
            let mut root = Vec::new();
            while i < args.len() {
                if [
                    "wtime",
                    "btime",
                    "winc",
                    "binc",
                    "movestogo",
                    "depth",
                    "nodes",
                    "mate",
                    "movetime",
                    "infinite",
                    "ponder",
                    "searchmoves",
                ]
                .contains(&args[i])
                {
                    break;
                }
                if let Ok(m) = parse_move_flex(board, args[i], chess960) {
                    if !root.contains(&m) {
                        root.push(m);
                    }
                }
                i += 1;
            }
            l.root_moves = Some(root);
            continue;
        }
        if i + 1 >= args.len() {
            break;
        }
        let value = args[i + 1].parse::<u64>().unwrap_or(0);
        match name {
            "depth" => l.depth = Some(value.clamp(1, 126) as u8),
            "mate" => l.depth = Some(value.saturating_mul(2).clamp(1, 126) as u8),
            "movetime" => l.movetime_ms = Some(value.saturating_sub(overhead).clamp(1, 86_400_000)),
            "nodes" => l.nodes = Some(value.max(1)),
            "wtime" => wtime = Some(value),
            "btime" => btime = Some(value),
            "winc" => winc = value,
            "binc" => binc = value,
            "movestogo" => movestogo = value,
            _ => (),
        }
        i += 2;
    }
    if l.movetime_ms.is_none() && !l.infinite {
        let remaining = if board.side_to_move() == Color::White {
            wtime
        } else {
            btime
        };
        let increment = if board.side_to_move() == Color::White {
            winc
        } else {
            binc
        };
        if let Some(rem) = remaining {
            let (soft, hard) = search::clock_budget(
                rem.min(86_400_000),
                increment.min(86_400_000),
                overhead,
                movestogo,
            );
            l.soft_ms = Some(soft);
            l.hard_ms = Some(hard);
        }
    }
    l
}

fn perft(board: &Board, depth: u8) -> u64 {
    if depth == 0 {
        return 1;
    }
    if depth == 1 {
        let mut nodes = 0;
        board.generate_moves(|moves| {
            nodes += moves.len() as u64;
            false
        });
        return nodes;
    }
    let mut total = 0;
    board.generate_moves(|moves| {
        for mv in moves {
            let mut child = board.clone();
            child.play_unchecked(mv);
            total += perft(&child, depth - 1);
        }
        false
    });
    total
}

fn perft_command(board: &Board, depth: u8, chess960: bool) {
    let mut total = 0u64;
    board.generate_moves(|moves| {
        for mv in moves {
            let mut b = board.clone();
            b.play_unchecked(mv);
            let nodes = perft(&b, depth.saturating_sub(1));
            say(format!("{}: {}", format_move(board, mv, chess960), nodes));
            total += nodes;
        }
        false
    });
    say(format!("Nodes searched: {total}"));
}

fn bench_command(
    model: &Model,
    tt: &mut Table,
    state: &mut SearchState,
    depth: u8,
    threads: usize,
) {
    const BENCH_FENS: [&str; 8] = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
        "2r2rk1/pp2bppp/2n1pn2/3p4/3P4/2NBPN2/PP3PPP/2R2RK1 w - - 0 14",
        "r1b2r2/pp1nbp1k/2p1p1p1/q7/2PPRB2/1R1B3P/P4PP1/3Q2K1 w - - 0 19",
    ];
    let stop = AtomicBool::new(false);
    let mut total_nodes = 0u64;
    let started = Instant::now();
    for fen in BENCH_FENS {
        let board: Board = fen.parse().unwrap();
        let mut lim = Limits::default();
        lim.depth = Some(depth);
        lim.threads = threads;
        lim.silent = true;
        if let Some((_, nodes)) = search::think(model, tt, state, &board, &[], lim, &stop) {
            total_nodes += nodes;
        }
    }
    let elapsed_ms = started.elapsed().as_millis().max(1) as u64;
    let nps = total_nodes.saturating_mul(1000) / elapsed_ms;
    say(format!(
        "info string bench depth={} threads={} nodes={} time={}ms nps={}",
        depth, threads, total_nodes, elapsed_ms, nps
    ));
}

fn main() {
    std::thread::Builder::new()
        .name("guitarfish-controller".into())
        .stack_size(32 * 1024 * 1024)
        .spawn(run)
        .expect("start controller")
        .join()
        .expect("controller failed");
}

fn run() {
    search::initialize();
    let eval_arg = parse_args();
    let initial = match eval_arg.as_deref() {
        Some(arg) => resolve_model_path(arg),
        None => PathBuf::from("embedded"),
    };

    let mut eval_file = if initial == Path::new("embedded") {
        "embedded".to_string()
    } else {
        initial.to_string_lossy().to_string()
    };

    let mut model = match Model::load(&initial) {
        Ok(v) => v,
        Err(e) => {
            eprintln!(
                "ERROR loading NNUE: {e}\nCould not load model at {} or embedded fallback.\nRun tools/pack_gfnet.py if needed.",
                initial.display()
            );
            std::process::exit(1);
        }
    };

    let mut board = Board::default();
    let mut hashes = vec![search::repetition_key(&board)];
    let mut hash_mb = 256usize;
    let mut threads = 1usize;
    let mut overhead = 100u64;
    let mut selective = true;
    let mut chess960 = false;
    let mut tt = Table::new(hash_mb);
    let mut search_state = SearchState::new(threads);
    let stop = Arc::new(AtomicBool::new(false));
    let (tx, rx) = mpsc::channel::<String>();
    let input_stop = stop.clone();

    thread::spawn(move || {
        let stdin = io::stdin();
        for item in stdin.lock().lines() {
            match item {
                Ok(line) => {
                    let trimmed = line.trim();
                    if trimmed == "go" || trimmed.starts_with("go ") {
                        input_stop.store(false, Ordering::Relaxed);
                    } else if trimmed == "stop" || trimmed == "quit" {
                        input_stop.store(true, Ordering::Relaxed);
                    }
                    if tx.send(line).is_err() {
                        break;
                    }
                }
                Err(_) => break,
            }
        }
    });

    for command in rx {
        let cmd = command.trim();
        if cmd.is_empty() {
            continue;
        }
        if cmd == "quit" {
            break;
        }
        if cmd == "uci" {
            say(format!(
                "id name Guitarfish Rust {VERSION} [{}]",
                model.name()
            ));
            say("id author MemeViber");
            say("option name Hash type spin default 256 min 1 max 4096");
            say("option name Threads type spin default 1 min 1 max 256");
            say("option name Move Overhead type spin default 100 min 0 max 5000");
            say("option name Ponder type check default false");
            say("option name Selective type check default true");
            say("option name UCI_Chess960 type check default false");
            say("option name Clear Hash type button");
            say(format!(
                "option name EvalFile type string default {}",
                eval_file
            ));
            say("uciok");
        } else if cmd == "isready" {
            say("readyok");
        } else if cmd == "ucinewgame" {
            tt.clear();
            search_state.clear();
            board = Board::default();
            hashes = vec![search::repetition_key(&board)];
        } else if cmd.starts_with("setoption ") {
            if let Some((name, value)) = option_parts(cmd) {
                match name.as_str() {
                    "hash" => {
                        if let Ok(v) = value.parse::<usize>() {
                            hash_mb = v.clamp(1, 4096);
                            tt = Table::new(hash_mb);
                            say(format!("info string Hash {} MB", hash_mb));
                        }
                    }
                    "threads" => {
                        if let Ok(v) = value.parse::<usize>() {
                            threads = v.clamp(1, 256);
                            search_state.resize(threads);
                            say(format!("info string Threads {}", threads));
                        }
                    }
                    "clear hash" => {
                        tt.clear();
                        search_state.clear();
                    }
                    "selective" => {
                        selective = value.eq_ignore_ascii_case("true");
                        tt.clear();
                    }
                    "uci_chess960" => {
                        chess960 = value.eq_ignore_ascii_case("true");
                    }
                    "move overhead" => {
                        if let Ok(v) = value.parse::<u64>() {
                            overhead = v.min(5000);
                        }
                    }
                    "ponder" => {
                        if value.eq_ignore_ascii_case("true") {
                            say("info string Ponder not supported; option remains false");
                        }
                    }
                    "evalfile" => {
                        let path = if value.trim().is_empty()
                            || value.eq_ignore_ascii_case("default")
                            || value.eq_ignore_ascii_case("embedded")
                            || value == "<empty>"
                        {
                            PathBuf::from("embedded")
                        } else {
                            resolve_model_path(&value)
                        };
                        match Model::load(&path) {
                            Ok(next) => {
                                model = next;
                                eval_file = if path == Path::new("embedded") {
                                    "embedded".to_string()
                                } else {
                                    path.to_string_lossy().to_string()
                                };
                                tt.clear();
                                search_state.clear();
                                say(format!(
                                    "info string Loaded {} ({})",
                                    model.name(),
                                    eval_file
                                ));
                            }
                            Err(e) => say(format!(
                                "info string EvalFile error, previous model retained: {e}"
                            )),
                        }
                    }
                    _ => (),
                }
            }
        } else if cmd.starts_with("position ") {
            match parse_position(cmd, chess960) {
                Ok((next, history)) => {
                    board = next;
                    hashes = history;
                }
                Err(e) => say(format!("info string position error: {e}")),
            }
        } else if cmd.starts_with("go ") || cmd == "go" {
            if let Some(rest) = cmd.strip_prefix("go perft ") {
                if let Ok(d) = rest.parse::<u8>() {
                    perft_command(&board, d.clamp(1, 7), chess960);
                }
                continue;
            }
            let mut limits = parse_go(cmd, &board, overhead, chess960, threads);
            limits.selective = selective;
            let _ = search::think(
                &model,
                &mut tt,
                &mut search_state,
                &board,
                &hashes,
                limits,
                &stop,
            );
        } else if cmd == "stop" || cmd == "ponderhit" {
            // Handled via atomic flag
        } else if cmd == "d" {
            say(format!("info string FEN {}", board));
        } else if cmd == "eval" {
            let mut stack = eval_stack::EvalStack::new(&model);
            stack.sync(&board, 0, &model);
            say(format!(
                "info string NNUE {}: {} cp",
                model.name(),
                stack.eval(&board, 0, &model)
            ));
        } else if cmd == "bench" || cmd.starts_with("bench ") {
            let depth = cmd
                .split_whitespace()
                .nth(1)
                .and_then(|s| s.parse::<u8>().ok())
                .unwrap_or(8)
                .clamp(1, 16);
            bench_command(&model, &mut tt, &mut search_state, depth, threads);
        } else {
            say(format!("info string Unknown command: {cmd}"));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn perft_basics() {
        let start = Board::default();
        assert_eq!(perft(&start, 1), 20);
        assert_eq!(perft(&start, 2), 400);
        assert_eq!(perft(&start, 3), 8902);
        assert_eq!(perft(&start, 4), 197281);
    }
    #[test]
    fn perft_kiwipete() {
        let b: Board = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"
            .parse()
            .unwrap();
        assert_eq!(perft(&b, 1), 48);
        assert_eq!(perft(&b, 2), 2039);
        assert_eq!(perft(&b, 3), 97862);
    }
    #[test]
    fn uci_castling_and_ep() {
        let (b, h) = parse_position(
            "position startpos moves e2e4 e7e5 g1f3 b8c6 f1c4 g8f6 e1g1",
            false,
        )
        .unwrap();
        assert_eq!(h.len(), 8);
        assert_eq!(b.side_to_move(), Color::Black);
        assert!(parse_position("position startpos moves e2e5", false).is_err());
    }
    #[test]
    fn uci_chess960_dfrc_shredder() {
        let (b, _) = parse_position(
            "position fen rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w HAha - 0 1 moves e2e4 e7e5 g1f3 b8c6 f1c4 g8f6 e1h1",
            true,
        )
        .unwrap();
        assert_eq!(b.side_to_move(), Color::Black);
        let king_sq = b.king(Color::White);
        assert_eq!(king_sq, cozy_chess::Square::G1);
    }
    #[test]
    fn clock_go_limits() {
        let b = Board::default();
        let l = parse_go(
            "go wtime 5000 btime 5000 winc 2000 binc 2000",
            &b,
            100,
            false,
            1,
        );
        assert!(l.soft_ms.unwrap() <= l.hard_ms.unwrap());
        assert!(l.hard_ms.unwrap() < 2000);
    }
}
