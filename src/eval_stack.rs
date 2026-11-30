//! Reusable per-ply feature lists and accumulators: no heap allocation on
//! incremental row updates. The feature extractor itself is called once per node.
use crate::features;
use crate::model::{Kind, Model};
use crate::simd::{
    add4_i16_to_i32, add_f32, add_i16_to_i32, init_i16_to_i32, sub2_add_i16_to_i32,
    sub_add_i16_to_i32, sub_f32, sub_i16_to_i32,
};
use cozy_chess::{Board, Color, Piece};

pub const MAX_PLY: usize = 128;

const COLORS: [Color; 2] = [Color::White, Color::Black];
const PIECES: [Piece; 6] = [
    Piece::Pawn,
    Piece::Knight,
    Piece::Bishop,
    Piece::Rook,
    Piece::Queen,
    Piece::King,
];

struct FinnyEntry {
    pieces: [[u64; 6]; 2],
    acc: Vec<i32>,
}
impl FinnyEntry {
    fn new(model: &Model) -> Self {
        let mut acc = vec![0i32; model.width()];
        match model {
            Model::Sf12 { ft_bias, .. } | Model::V9 { ft_bias, .. } => {
                init_i16_to_i32(&mut acc, ft_bias);
            }
            Model::V64 { .. } => unreachable!(),
        }
        Self {
            pieces: [[0u64; 6]; 2],
            acc,
        }
    }
}

#[inline]
fn finny_slot(kind: Kind, ctx: (usize, usize)) -> usize {
    match kind {
        Kind::Sf12 => ctx.0 / 641,
        Kind::V9 => (ctx.0 / 768) * 2 + usize::from((ctx.1 & 7) != 0),
        Kind::V64 => unreachable!(),
    }
}

#[inline]
fn apply_simple_delta(acc: &mut [i32], adds: &[usize], subs: &[usize], model: &Model) {
    if subs.len() == 1 && adds.len() == 1 {
        sub_add_i16_to_i32(acc, model.row_i16(subs[0]), model.row_i16(adds[0]));
    } else if subs.len() == 2 && adds.len() == 1 {
        sub2_add_i16_to_i32(
            acc,
            model.row_i16(subs[0]),
            model.row_i16(subs[1]),
            model.row_i16(adds[0]),
        );
    } else {
        let mut idx = 0;
        while idx + 4 <= adds.len() {
            add4_i16_to_i32(
                acc,
                model.row_i16(adds[idx]),
                model.row_i16(adds[idx + 1]),
                model.row_i16(adds[idx + 2]),
                model.row_i16(adds[idx + 3]),
            );
            idx += 4;
        }
        while idx < adds.len() {
            add_i16_to_i32(acc, model.row_i16(adds[idx]));
            idx += 1;
        }
        for &s in subs {
            sub_i16_to_i32(acc, model.row_i16(s));
        }
    }
}

pub struct Frame {
    pub feats: [Vec<u16>; 2],
    board: Option<Board>,
    pub float: Vec<f32>,
    pub integer: Vec<i32>,
}
impl Frame {
    fn new(width: usize, kind: Kind) -> Self {
        let uses_int = matches!(kind, Kind::Sf12 | Kind::V9);
        Self {
            feats: [Vec::with_capacity(256), Vec::with_capacity(256)],
            board: None,
            float: if uses_int {
                Vec::new()
            } else {
                vec![0.0; 2 * width]
            },
            integer: if uses_int {
                vec![0; 2 * width]
            } else {
                Vec::new()
            },
        }
    }
}

pub struct EvalStack {
    frames: Vec<Frame>,
    finny: [Vec<FinnyEntry>; 2],
}
impl EvalStack {
    pub fn new(model: &Model) -> Self {
        let mut frames = Vec::with_capacity(MAX_PLY);
        for _ in 0..MAX_PLY {
            frames.push(Frame::new(model.width(), model.kind()));
        }
        let slots = match model.kind() {
            Kind::Sf12 => 64,
            Kind::V9 => 32,
            Kind::V64 => 0,
        };
        let finny = [
            (0..slots).map(|_| FinnyEntry::new(model)).collect(),
            (0..slots).map(|_| FinnyEntry::new(model)).collect(),
        ];
        Self { frames, finny }
    }
    pub fn sync(&mut self, board: &Board, ply: usize, model: &Model) {
        assert!(ply < MAX_PLY);
        if self.frames[ply]
            .board
            .as_ref()
            .is_some_and(|b| b.hash() == board.hash())
        {
            return;
        }
        if model.kind() != Kind::V64 {
            self.sync_simple(board, ply, model);
            return;
        }
        self.frames[ply].board = Some(board.clone());
        features::extract(board, model.kind(), &mut self.frames[ply].feats);
        let width = model.width();
        if ply == 0 {
            let frame = &mut self.frames[0];
            model.initialize(&mut frame.float, &mut frame.integer);
            for view in 0..2 {
                let acc = &mut frame.float[view * width..(view + 1) * width];
                for &feat in &frame.feats[view] {
                    add_f32(acc, model.row_f32(feat as usize));
                }
            }
            return;
        }
        let (previous, rest) = self.frames.split_at_mut(ply);
        let parent = &previous[ply - 1];
        let current = &mut rest[0];
        current.float.copy_from_slice(&parent.float);
        for view in 0..2 {
            let old = &parent.feats[view];
            let new = &current.feats[view];
            let a = &mut current.float[view * width..(view + 1) * width];
            let mut oi = 0usize;
            let mut ni = 0usize;
            while oi < old.len() || ni < new.len() {
                if ni == new.len() || (oi < old.len() && old[oi] < new[ni]) {
                    sub_f32(a, model.row_f32(old[oi] as usize));
                    oi += 1;
                } else if oi == old.len() || new[ni] < old[oi] {
                    add_f32(a, model.row_f32(new[ni] as usize));
                    ni += 1;
                } else {
                    oi += 1;
                    ni += 1;
                }
            }
        }
    }
    fn sync_simple(&mut self, board: &Board, ply: usize, model: &Model) {
        let width = model.width();
        let kind = model.kind();
        let (previous, rest) = self.frames.split_at_mut(ply);
        let current = &mut rest[0];
        let parent = previous.last().filter(|f| f.board.is_some());
        let types = if kind == Kind::Sf12 { 5 } else { 6 };
        for view in 0..2 {
            let context = features::simple_context(board, kind, view);
            let parent_board = parent
                .and_then(|p| p.board.as_ref())
                .filter(|b| features::simple_context(b, kind, view) == context);
            let acc = &mut current.integer[view * width..(view + 1) * width];
            let mut adds = [0usize; 64];
            let mut subs = [0usize; 64];
            let mut n_add = 0usize;
            let mut n_sub = 0usize;

            if let Some(p) = parent.filter(|_| parent_board.is_some()) {
                acc.copy_from_slice(&p.integer[view * width..(view + 1) * width]);
                let pb = parent_board.unwrap();
                for (c, &color) in COLORS.iter().enumerate() {
                    for (ty, &piece) in PIECES.iter().take(types).enumerate() {
                        let new = board.colored_pieces(color, piece).0;
                        let old = pb.colored_pieces(color, piece).0;
                        let mut rem = old & !new;
                        while rem != 0 {
                            let sq = rem.trailing_zeros() as usize;
                            rem &= rem - 1;
                            subs[n_sub] = features::simple_index(kind, view, context, c, ty, sq);
                            n_sub += 1;
                        }
                        let mut ins = new & !old;
                        while ins != 0 {
                            let sq = ins.trailing_zeros() as usize;
                            ins &= ins - 1;
                            adds[n_add] = features::simple_index(kind, view, context, c, ty, sq);
                            n_add += 1;
                        }
                    }
                }
                apply_simple_delta(acc, &adds[..n_add], &subs[..n_sub], model);
            } else {
                let entry = &mut self.finny[view][finny_slot(kind, context)];
                for (c, &color) in COLORS.iter().enumerate() {
                    for (ty, &piece) in PIECES.iter().take(types).enumerate() {
                        let new = board.colored_pieces(color, piece).0;
                        let old = entry.pieces[c][ty];
                        entry.pieces[c][ty] = new;
                        let mut rem = old & !new;
                        while rem != 0 {
                            let sq = rem.trailing_zeros() as usize;
                            rem &= rem - 1;
                            subs[n_sub] = features::simple_index(kind, view, context, c, ty, sq);
                            n_sub += 1;
                        }
                        let mut ins = new & !old;
                        while ins != 0 {
                            let sq = ins.trailing_zeros() as usize;
                            ins &= ins - 1;
                            adds[n_add] = features::simple_index(kind, view, context, c, ty, sq);
                            n_add += 1;
                        }
                    }
                }
                apply_simple_delta(&mut entry.acc, &adds[..n_add], &subs[..n_sub], model);
                acc.copy_from_slice(&entry.acc);
            }
        }
        current.board = Some(board.clone());
    }
    pub fn eval(&self, board: &Board, ply: usize, model: &Model) -> i32 {
        let frame = &self.frames[ply];
        let stm = usize::from(board.side_to_move() == cozy_chess::Color::Black);
        model.eval(
            &frame.float,
            &frame.integer,
            stm,
            board.occupied().len() as usize,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    fn network(file: &str) -> Model {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("models")
            .join(file);
        Model::load(&path).expect("Test network must be bundled")
    }
    #[test]
    fn original_python_evaluation_goldens() {
        // Goldens produced by tools/generate_eval_goldens.py from the
        // original Python/Numba evaluator, before the Rust port.
        let cases = [
            (
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                -3,
                36,
            ),
            (
                "rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2",
                -14,
                -19,
            ),
            (
                "r3k2r/ppp1ppbp/2np1np1/q7/3PP3/2N1BN2/PPP1BPPP/R2Q1RK1 w kq - 2 10",
                648,
                499,
            ),
            ("8/6k1/8/4P3/3K4/8/8/8 b - - 0 1", -13, 0),
            (
                "r4rk1/1pp2ppp/p1npbn2/4p3/4P3/1PNPB1P1/PBP2P1P/R2Q1RK1 w - - 0 15",
                1205,
                676,
            ),
        ];
        for (file, sf) in [("stockfish12.gfnet", true), ("guitarfish_v64.gfnet", false)] {
            let model = network(file);
            let mut stack = EvalStack::new(&model);
            for (fen, expected_sf, expected_gm) in cases {
                let board: Board = fen.parse().expect("Valid golden FEN");
                stack.sync(&board, 0, &model);
                let actual = stack.eval(&board, 0, &model);
                let expected = if sf { expected_sf } else { expected_gm };
                let tolerance = if sf { 0 } else { 3 }; // float32/rounding order
                assert!(
                    (actual - expected).abs() <= tolerance,
                    "{file}: FEN {fen}: expected {expected}, found {actual}"
                );
            }
        }
    }
    fn synthetic_v9() -> Model {
        let mut ft = vec![0i16; 12288 * 512];
        for i in 0..12288 {
            ft[i * 512] = (i % 31) as i16 - 15;
            ft[i * 512 + 1] = (i % 13) as i16 - 6;
        }
        let mut h1 = vec![0i8; 32 * 1024];
        h1[0] = 64;   // 1.0 * 64
        h1[512] = 32; // 0.5 * 64
        let mut out = vec![0i8; 8 * 48];
        for h in 0..8 {
            out[h * 48] = 64; // 1.0 * 64
        }
        Model::V9 {
            ft_bias: vec![77; 512],   // ~0.3 * 255
            ft,
            h1_bias: vec![813; 32],   // ~0.1 * 127 * 64
            h1,
            h2_bias: vec![0; 16],
            h2: vec![0; 16 * 32],
            out_bias: (0..8)
                .map(|h| (h as f32 * 0.01 * 127.0 * 64.0).round() as i32)
                .collect(),
            out,
            scale: 400.0 / 64.0,
        }
    }
    fn check_line(model: &Model, fen: &str, moves: &[&str]) {
        let mut stack = EvalStack::new(model);
        let mut b: Board = fen.parse().unwrap();
        stack.sync(&b, 0, model);
        for (i, text) in moves.iter().enumerate() {
            let m = cozy_chess::util::parse_uci_move(&b, text).unwrap();
            assert!(b.is_legal(m));
            b.play_unchecked(m);
            stack.sync(&b, i + 1, model);
            let mut fresh = EvalStack::new(model);
            fresh.sync(&b, 0, model);
            let a = &stack.frames[i + 1];
            let r = &fresh.frames[0];
            if matches!(model.kind(), Kind::Sf12 | Kind::V9) {
                assert_eq!(a.integer, r.integer, "{text}");
            } else {
                assert!(
                    a.float
                        .iter()
                        .zip(&r.float)
                        .all(|(&x, &y)| (x - y).abs() < 0.002),
                    "{text}"
                );
            }
            assert!(
                (stack.eval(&b, i + 1, model) - fresh.eval(&b, 0, model)).abs() <= 3,
                "{text}"
            );
        }
        if let Some(nb) = b.null_move() {
            let ply = moves.len() + 1;
            stack.sync(&nb, ply, model);
            let mut fresh = EvalStack::new(model);
            fresh.sync(&nb, 0, model);
            assert!((stack.eval(&nb, ply, model) - fresh.eval(&nb, 0, model)).abs() <= 3);
        }
    }
    #[test]
    fn all_backends_special_moves() {
        for model in [
            network("stockfish12.gfnet"),
            network("guitarfish_v64.gfnet"),
            synthetic_v9(),
        ] {
            check_line(
                &model,
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                &["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6", "e1g1"],
            );
            check_line(
                &model,
                "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",
                &["e5d6", "e8d7"],
            );
            check_line(&model, "7k/P7/8/8/8/8/8/4K3 w - - 0 1", &["a7a8n", "h8g7"]);
            check_line(
                &model,
                "7k/8/8/8/8/8/3K4/8 w - - 0 1",
                &["d2e2", "h8g8", "e2e3"],
            );
        }
    }
    #[test]
    fn finny_cache_cross_bucket_matches_fresh() {
        for model in [network("stockfish12.gfnet"), synthetic_v9()] {
            check_line(
                &model,
                "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1",
                &["e1d1", "e8f8", "d1c1", "f8g8", "c1d1", "g8f8", "d1e1", "f8e8"],
            );
        }
    }
    #[test]
    fn v9_reference_formula() {
        let model = synthetic_v9();
        let b = Board::default();
        let mut st = EvalStack::new(&model);
        st.sync(&b, 0, &model);
        let mut features = [Vec::new(), Vec::new()];
        crate::features::extract(&b, Kind::V9, &mut features);
        let Model::V9 {
            ft,
            ft_bias,
            h1_bias,
            out_bias,
            scale,
            ..
        } = &model
        else {
            unreachable!()
        };
        let act: Vec<i32> = features
            .iter()
            .map(|f| {
                let acc = f
                    .iter()
                    .fold(ft_bias[0] as i32, |v, &id| v + ft[id as usize * 512] as i32);
                let x = acc.clamp(0, 255) as u32;
                ((x * x) >> 9) as i32
            })
            .collect();
        let sum_h1 = h1_bias[0] + 64 * act[0] + 32 * act[1];
        let c = (sum_h1 >> 6).clamp(0, 127) as u32;
        let hid0 = ((c * c) / 127) as i32;
        let val = out_bias[7] + 64 * hid0;
        let s_fixed = (scale * 1024.0).round() as i64;
        let expected = ((val as i64 * s_fixed) / (127 * 1024)) as i32;
        assert_eq!(st.eval(&b, 0, &model), expected);
    }
    #[test]
    fn accumulator_increment_matches_refresh() {
        let model = network("guitarfish_v64.gfnet");
        let mut stack = EvalStack::new(&model);
        let mut board = Board::default();
        let moves = [
            "e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4", "g8f6", "b1c3", "a7a6",
        ];
        stack.sync(&board, 0, &model);
        for (i, text) in moves.iter().enumerate() {
            let m = cozy_chess::util::parse_uci_move(&board, text).unwrap();
            assert!(board.is_legal(m));
            board.play_unchecked(m);
            stack.sync(&board, i + 1, &model);
            let mut fresh = EvalStack::new(&model);
            fresh.sync(&board, 0, &model);
            let updated = stack.eval(&board, i + 1, &model);
            let reconstructed = fresh.eval(&board, 0, &model);
            assert!(
                (updated - reconstructed).abs() <= 3,
                "Incremental divergence after {text}: {updated} versus {reconstructed}"
            );
        }
    }
}
