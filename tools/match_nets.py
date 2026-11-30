import argparse
import concurrent.futures
import math
import os
import random
import threading
import time
import zipfile

import chess
import chess.engine
import chess.pgn


def _open_engine(exe_path: str, net_path: str, hash_mb: int, overhead_ms: int):
    cmd = [exe_path]
    if net_path and net_path.lower() != "embedded":
        cmd += ["--eval", net_path]
    eng = chess.engine.SimpleEngine.popen_uci(cmd)
    cfg = {"Hash": hash_mb}
    if "Move Overhead" in eng.options:
        cfg["Move Overhead"] = overhead_ms
    eng.configure(cfg)
    return eng


def _build_openings(n_pairs: int, book_epd: str, random_plies: int, seed: int):
    rng = random.Random(seed)
    if book_epd:
        sampled = []
        seen = 0

        def _iter_lines():
            if book_epd.lower().endswith(".zip"):
                with zipfile.ZipFile(book_epd, "r") as zf:
                    names = [n for n in zf.namelist() if not n.endswith("/")]
                    if not names:
                        raise ValueError(f"Empty zip archive: {book_epd}")
                    with zf.open(names[0], "r") as bf:
                        for raw in bf:
                            yield raw.decode("utf-8", errors="ignore")
            else:
                with open(book_epd, "r", encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        yield line

        for line in _iter_lines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            seen += 1
            if len(sampled) < n_pairs:
                sampled.append(s)
            else:
                j = rng.randrange(seen)
                if j < n_pairs:
                    sampled[j] = s
        if not sampled:
            raise ValueError(f"No openings found in {book_epd}")
        rng.shuffle(sampled)

        fens = []
        for s in sampled:
            parts = s.split()
            if len(parts) >= 6 and parts[4].isdigit() and parts[5].isdigit():
                fens.append(" ".join(parts[:6]))
            else:
                try:
                    b, _ = chess.Board.from_epd(s)
                    fens.append(b.fen())
                except Exception:
                    parts[3] = parts[3].rstrip(";")
                    fens.append(" ".join(parts[:4]) + " 0 1")
        while len(fens) < n_pairs:
            fens.append(rng.choice(fens))
        return fens

    fens = []
    for _ in range(n_pairs):
        for _retry in range(20):
            b = chess.Board()
            ok = True
            for _ in range(random_plies):
                moves = list(b.legal_moves)
                if not moves:
                    ok = False
                    break
                b.push(rng.choice(moves))
            if ok and not b.is_game_over(claim_draw=True):
                fens.append(b.fen())
                break
        else:
            fens.append(chess.STARTING_FEN)
    return fens


def _elo_stats(w: int, d: int, l: int):
    n = w + d + l
    if n == 0:
        return 0.0, 0.0, 50.0
    s = (w + 0.5 * d) / n
    s_clamp = min(max(s, 1e-4), 1.0 - 1e-4)
    elo = -400.0 * math.log10(1.0 / s_clamp - 1.0)
    var = (w * (1.0 - s) ** 2 + d * (0.5 - s) ** 2 + l * (0.0 - s) ** 2) / n
    se = math.sqrt(max(var, 1e-12) / n)
    lo_s = min(max(s - 1.96 * se, 1e-4), 1.0 - 1e-4)
    hi_s = min(max(s + 1.96 * se, 1e-4), 1.0 - 1e-4)
    elo_lo = -400.0 * math.log10(1.0 / lo_s - 1.0)
    elo_hi = -400.0 * math.log10(1.0 / hi_s - 1.0)
    err = 0.5 * (elo_hi - elo_lo)
    los = 50.0 if (w + l) == 0 else 50.0 * (1.0 + math.erf((w - l) / math.sqrt(2.0 * (w + l))))
    return elo, err, los


def _play_single_game(eng_w, eng_b, fen: str, base_sec: float, inc_sec: float, max_plies: int, nodes_limit: int):
    board = chess.Board(fen)
    clocks = {chess.WHITE: base_sec, chess.BLACK: base_sec}
    nps_sum = {chess.WHITE: 0, chess.BLACK: 0}
    nps_cnt = {chess.WHITE: 0, chess.BLACK: 0}
    term = "normal"

    while board.ply() < max_plies:
        outcome = board.outcome(claim_draw=True)
        if outcome is not None:
            return outcome.result(), term, board, nps_sum, nps_cnt

        turn = board.turn
        eng = eng_w if turn == chess.WHITE else eng_b
        limit = (
            chess.engine.Limit(nodes=nodes_limit)
            if nodes_limit > 0
            else chess.engine.Limit(
                white_clock=max(0.01, clocks[chess.WHITE]),
                black_clock=max(0.01, clocks[chess.BLACK]),
                white_inc=inc_sec,
                black_inc=inc_sec,
            )
        )
        t0 = time.perf_counter()
        try:
            play_res = eng.play(board, limit, info=chess.engine.INFO_BASIC)
        except Exception as exc:
            term = f"{'white' if turn == chess.WHITE else 'black'}_error:{type(exc).__name__}"
            res = "0-1" if turn == chess.WHITE else "1-0"
            return res, term, board, nps_sum, nps_cnt
        dt = time.perf_counter() - t0
        if nodes_limit <= 0:
            clocks[turn] -= dt
            if clocks[turn] <= 0.0:
                term = f"{'white' if turn == chess.WHITE else 'black'}_forfeit"
                res = "0-1" if turn == chess.WHITE else "1-0"
                return res, term, board, nps_sum, nps_cnt
            clocks[turn] += inc_sec

        if play_res.move is None or not board.is_legal(play_res.move):
            term = f"{'white' if turn == chess.WHITE else 'black'}_illegal"
            res = "0-1" if turn == chess.WHITE else "1-0"
            return res, term, board, nps_sum, nps_cnt
        nps = play_res.info.get("nps")
        if isinstance(nps, (int, float)) and nps > 0:
            nps_sum[turn] += int(nps)
            nps_cnt[turn] += 1
        board.push(play_res.move)

    return "1/2-1/2", "max_plies", board, nps_sum, nps_cnt


def main():
    p = argparse.ArgumentParser(description="Paired UCI match runner for comparing two Guitarfish .gfnet nets")
    p.add_argument("--engine", required=True, help="Path to Guitarfish executable")
    p.add_argument("--engine2", default=None, help="Optional second executable (defaults to --engine)")
    p.add_argument("--net1", required=True, help="Net 1 (.gfnet path or 'embedded')")
    p.add_argument("--net2", required=True, help="Net 2 (.gfnet path or 'embedded')")
    p.add_argument("--games", type=int, default=200, help="Total games (rounded up to even pairs)")
    p.add_argument("--tc", default="10+0.1", help="Time control base+inc in seconds (e.g. 10+0.1 or 120+1)")
    p.add_argument("--nodes", type=int, default=0, help="Fixed nodes per move (overrides --tc if > 0)")
    p.add_argument("--hash", type=int, default=64, help="Hash MB per engine")
    p.add_argument("--overhead", type=int, default=50, help="Move Overhead ms")
    p.add_argument("--concurrency", type=int, default=1, help="Parallel game workers")
    p.add_argument("--book", default="", help="Optional EPD or .epd.zip opening book path")
    p.add_argument("--open-plies", type=int, default=8, help="Random opening plies if no --book")
    p.add_argument("--max-plies", type=int, default=240, help="Adjudicate draw after max plies")
    p.add_argument("--pgn-out", default="match_issues.pgn", help="Save crash/forfeit PGNs here (or all with --save-all)")
    p.add_argument("--save-all", action="store_true", help="Save every played game to --pgn-out")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    base_s, inc_s = (float(x) for x in args.tc.split("+"))
    exe1 = args.engine
    exe2 = args.engine2 or args.engine
    n1_name = os.path.basename(args.net1)
    n2_name = os.path.basename(args.net2)
    n_pairs = max(1, (args.games + 1) // 2)
    openings = _build_openings(n_pairs, args.book, args.open_plies, args.seed)

    lock = threading.Lock()
    stats = {"w": 0, "d": 0, "l": 0, "nps1_s": 0, "nps1_c": 0, "nps2_s": 0, "nps2_c": 0, "issues": 0}
    pair_q = list(enumerate(openings))
    pair_idx = [0]

    if args.pgn_out and os.path.exists(args.pgn_out):
        os.remove(args.pgn_out)

    def _run_worker():
        e1 = _open_engine(exe1, args.net1, args.hash, args.overhead)
        e2 = _open_engine(exe2, args.net2, args.hash, args.overhead)
        try:
            while True:
                with lock:
                    if pair_idx[0] >= len(pair_q):
                        return
                    idx, fen = pair_q[pair_idx[0]]
                    pair_idx[0] += 1

                for swap in (False, True):
                    ew, eb = (e2, e1) if swap else (e1, e2)
                    res, term, board, ns, nc = _play_single_game(
                        ew, eb, fen, base_s, inc_s, args.max_plies, args.nodes
                    )
                    if "error" in term or "illegal" in term:
                        for e in (e1, e2):
                            try:
                                e.quit()
                            except Exception:
                                pass
                        e1 = _open_engine(exe1, args.net1, args.hash, args.overhead)
                        e2 = _open_engine(exe2, args.net2, args.hash, args.overhead)

                    is_issue = term not in ("normal", "max_plies")
                    with lock:
                        if res == "1/2-1/2":
                            stats["d"] += 1
                        elif (res == "1-0" and not swap) or (res == "0-1" and swap):
                            stats["w"] += 1
                        else:
                            stats["l"] += 1
                        c1 = chess.BLACK if swap else chess.WHITE
                        c2 = chess.WHITE if swap else chess.BLACK
                        stats["nps1_s"] += ns[c1]
                        stats["nps1_c"] += nc[c1]
                        stats["nps2_s"] += ns[c2]
                        stats["nps2_c"] += nc[c2]
                        if is_issue:
                            stats["issues"] += 1
                        if args.pgn_out and (args.save_all or is_issue):
                            game = chess.pgn.Game.from_board(board)
                            game.headers["Event"] = f"Guitarfish Net Match ({args.nodes}n)" if args.nodes > 0 else f"Guitarfish Net Match ({args.tc})"
                            game.headers["White"] = n2_name if swap else n1_name
                            game.headers["Black"] = n1_name if swap else n2_name
                            game.headers["Result"] = res
                            game.headers["Termination"] = term
                            with open(args.pgn_out, "a", encoding="utf-8") as pf:
                                print(game, file=pf)
                                print(file=pf)

                        tot = stats["w"] + stats["d"] + stats["l"]
                        if tot % 10 == 0 or tot == n_pairs * 2 or is_issue:
                            elo, err, los = _elo_stats(stats["w"], stats["d"], stats["l"])
                            avg_nps1 = stats["nps1_s"] // max(1, stats["nps1_c"])
                            avg_nps2 = stats["nps2_s"] // max(1, stats["nps2_c"])
                            tag = f" [ISSUE: {term}]" if is_issue else ""
                            print(
                                f"[{tot:3d}/{n_pairs * 2}] {n1_name} vs {n2_name}: "
                                f"+{stats['w']} ={stats['d']} -{stats['l']} | "
                                f"Elo {elo:+.1f} +/- {err:.1f} (LOS {los:.1f}%) | "
                                f"NPS {avg_nps1:,} vs {avg_nps2:,}{tag}",
                                flush=True,
                            )
        finally:
            for e in (e1, e2):
                try:
                    e.quit()
                except Exception:
                    pass

    t_start = time.time()
    mode_lbl = f"nodes={args.nodes}" if args.nodes > 0 else f"TC={args.tc}"
    print(f"Starting match: {n1_name} vs {n2_name} | {n_pairs * 2} games | {mode_lbl} | concurrency={args.concurrency}")
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futs = [ex.submit(_run_worker) for _ in range(args.concurrency)]
        for f in futs:
            f.result()
    elo, err, los = _elo_stats(stats["w"], stats["d"], stats["l"])
    print(
        f"Done in {time.time() - t_start:.1f}s | Final: +{stats['w']} ={stats['d']} -{stats['l']} | "
        f"Elo {elo:+.1f} +/- {err:.1f} | LOS {los:.1f}% | Issues={stats['issues']}"
    )


if __name__ == "__main__":
    main()