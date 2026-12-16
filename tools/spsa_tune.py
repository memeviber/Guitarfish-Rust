#!/usr/bin/env python3

import argparse
import json
import random
import re
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
TUNING_FILE = ROOT / "src" / "tuning.rs"
TARGET_RELEASE = ROOT / "target" / "release" / "guitarfish.exe"
FASTCHESS = ROOT / "fastchess.exe"
BASELINE = ROOT / "guitarfish.exe"
OPENINGS = ROOT / "tools" / "UHO_4060_v4.epd"


PARAMETERS = {
    "RFP_LINEAR": (75, 20, 150),
    "RFP_QUAD": (5, 1, 12),
    "RFP_IMPROVE": (25, 0, 60),
    "RAZOR_BASE": (180, 80, 300),
    "RAZOR_PER_DEPTH": (120, 40, 240),
    "NMP_BASE": (3, 1, 6),
    "NMP_DEPTH_DIV": (3, 2, 6),
    "NMP_EVAL_DIV": (200, 100, 400),
    "NMP_EVAL_MAX": (3, 1, 6),
    "FUTILITY_PER_DEPTH": (100, 40, 180),
    "FUTILITY_BASE": (80, 20, 160),
    "QUIET_FUTILITY_PER_DEPTH": (2000, 800, 4000),
    "HISTORY_BONUS_DEPTH_SQUARE": (24, 8, 48),
    "HISTORY_BONUS_DEPTH_LINEAR": (40, 10, 80),
    "HISTORY_BONUS_MAX": (1600, 800, 2400),
    "SINGULAR_MARGIN": (2, 1, 5),
    "SINGULAR_REDUCTION": (3, 1, 6),
    "PROBCUT_MARGIN": (180, 80, 300),
    "PROBCUT_DEPTH_REDUCTION": (4, 2, 6),
    "PROBCUT_TT_DEPTH_REDUCTION": (3, 1, 6),
    "LMR_OFFSET_X100": (90, 50, 130),
    "LMR_DIVISOR_X100": (215, 150, 300),
}


def read_params():
    text = TUNING_FILE.read_text(encoding="utf-8")
    values = {}
    for name in PARAMETERS:
        match = re.search(
            rf"pub const {re.escape(name)}:\s*i32\s*=\s*(-?\d+)\s*;",
            text,
        )
        if not match:
            raise RuntimeError(f"Cannot find parameter {name} in {TUNING_FILE}")
        values[name] = int(match.group(1))
    return values


def write_params(values):
    text = TUNING_FILE.read_text(encoding="utf-8")
    for name, value in values.items():
        text, count = re.subn(
            rf"(pub const {re.escape(name)}:\s*i32\s*=)\s*-?\d+(\s*;)",
            rf"\g<1> {int(round(value))}\g<2>",
            text,
            count=1,
        )
        if count != 1:
            raise RuntimeError(f"Cannot replace parameter {name}")
    TUNING_FILE.write_text(text, encoding="utf-8")


def build(candidate):
    subprocess.run(
        ["cargo", "build", "--release"],
        cwd=ROOT,
        check=True,
    )
    shutil.copy2(TARGET_RELEASE, ROOT / candidate)


def parse_score(output):
    patterns = [
        r"(?i)Dev\s+vs\s+Base.*?(\d+)\s+(\d+)\s+(\d+)",
        r"(?i)wins:\s*(\d+).*?losses:\s*(\d+).*?draws:\s*(\d+)",
        r"(?i)wins\s+(\d+)\s+losses\s+(\d+)\s+draws\s+(\d+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, output, re.DOTALL)
        if match:
            wins, losses, draws = map(int, match.groups())
            games = wins + losses + draws
            return (wins + 0.5 * draws) / games if games else 0.5

    pgn = re.findall(r"\[Result \"([^\"]+)\"\]", output)
    if pgn:
        points = sum({"1-0": 1.0, "1/2-1/2": 0.5, "0-1": 0.0}.get(r, 0.5) for r in pgn)
        return points / len(pgn)
    raise RuntimeError("Could not parse fastchess result")


def run_match(candidate, rounds, tc, concurrency, hash_mb):
    pgn = ROOT / "tuning_games.pgn"
    if pgn.exists():
        pgn.unlink()

    command = [
        str(FASTCHESS),
        "-engine",
        f"cmd={ROOT / candidate}",
        "name=Candidate",
        "-engine",
        f"cmd={BASELINE}",
        "name=Baseline",
        "-openings",
        f"file={OPENINGS}",
        "format=epd",
        "order=random",
        "-each",
        f"tc={tc}",
        f"option.Hash={hash_mb}",
        "option.Threads=1",
        "-rounds",
        str(rounds),
        "-repeat",
        "-concurrency",
        str(concurrency),
        "-pgnout",
        "notation=san",
        f"file={pgn}",
        "append=false",
    ]
    result = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
    output = result.stdout + "\n" + result.stderr
    if result.returncode != 0:
        raise RuntimeError(output[-4000:])

    if pgn.exists():
        output += "\n" + pgn.read_text(encoding="utf-8", errors="replace")
    return parse_score(output)


def snapshot(values, iteration, score):
    state = {
        "iteration": iteration,
        "score": score,
        "parameters": values,
    }
    (ROOT / "tuning_best.json").write_text(
        json.dumps(state, indent=2),
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--tc", default="100+1")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--hash", type=int, default=32)
    parser.add_argument("--seed", type=int, default=930626673)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    if not FASTCHESS.exists():
        raise SystemExit(f"Missing fastchess: {FASTCHESS}")
    if not BASELINE.exists():
        raise SystemExit(f"Missing baseline: {BASELINE}")
    if not OPENINGS.exists():
        raise SystemExit(f"Missing openings: {OPENINGS}")

    random.seed(args.seed)
    values = read_params()
    backup_file = ROOT / "tuning_backup.json"
    if not args.resume or not backup_file.exists():
        backup_file.write_text(
            json.dumps(values, indent=2),
            encoding="utf-8",
        )
    if args.resume and (ROOT / "tuning_best.json").exists():
        state = json.loads((ROOT / "tuning_best.json").read_text(encoding="utf-8"))
        values = {name: int(state["parameters"][name]) for name in PARAMETERS}
        write_params(values)

    best_values = dict(values)
    best_score = 0.5

    for iteration in range(1, args.iterations + 1):
        a = 4.0 / ((iteration + 10.0) ** 0.602)
        c = 3.0 / (iteration ** 0.101)

        perturb = {}
        plus = {}
        minus = {}
        for name, (initial, low, high) in PARAMETERS.items():
            del initial
            delta = c if random.random() < 0.5 else -c
            delta = 1.0 if delta > 0 and delta < 1.0 else delta
            perturb[name] = 1.0 if random.random() < 0.5 else -1.0
            plus[name] = max(low, min(high, values[name] + perturb[name] * c))
            minus[name] = max(low, min(high, values[name] - perturb[name] * c))

        write_params(plus)
        build("candidate_plus.exe")
        score_plus = run_match("candidate_plus.exe", args.rounds, args.tc, args.concurrency, args.hash)

        write_params(minus)
        build("candidate_minus.exe")
        score_minus = run_match("candidate_minus.exe", args.rounds, args.tc, args.concurrency, args.hash)

        gradient = (score_plus - score_minus) / (2.0 * c)
        for name, (initial, low, high) in PARAMETERS.items():
            del initial
            step = a * gradient * perturb[name]
            values[name] = max(low, min(high, values[name] + step))

        write_params(values)
        if score_plus > best_score:
            best_score = score_plus
            best_values = dict(plus)
        if score_minus > best_score:
            best_score = score_minus
            best_values = dict(minus)
        snapshot(best_values, iteration, best_score)

        print(
            f"iter={iteration} plus={score_plus:.3f} minus={score_minus:.3f} "
            f"gradient={gradient:.4f} best={best_score:.3f}",
            flush=True,
        )

    write_params(best_values)
    subprocess.run(["cargo", "build", "--release"], cwd=ROOT, check=True)
    print(f"Best parameters written to {TUNING_FILE}")
    print(json.dumps(best_values, indent=2))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped. Current tuning.rs may contain the latest tested parameters.", file=sys.stderr)
    except Exception as exc:
        backup = ROOT / "tuning_backup.json"
        if backup.exists():
            try:
                values = json.loads(backup.read_text(encoding="utf-8"))
                write_params(values)
            except Exception:
                pass
        print(f"SPSA stopped: {exc}", file=sys.stderr)
        raise
