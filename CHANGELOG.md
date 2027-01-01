# Changelog

## Unreleased

- **Self-play NNUE fine-tuning** (`9a272037576e4ebebb7bff4b2456e0aa157fdd1a`): fine-tuned the base network using engine self-play data.
  - **Benchmark setup:** 8+0.08, 1 thread, 32 MB hash, `UHO_4060_v4.epd`.
  - **Dev vs Base:** 1,976 games — 659 wins, 432 losses, 885 draws; 1,101.5 points (55.74%). Elo: +40.09 +/-9.71; nElo: +63.82 +/-15.32; LOS: 100.00%; draw ratio: 43.22%; pairs ratio: 1.97; pentanomial: [22, 167, 427, 306, 66]; WL/DD ratio: 1.07; LLR: 2.95 (100.0%) (-2.94, 2.94) [0.00, 3.00].
  - **SPRT:** `[0.00, 3.00]` completed; H1 accepted.

## 0.5.0

### NNUE

- **Retrained NNUE** (`6cfdfab00f6f6914b38d2c5ea596156e845aa654`): trained on 500M LC0 Test80 positions and 100M Lichess evaluation positions.
  - **Dev vs Base benchmark:** 1,064 games — 494 wins, 206 losses, 364 draws; 676 points (63.53%). Elo: +96.45 +/-15.64; nElo: +135.56 +/-20.88; LOS: 100.00%; draw ratio: 33.08%; pairs ratio: 4.16; pentanomial: [17, 52, 176, 200, 87]; WL/DD ratio: 2.14; LLR: 2.95 (100.3%) (-2.94, 2.94) [0.00, 3.00].

### Search

- **Capture-history-aware SEE thresholding** (`b478928f7b562bda6b4f29eb70b1426cd59ca0fe`): adjusted SEE thresholds for captures using capture history, clamped to -200..+200; non-captures retain a zero threshold. Removed the standalone `tools/bench_native.py` benchmark helper.
  - **Dev vs Base benchmark:** 1,990 games — 632 wins, 557 losses, 801 draws; 1,032.5 points (51.88%). Elo: +13.10 +/-10.19; nElo: +19.65 +/-15.26; LOS: 99.42%; draw ratio: 43.82%; pairs ratio: 1.26; pentanomial: [50, 197, 436, 252, 60]; WL/DD ratio: 1.48; LLR: 2.99 (101.4%) (-2.94, 2.94) [0.00, 15.00]. SPRT accepted H1; stopped before the 10,000-game maximum.

- **MovePicker quiet-move skipping** (`1e2862524aaf7844a932a7fc5f56a2ab2ef04c41`): added `skip_quiets` to bypass remaining quiet moves when move-count or futility pruning makes them unlikely to improve the search.
  - **Dev vs Base benchmark:** 856 games — 308 wins, 229 losses, 319 draws; 467.5 points (54.61%). Elo: +32.16 +/-15.58; nElo: +48.35 +/-23.27; pentanomial: [17, 77, 172, 134, 28]; WL/DD ratio: 2.19; LLR: 2.98 (101.1%) (-2.94, 2.94) [0.00, 10.00].

- **Incremental NNUE synchronization** (`0930a64fb7e1e61b05b0db0cc718d8c4a0fef5fd`): replaced per-ply board clones with hash and feature-context tracking. For simple NNUE models, move and null transitions update only affected features instead of rescanning piece bitboards; special moves and context changes fall back to the Finny cache. Deadline polling now runs every 1,024 nodes instead of every 128.
  - **Dev vs Base benchmark:** 2,062 games — 686 wins, 536 losses, 840 draws; 1,106 points (53.64%). Estimated advantage: +25 Elo.
  - **Local V9 performance check:** `bench 16`, one thread; node counts matched the `d0fc11f` baseline: 8,008,648 nodes, 283,381 → 285,727 NPS.

- **Aspiration windows and fail-high handling** (`d0fc11f24ec098567ae665c7f0cdc65c5188080d`): added score-dependent aspiration deltas and retried fail-high searches at progressively reduced depths, up to three times.
  - **Benchmark:** 4,356 games — 1,457 wins, 1,216 losses, 1,683 draws; 2,298.5 points (52.77%). Elo: +19.24 +/-6.88; nElo: +28.94 +/-10.32; LOS: 100.00%; draw ratio: 42.75%; pairs ratio: 1.32; pentanomial: [83, 454, 931, 559, 151]; WL/DD ratio: 1.78; LLR: 2.96 (100.4%) (-2.94, 2.94) [0.00, 3.00].

- **MovePicker** (`4bb32b71b6828af5abd1a18ae07dc343efcec4e1`): replaced move selection with lazy ordering: TT move, good captures/promotions, quiet moves, then losing captures.
  - **Benchmark:** 810 games — 306 wins, 221 losses, 283 draws; 447.5 points (55.25%). Elo: +36.59 +/-17.38; nElo: +50.80 +/-23.93; LOS: 100.00%; draw ratio: 40.00%; pairs ratio: 1.67; pentanomial: [20, 71, 162, 108, 44]; WL/DD ratio: 2.12; LLR: 3.00 (102.0%).
