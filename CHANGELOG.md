# Changelog

## Unreleased

### Search

- **MovePicker** (`4bb32b71b6828af5abd1a18ae07dc343efcec4e1`): lazy move ordering searches the TT move, good captures/promotions, quiets, then losing captures.
  - **Benchmark:** 810 games — 306 wins, 221 losses, 283 draws; 447.5 points (55.25%). Elo: +36.59 +/-17.38; nElo: +50.80 +/-23.93; LOS 100.00%; draw ratio 40.00%; pairs ratio 1.67; LLR 3.00 (102.0%); pentanomial [20, 71, 162, 108, 44]; WL/DD ratio 2.12.

### NNUE Fine-tuning (Dev)

- **Commit ID:** `ae7e0c06fd4e34e08ea02629c07974be9c64e274`
- **Training data:** Base was trained on LC0 self-play data; Dev was fine-tuned using Lichess evaluation data.
- **Evaluation changes:** Material scores are less inflated, advanced pawns receive higher evaluations, and some bishop and knight evaluations changed.
- **Benchmark setup:** Dev vs Base (NNUE-only / Search + NNUE — chọn 1); 8+0.08, 1 thread, 32 MB hash, `UHO_4060_v4.epd`.
- **Benchmark results:** 982 games; 774 wins, 83 losses, 125 draws; 836.5/982 points (85.18%). Estimated advantage: **+303.84 Elo** (+/-27.35); nElo: **+386.69** (+/-21.73).
- **Other results:** LOS 100.00%; pentanomial draw ratio 13.85%; pairs ratio 23.88.