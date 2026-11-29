# Guitarfish Rust 0.4.0 — advanced-search port

## Architecture

- Move generation: cozy-chess 0.3.4 (MIT), legal moves and native bitboards.
- Search: one shared core for all three evaluation networks, advanced pruning
  and history ordering, fixed move buffers, actual PV storage, single thread.
- SIMD: AVX2/FMA float dense kernels, exact AVX2 SF12 integer dot products;
  portable build provides scalar fallbacks. `pext` uses BMI2 for sliding attacks.
- NNUE: SF12/V9 use incremental changed-piece bitboards when king context is
  unchanged; V6.4 uses the original dynamic features and incremental feature diff.
- Time: conservative soft/hard deadlines with depth prediction and emergency mode.

| Model | Model file | Status |
| --- | --- | --- |
| SF12 HalfKP (256) | `models/stockfish12.gfnet` | Real weights bundled |
| GF V6.4 KingIn (1024) | `models/guitarfish_v64.gfnet` | Real weights bundled |
| GF V9-EVO (512, 8 heads) | `models/guitarfish_v9.gfnet` | Code ready; trained weights required |

V9 factorizer is folded into the exported transformer. Runtime V6.4/V9 remain
float32; no approximate quantization has been added.

## Build on Windows with Rust

Install Rust via https://rustup.rs/ and MSVC build tools. From repository root:

```powershell
powershell -ExecutionPolicy Bypass -File .\build-windows.ps1 -Cpu avx2
```

Output after successful tests: `target/release/guitarfish.exe` and
`release/Guitarfish-0.4.0-avx2-Windows-x64.zip`. Use `-Cpu portable` for generic x64.

The `pext` feature requires BMI2. The Intel Core i5-1135G7 supports BMI2
and AVX2, but **do not** ship a `target-cpu=native` binary to testers with
unknown CPUs. The GitHub Actions workflow produces:

- **portable** Windows x64 binary (`x86-64` baseline); and
- **avx2** Windows x64 binary (`x86-64-v3`, BMI2/PEXT, AVX2).

Release builds use LTO fat, one codegen unit, panic abort, stripped symbols,
Rust native compilation and MSVC static CRT. **There is no JIT warm-up.**

## Generate the Windows `.exe` without a local compiler

1. Create a GitHub repo and upload the files from this folder.
2. Open **Actions → Build and test Guitarfish Rust (Windows x64)**.
3. Click **Run workflow** (or push to `main`).
4. Only when CI tests pass, download `Guitarfish-Rust-avx2-Windows-x64`
   (preferred for i5-1135G7) or `Guitarfish-Rust-portable-Windows-x64`.
5. Extract the ZIP **including the `models` subfolder** and add
   `guitarfish_v64.exe` to your UCI chess GUI/CCRL package.

The workflow creates V6.4 and SF12 executable names. It also creates the V9
name **only if the trained V9 gfnet is present**. They use the same native
search with different default model paths. The binary archive includes the
corresponding Rust source and third-party notices.

## Example UCI

```text
uci
setoption name Hash value 256
setoption name Move Overhead value 100
setoption name EvalModel value v64
isready
position startpos
go wtime 180000 btime 180000 winc 2000 binc 2000
stop
```

Switch backend in the same executable:

```text
setoption name EvalModel value sf12
isready
position startpos
go depth 12
```

You can also explicitly load an exported network:

```text
setoption name EvalFile value models/guitarfish_v9.gfnet
isready
```

`Threads=1` and `Ponder=false` are intentional in this CCRL candidate;
selectivity/TT search is not parallel yet. `EvalFile` hot switch clears TT.
Use `setoption name Selective value false` for a diagnostic reference search.
Use `go depth 8 searchmoves e2e4 d2d4` to restrict the root.
UCI output includes `info depth`, `seldepth`, score, nodes, NPS, time, PV
and `bestmove`. Non-UCI developer commands: `eval`, `d`, `go perft 4`.

## Convert newly trained V9 network

After training and exporting your true V9 `.gm`, once on the development
machine:

```powershell
python -m pip install numpy
python tools/convert_networks.py --input path/to/guitarfish_v9_evo_l512_100m.gm --output models/guitarfish_v9.gfnet
```

Then rerun the Rust tests, verify with `setoption name EvalModel value v9`,
and rebuild the packaged `.exe`. The `tools/train_v9_balanced.py` in this
package is the user's training script, retained separately from Rust runtime.
**No pretrained V9 network has been invented or substituted.**

## Verification / known limitations

- `cargo test --release` tests startpos and Kiwipete perft, castling UCI,
  clock budgets, three-model feature index boundaries, 5 original Python
  evaluation goldens for SF12/V6.4, and V6.4 incremental-vs-refresh.
- `python tools/smoke_uci.py target/release/guitarfish.exe` exercises actual
  `uci/isready/eval/go depth/stop/perft`, and SF12 hot switching.
- Source tensor audit completed for two models: all V6.4 tensors and the
  entire SF12 weight payload are byte-identical to the originals.
- No native `.exe` is bundled in this source archive: the local runtime had
  no Rust toolchain. A *passing GitHub Actions build* is the required next
  validation before sending a binary to CCRL.
- Neither Elo nor NPS has been measured for the Rust version. In particular,
  performance is **not guaranteed** to match the previous Python/Numba port.
- This build is standard chess, single-threaded, not a full Chess960/UCI
  pondering implementation.
- No tablebase, Polyglot book or external DLL is required.

## Licensing

**GPL-3.0-or-later for this distribution.** Although the Rust implementation
is newly written and `cozy-chess` is MIT, bundling the original Stockfish 12
NNUE weights requires carrying the corresponding GPL notices and source
availability. Do not relabel the whole SF12-containing package Apache-2.0.
See `THIRD_PARTY_NOTICES.md`, `LICENSE`, and `LICENSE-COZY-MIT`.

## Benchmark after build

```powershell
python tools/bench_native.py --engine target/release/guitarfish.exe --model v64 --depth 9 --repeats 3
python tools/bench_native.py --engine target/release/guitarfish.exe --model sf12 --nodes 30000
```

Compare results on the same CPU and with the same model. Fixed-node logs report
the last completed iteration; the interrupted iteration is not included in that
NPS. Do not infer Elo from these throughput tests.
