<p align="center">
    <img src="guitarfish_logo.png" alt="Guitarfish Logo" width="200" />
    <h1 align="center">Guitarfish</h1>
    <p align="center">
        <strong>A native chess engine written in Rust</strong>
    </p>
</p>

<p align="center">
    <img src="https://img.shields.io/badge/Rust-1.70%2B-E9783C?style=for-the-badge&logo=rust&logoColor=white" alt="Rust 1.70+" />
    <img src="https://img.shields.io/badge/Guitarfish-0.5.0-7B3034?style=for-the-badge&logo=rust&logoColor=white" alt="Guitarfish 0.5.0" />
    <a href="https://github.com/memeviber/Guitarfish-Rust/actions/workflows/build-windows.yml"><img src="https://img.shields.io/github/actions/workflow/status/memeviber/Guitarfish-Rust/build-windows.yml?style=for-the-badge&logo=githubactions&label=Build%20%26%20Test" alt="Build and test workflow status" /></a>
    <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-E9783C?style=for-the-badge&logo=apache&logoColor=white" alt="Apache License 2.0" /></a>
</p>

---


Guitarfish is a native chess engine written in Rust. It combines a V9 NNUE
evaluation network with an independent Rust search implementation to analyze
positions and choose moves. It speaks the UCI (Universal Chess Interface)
protocol, so you can use it with compatible chess GUIs and tools.

## What it includes

- **V9 NNUE evaluation:** evaluates positions using the project's neural
  network. The default network is embedded in the engine; another compatible
  V9 network can be loaded through the UCI `EvalFile` option.
- **Search written in Rust:** uses Principal Variation Search (PVS), with
  move ordering, pruning and extensions to focus work on promising lines.
- **Multi-threaded analysis:** Lazy SMP search and a shared transposition table
  help make use of multiple CPU threads.
- **UCI support:** communicate with chess interfaces using the standard UCI
  protocol, including options for thread count, hash size and Chess960.
- **Rust toolchain:** requires Rust 1.70 or later.

## Play on Lichess

Challenge Guitarfish on Lichess via the
[guitarfish-engine account](https://lichess.org/@/guitarfish-engine). The
engine must be online and accepting challenges for a game to start.

## Logo

The logo combines a guitar with a guitarfish, reflecting the engine's name.
The logo artwork was generated with Google Gemini.

## License

The project is licensed under Apache License 2.0. Third-party notices and
dependency license information are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
