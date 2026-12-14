# Guitarfish Rust

A chess engine powered by deep learning, built with Rust 🦀

Requires Rust 1.70 or later. The engine is designed to be compatible with UCI (Universal Chess Interface) and can be used with various chess GUIs.

V9 is the only supported NNUE model. It is embedded in the executable by
default; `--eval PATH.gfnet` or the UCI `EvalFile` option can load another V9
network.

The project is licensed under Apache License 2.0. Third-party notices and
dependency license information are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
