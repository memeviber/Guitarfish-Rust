# Third-party source and network notices

This distribution includes the **Stockfish 12 HalfKP NNUE weight file**,
converted byte-for-byte into `models/stockfish12.gfnet`. It is based on the
Stockfish 12 NNUE `nn-82215d0fd0df.nnue` with original SHA256:

`82215d0fd0df3cde17fc47ac024c5b5736823ec390200abdd705c44660c69ee4`

Stockfish is published under GNU GPL version 3 (see `LICENSE`). Source:
https://github.com/official-stockfish/Stockfish

The native Rust port uses **cozy-chess 0.3.4** for bitboard move generation,
castling/FEN representation and Zobrist hashes, licensed under **MIT**:
https://github.com/analog-hors/cozy-chess
Copyright (c) 2021 analog-hors. See `LICENSE-COZY-MIT`.

The Guitarfish V6.4 model is the project author's own trained model. The V9
network is **not bundled** until a trained `.gm` has been exported and converted.

This is a new Rust implementation, **not** a proof that the earlier Python
search has been clean-room rewritten for Apache licensing. As long as the
Stockfish NNUE file is distributed in a bundle, keep GPL notices/source
availability. Do not rename GPL to Apache-2.0 without a separate audit.
