//! Deterministic V9 feature extraction. A1=0 .. H8=63.
#[cfg(test)]
use cozy_chess::Piece;
use cozy_chess::{Board, Color};

#[cfg(test)]
const PIECES: [Piece; 6] = [
    Piece::Pawn,
    Piece::Knight,
    Piece::Bishop,
    Piece::Rook,
    Piece::Queen,
    Piece::King,
];
const BUCKETS_16: [usize; 64] = [
    0, 1, 2, 3, 3, 2, 1, 0, 4, 5, 6, 7, 7, 6, 5, 4, 8, 9, 10, 11, 11, 10, 9, 8, 8, 9, 10, 11, 11,
    10, 9, 8, 12, 12, 13, 13, 13, 13, 12, 12, 12, 12, 13, 13, 13, 13, 12, 12, 14, 14, 15, 15, 15,
    15, 14, 14, 14, 14, 15, 15, 15, 15, 14, 14,
];

#[cfg(test)]
#[inline]
fn ix(sq: cozy_chess::Square) -> usize {
    sq as usize
}
#[cfg(test)]
fn bit_pop(mut b: u64, mut f: impl FnMut(usize)) {
    while b != 0 {
        let sq = b.trailing_zeros() as usize;
        f(sq);
        b &= b - 1;
    }
}
/// Feature mapping shared between the full extractor and fast piece-delta NNUE.
pub fn simple_context(board: &Board, view: usize) -> (usize, usize) {
    let king = board.king(if view == 0 {
        Color::White
    } else {
        Color::Black
    }) as usize;
    let vertical = if view == 0 { 0 } else { 56 };
    let oriented = king ^ vertical;
    let horizontal = if oriented & 7 > 3 { 7 } else { 0 };
    (
        768 * BUCKETS_16[oriented ^ horizontal],
        vertical ^ horizontal,
    )
}
#[inline]
pub fn simple_index(view: usize, ctx: (usize, usize), color: usize, ty: usize, sq: usize) -> usize {
    let enemy = usize::from(view != color);
    let (base, flip) = ctx;
    base + 384 * enemy + 64 * ty + (sq ^ flip)
}
#[cfg(test)]
pub fn extract(board: &Board, f: &mut [Vec<u16>; 2]) {
    f[0].clear();
    f[1].clear();
    let mut bb = [0u64; 12];
    for color in 0..2 {
        for (ty, pc) in PIECES.iter().enumerate() {
            let col = if color == 0 {
                Color::White
            } else {
                Color::Black
            };
            bb[color * 6 + ty] = board.colored_pieces(col, *pc).0;
        }
    }
    for view in 0..2 {
        let own_king = if view == 0 {
            ix(board.king(Color::White))
        } else {
            ix(board.king(Color::Black))
        };
        let oriented = own_king ^ (if view == 0 { 0 } else { 56 });
        let mirrored = (oriented & 7) > 3;
        let king_norm = oriented ^ (if mirrored { 7 } else { 0 });
        let king_bucket = BUCKETS_16[king_norm];
        for color in 0..2 {
            for ty in 0..6 {
                bit_pop(bb[color * 6 + ty], |square| {
                    let square = (square ^ (if view == 0 { 0 } else { 56 }))
                        ^ (if mirrored { 7 } else { 0 });
                    let idx =
                        king_bucket * 768 + usize::from(color != view) * 384 + ty * 64 + square;
                    f[view].push(idx as u16);
                });
            }
        }
    }
    f[0].sort_unstable();
    f[1].sort_unstable();
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn feature_indices_and_sizes() {
        let b = Board::default();
        let mut v = [vec![], vec![]];
        extract(&b, &mut v);
        assert!(v[0].len() >= 32);
        assert!(v[1].len() >= 32);
        assert!(v.iter().flatten().all(|&i| (i as usize) < 12288));
    }
}
