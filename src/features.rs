//! Deterministic feature extraction. A1=0 .. H8=63.
//! The V6.4 extra features intentionally match the user's 6.4 training encoding.
use crate::model::Kind;
use cozy_chess::{
    get_bishop_moves, get_king_moves, get_knight_moves, get_pawn_attacks, get_rook_moves, BitBoard,
    Board, Color, Piece, Square,
};

const PIECES: [Piece; 6] = [
    Piece::Pawn,
    Piece::Knight,
    Piece::Bishop,
    Piece::Rook,
    Piece::Queen,
    Piece::King,
];
const FILE_A: u64 = 0x0101010101010101;
const FILE_H: u64 = 0x8080808080808080;
const BUCKETS_16: [usize; 64] = [
    0, 1, 2, 3, 3, 2, 1, 0, 4, 5, 6, 7, 7, 6, 5, 4, 8, 9, 10, 11, 11, 10, 9, 8, 8, 9, 10, 11, 11,
    10, 9, 8, 12, 12, 13, 13, 13, 13, 12, 12, 12, 12, 13, 13, 13, 13, 12, 12, 14, 14, 15, 15, 15,
    15, 14, 14, 14, 14, 15, 15, 15, 15, 14, 14,
];

#[inline]
fn ix(sq: cozy_chess::Square) -> usize {
    sq as usize
}
fn bit_pop(mut b: u64, mut f: impl FnMut(usize)) {
    while b != 0 {
        let sq = b.trailing_zeros() as usize;
        f(sq);
        b &= b - 1;
    }
}
// #[inline] fn piece_idx(piece:Piece)->usize {match piece {
//     Piece::Pawn=>0,Piece::Knight=>1,Piece::Bishop=>2,Piece::Rook=>3,Piece::Queen=>4,Piece::King=>5,
// }}
#[inline]
fn bucket8(sq: usize) -> usize {
    let f = (sq & 7).min(7 - (sq & 7));
    (sq >> 4) * 2 + usize::from(f >= 2)
}
#[inline]
fn add_pair(f: &mut [Vec<u16>; 2], a: usize, b: usize) {
    f[0].push(a as u16);
    f[1].push(b as u16);
}
#[inline]
fn attacks_from(sq: usize, piece: usize, color: usize, occupied: u64) -> u64 {
    let s = Square::ALL[sq];
    let occ = BitBoard(occupied);
    match piece {
        0 => {
            get_pawn_attacks(
                s,
                if color == 0 {
                    Color::White
                } else {
                    Color::Black
                },
            )
            .0
        }
        1 => get_knight_moves(s).0,
        2 => get_bishop_moves(s, occ).0,
        3 => get_rook_moves(s, occ).0,
        4 => (get_rook_moves(s, occ) | get_bishop_moves(s, occ)).0,
        5 => get_king_moves(s).0,
        _ => unreachable!(),
    }
}
/// Feature mapping shared between the full extractor and fast piece-delta NNUE.
pub fn simple_context(board: &Board, kind: Kind, view: usize) -> (usize, usize) {
    let king = board.king(if view == 0 {
        Color::White
    } else {
        Color::Black
    }) as usize;
    match kind {
        Kind::Sf12 => {
            let flip = if view == 0 { 0 } else { 63 };
            (641 * (king ^ flip), flip)
        }
        Kind::V9 => {
            let vertical = if view == 0 { 0 } else { 56 };
            let oriented = king ^ vertical;
            let horizontal = if oriented & 7 > 3 { 7 } else { 0 };
            (
                768 * BUCKETS_16[oriented ^ horizontal],
                vertical ^ horizontal,
            )
        }
        Kind::V64 => unreachable!(),
    }
}
#[inline]
pub fn simple_index(
    kind: Kind,
    view: usize,
    ctx: (usize, usize),
    color: usize,
    ty: usize,
    sq: usize,
) -> usize {
    let enemy = usize::from(view != color);
    let (base, flip) = ctx;
    match kind {
        Kind::Sf12 => base + 1 + 64 * (ty * 2 + enemy) + (sq ^ flip),
        Kind::V9 => base + 384 * enemy + 64 * ty + (sq ^ flip),
        Kind::V64 => unreachable!(),
    }
}
pub fn extract(board: &Board, kind: Kind, f: &mut [Vec<u16>; 2]) {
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
    match kind {
        Kind::Sf12 => {
            for view in 0..2 {
                let king = if view == 0 {
                    ix(board.king(Color::White))
                } else {
                    ix(board.king(Color::Black))
                };
                let flip = if view == 0 { 0 } else { 63 };
                for color in 0..2 {
                    for ty in 0..5 {
                        bit_pop(bb[color * 6 + ty], |square| {
                            let enemy = usize::from(color != view);
                            let idx =
                                641 * (king ^ flip) + 1 + 64 * (ty * 2 + enemy) + (square ^ flip);
                            f[view].push(idx as u16);
                        });
                    }
                }
            }
        }
        Kind::V9 => {
            for view in 0..2 {
                let own_king = if view == 0 {
                    ix(board.king(Color::White))
                } else {
                    ix(board.king(Color::Black))
                };
                let oriented = own_king ^ (if view == 0 { 0 } else { 56 });
                let mirrored = (oriented & 7) > 3;
                let king_norm = oriented ^ (if mirrored { 7 } else { 0 });
                let kb = BUCKETS_16[king_norm];
                for color in 0..2 {
                    for ty in 0..6 {
                        bit_pop(bb[color * 6 + ty], |square| {
                            let sq = (square ^ (if view == 0 { 0 } else { 56 }))
                                ^ (if mirrored { 7 } else { 0 });
                            let idx = kb * 768 + usize::from(color != view) * 384 + ty * 64 + sq;
                            f[view].push(idx as u16);
                        });
                    }
                }
            }
        }
        Kind::V64 => {
            let wb = bucket8(ix(board.king(Color::White))) * 768;
            let bk = bucket8(ix(board.king(Color::Black)) ^ 56) * 768;
            let mut wocc = 0u64;
            let mut bocc = 0u64;
            for ty in 0..6 {
                wocc |= bb[ty];
                bocc |= bb[ty + 6];
                bit_pop(bb[ty], |s| {
                    add_pair(f, wb + ty * 64 + s, bk + (ty + 6) * 64 + (s ^ 56))
                });
                bit_pop(bb[ty + 6], |s| {
                    add_pair(f, wb + (ty + 6) * 64 + s, bk + ty * 64 + (s ^ 56))
                });
            }
            let occupied = wocc | bocc;
            let mut watk = 0u64;
            let mut batk = 0u64;
            for ty in 0..6 {
                bit_pop(bb[ty], |s| watk |= attacks_from(s, ty, 0, occupied));
                bit_pop(bb[ty + 6], |s| batk |= attacks_from(s, ty, 1, occupied));
            }
            bit_pop(watk & batk, |s| add_pair(f, 6144 + s, 6144 + (s ^ 56)));
            let wthreat = wocc & batk;
            let bthreat = bocc & watk;
            bit_pop(wthreat, |s| {
                add_pair(f, 6144 + 64 + s, 6144 + 128 + (s ^ 56))
            });
            bit_pop(bthreat, |s| {
                add_pair(f, 6144 + 128 + s, 6144 + 64 + (s ^ 56))
            });
            bit_pop(wthreat & !watk, |s| {
                add_pair(f, 6144 + 192 + s, 6144 + 256 + (s ^ 56))
            });
            bit_pop(bthreat & !batk, |s| {
                add_pair(f, 6144 + 256 + s, 6144 + 192 + (s ^ 56))
            });
            let wk = ix(board.king(Color::White));
            let bk = ix(board.king(Color::Black));
            let kz_w = attacks_from(wk, 5, 0, occupied) | (1u64 << wk);
            let kz_b = attacks_from(bk, 5, 1, occupied) | (1u64 << bk);
            bit_pop(batk & kz_w, |s| {
                add_pair(f, 6144 + 320 + s, 6144 + 384 + (s ^ 56))
            });
            if batk & (1u64 << wk) != 0 {
                f[0].push((6144 + 448) as u16);
            }
            bit_pop(watk & kz_b, |s| {
                add_pair(f, 6144 + 384 + s, 6144 + 320 + (s ^ 56))
            });
            if watk & (1u64 << bk) != 0 {
                f[1].push((6144 + 448) as u16);
            }
            let wp = bb[0];
            let bp = bb[6];
            bit_pop(wp, |s| {
                let mask = passed_mask(s, true);
                if bp & mask == 0 {
                    add_pair(f, 6144 + 449 + s, 6144 + 513 + (s ^ 56));
                }
            });
            bit_pop(bp, |s| {
                let mask = passed_mask(s, false);
                if wp & mask == 0 {
                    add_pair(f, 6144 + 513 + s, 6144 + 449 + (s ^ 56));
                }
            });
            for file in 0..8 {
                let own_file = FILE_A << file;
                let adj = (if file > 0 { FILE_A << (file - 1) } else { 0 })
                    | (if file < 7 { FILE_A << (file + 1) } else { 0 });
                let wfile = wp & own_file;
                let bfile = bp & own_file;
                if wfile != 0 {
                    if wp & adj == 0 {
                        bit_pop(wfile, |s| {
                            add_pair(f, 6144 + 577 + s, 6144 + 641 + (s ^ 56))
                        });
                    }
                    if wfile.count_ones() > 1 {
                        bit_pop(wfile, |s| {
                            add_pair(f, 6144 + 705 + s, 6144 + 769 + (s ^ 56))
                        });
                    }
                }
                if bfile != 0 {
                    if bp & adj == 0 {
                        bit_pop(bfile, |s| {
                            add_pair(f, 6144 + 641 + s, 6144 + 577 + (s ^ 56))
                        });
                    }
                    if bfile.count_ones() > 1 {
                        bit_pop(bfile, |s| {
                            add_pair(f, 6144 + 769 + s, 6144 + 705 + (s ^ 56))
                        });
                    }
                }
            }
            let wpatt = ((wp & !FILE_H) << 9) | ((wp & !FILE_A) << 7);
            let wph = ((wp & !FILE_H) << 1) | ((wp & !FILE_A) >> 1);
            bit_pop(wp & (wpatt | wph), |s| {
                add_pair(f, 6144 + 833 + s, 6144 + 897 + (s ^ 56))
            });
            let bpatt = ((bp & !FILE_A) >> 9) | ((bp & !FILE_H) >> 7);
            let bph = ((bp & !FILE_A) >> 1) | ((bp & !FILE_H) << 1);
            bit_pop(bp & (bpatt | bph), |s| {
                add_pair(f, 6144 + 897 + s, 6144 + 833 + (s ^ 56))
            });
        }
    }
    f[0].sort_unstable();
    f[1].sort_unstable();
}

fn passed_mask(square: usize, white: bool) -> u64 {
    let file = square & 7;
    let rank = square >> 3;
    let mut files = FILE_A << file;
    if file > 0 {
        files |= FILE_A << (file - 1);
    }
    if file < 7 {
        files |= FILE_A << (file + 1);
    }
    let mut ranks = 0u64;
    if white {
        for r in (rank + 1)..8 {
            ranks |= 0xffu64 << (r * 8);
        }
    } else {
        for r in 0..rank {
            ranks |= 0xffu64 << (r * 8);
        }
    }
    files & ranks
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn feature_indices_and_sizes() {
        let b = Board::default();
        let mut v = [vec![], vec![]];
        for k in [Kind::Sf12, Kind::V64, Kind::V9] {
            extract(&b, k, &mut v);
            assert!(v[0].len() >= if k == Kind::Sf12 { 30 } else { 32 });
            assert!(v[1].len() >= if k == Kind::Sf12 { 30 } else { 32 });
            let limit = match k {
                Kind::Sf12 => 41024,
                Kind::V64 => 7106,
                Kind::V9 => 12288,
            };
            assert!(v.iter().flatten().all(|&i| (i as usize) < limit));
        }
    }
}
