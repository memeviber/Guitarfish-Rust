//! Slider (Magic Bitboards + optional BMI2 PEXT), leaper, and ray lookup tables.
//! Square indexing: a1 = 0, b1 = 1, ..., h8 = 63 (rank-major, matching cozy-chess).

use std::sync::OnceLock;

const ROOK_DELTAS: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
const BISHOP_DELTAS: [(i32, i32); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];

#[derive(Clone, Copy, Default)]
struct MagicEntry {
    mask: u64,
    #[allow(dead_code)]
    magic: u64,
    offset: u32,
    #[allow(dead_code)]
    shift: u8,
}

pub struct Tables {
    rook: [MagicEntry; 64],
    bishop: [MagicEntry; 64],
    attacks: Vec<u64>,
    pawn: [[u64; 64]; 2], // [0 = White, 1 = Black]
    knight: [u64; 64],
    king: [u64; 64],
    between: [[u64; 64]; 64],
    line: [[u64; 64]; 64],
}

static TABLES: OnceLock<Tables> = OnceLock::new();

#[inline]
pub fn init() -> &'static Tables {
    TABLES.get_or_init(Tables::build)
}

#[inline]
pub fn bishop_attacks(sq: usize, occ: u64) -> u64 {
    let t = init();
    let e = &t.bishop[sq];
    #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
    let idx = unsafe { std::arch::x86_64::_pext_u64(occ, e.mask) } as usize;
    #[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
    let idx = (((occ & e.mask).wrapping_mul(e.magic)) >> e.shift) as usize;
    t.attacks[e.offset as usize + idx]
}

#[inline]
pub fn rook_attacks(sq: usize, occ: u64) -> u64 {
    let t = init();
    let e = &t.rook[sq];
    #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
    let idx = unsafe { std::arch::x86_64::_pext_u64(occ, e.mask) } as usize;
    #[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
    let idx = (((occ & e.mask).wrapping_mul(e.magic)) >> e.shift) as usize;
    t.attacks[e.offset as usize + idx]
}

#[inline]
pub fn queen_attacks(sq: usize, occ: u64) -> u64 {
    bishop_attacks(sq, occ) | rook_attacks(sq, occ)
}

#[inline]
pub fn pawn_attacks(color: usize, sq: usize) -> u64 {
    init().pawn[color][sq]
}

#[inline]
pub fn knight_attacks(sq: usize) -> u64 {
    init().knight[sq]
}

#[inline]
pub fn king_attacks(sq: usize) -> u64 {
    init().king[sq]
}

#[inline]
pub fn between_bb(a: usize, b: usize) -> u64 {
    init().between[a][b]
}

#[inline]
pub fn line_bb(a: usize, b: usize) -> u64 {
    init().line[a][b]
}

#[inline]
fn on_board(f: i32, r: i32) -> bool {
    (0..8).contains(&f) && (0..8).contains(&r)
}

#[inline]
fn sq_bit(f: i32, r: i32) -> u64 {
    1u64 << ((r * 8 + f) as u32)
}

fn rook_mask(sq: usize) -> u64 {
    let f = (sq % 8) as i32;
    let r = (sq / 8) as i32;
    let mut m = 0u64;
    for rr in (r + 1)..=6 {
        m |= sq_bit(f, rr);
    }
    for rr in 1..r {
        m |= sq_bit(f, rr);
    }
    for ff in (f + 1)..=6 {
        m |= sq_bit(ff, r);
    }
    for ff in 1..f {
        m |= sq_bit(ff, r);
    }
    m
}

fn bishop_mask(sq: usize) -> u64 {
    let f = (sq % 8) as i32;
    let r = (sq / 8) as i32;
    let mut m = 0u64;
    for (df, dr) in BISHOP_DELTAS {
        let (mut nf, mut nr) = (f + df, r + dr);
        while (1..=6).contains(&nf) && (1..=6).contains(&nr) {
            m |= sq_bit(nf, nr);
            nf += df;
            nr += dr;
        }
    }
    m
}

fn slider_attacks_slow(sq: usize, occ: u64, deltas: &[(i32, i32); 4]) -> u64 {
    let f = (sq % 8) as i32;
    let r = (sq / 8) as i32;
    let mut atk = 0u64;
    for &(df, dr) in deltas {
        let (mut nf, mut nr) = (f + df, r + dr);
        while on_board(nf, nr) {
            let b = sq_bit(nf, nr);
            atk |= b;
            if (occ & b) != 0 {
                break;
            }
            nf += df;
            nr += dr;
        }
    }
    atk
}

#[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
fn index_to_occ(idx: usize, mut mask: u64) -> u64 {
    let mut occ = 0u64;
    let mut bit_idx = 0usize;
    while mask != 0 {
        let lsb = mask & mask.wrapping_neg();
        if ((idx >> bit_idx) & 1) != 0 {
            occ |= lsb;
        }
        mask ^= lsb;
        bit_idx += 1;
    }
    occ
}

#[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
struct SplitMix64(u64);

#[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
impl SplitMix64 {
    #[inline]
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn sparse_magic(&mut self) -> u64 {
        self.next() & self.next() & self.next()
    }
}

#[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
fn find_magic_for_square(
    sq: usize,
    is_rook: bool,
    rng: &mut SplitMix64,
    attacks: &mut Vec<u64>,
) -> MagicEntry {
    let mask = if is_rook {
        rook_mask(sq)
    } else {
        bishop_mask(sq)
    };
    let bits = mask.count_ones() as u8;
    let shift = 64 - bits;
    let n = 1usize << bits;

    let mut occs = [0u64; 4096];
    let mut refs = [0u64; 4096];
    let mut occ = 0u64;
    for i in 0..n {
        occs[i] = occ;
        refs[i] = slider_attacks_slow(
            sq,
            occ,
            if is_rook {
                &ROOK_DELTAS
            } else {
                &BISHOP_DELTAS
            },
        );
        occ = occ.wrapping_sub(mask) & mask;
    }

    let mut used = [0u32; 4096];
    let mut tmp = [0u64; 4096];
    let mut attempt = 0u32;

    loop {
        let magic = rng.sparse_magic();
        if bits >= 6 && (mask.wrapping_mul(magic) >> 56).count_ones() < 6 {
            continue;
        }
        attempt = attempt.wrapping_add(1);
        if attempt == 0 {
            used.fill(0);
            attempt = 1;
        }

        let mut ok = true;
        for i in 0..n {
            let idx = ((occs[i].wrapping_mul(magic)) >> shift) as usize;
            if used[idx] != attempt {
                used[idx] = attempt;
                tmp[idx] = refs[i];
            } else if tmp[idx] != refs[i] {
                ok = false;
                break;
            }
        }
        if ok {
            let offset = attacks.len() as u32;
            attacks.extend_from_slice(&tmp[..n]);
            return MagicEntry {
                mask,
                magic,
                offset,
                shift,
            };
        }
    }
}

impl Tables {
    fn build() -> Self {
        let mut rook = [MagicEntry::default(); 64];
        let mut bishop = [MagicEntry::default(); 64];
        let mut attacks = Vec::with_capacity(107_648);

        #[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
        let mut rng = SplitMix64(0x5A17_C0DE_2026_1214);

        for sq in 0..64 {
            #[cfg(all(target_arch = "x86_64", target_feature = "bmi2"))]
            {
                let rm = rook_mask(sq);
                let rn = 1usize << rm.count_ones();
                let r_off = attacks.len() as u32;
                for i in 0..rn {
                    let occ = index_to_occ(i, rm);
                    attacks.push(slider_attacks_slow(sq, occ, &ROOK_DELTAS));
                }
                rook[sq] = MagicEntry {
                    mask: rm,
                    magic: 0,
                    offset: r_off,
                    shift: 64 - rm.count_ones() as u8,
                };

                let bm = bishop_mask(sq);
                let bn = 1usize << bm.count_ones();
                let b_off = attacks.len() as u32;
                for i in 0..bn {
                    let occ = index_to_occ(i, bm);
                    attacks.push(slider_attacks_slow(sq, occ, &BISHOP_DELTAS));
                }
                bishop[sq] = MagicEntry {
                    mask: bm,
                    magic: 0,
                    offset: b_off,
                    shift: 64 - bm.count_ones() as u8,
                };
            }

            #[cfg(not(all(target_arch = "x86_64", target_feature = "bmi2")))]
            {
                rook[sq] = find_magic_for_square(sq, true, &mut rng, &mut attacks);
                bishop[sq] = find_magic_for_square(sq, false, &mut rng, &mut attacks);
            }
        }

        let mut pawn = [[0u64; 64]; 2];
        let mut knight = [0u64; 64];
        let mut king = [0u64; 64];
        for sq in 0..64 {
            let f = (sq % 8) as i32;
            let r = (sq / 8) as i32;
            for df in [-1, 1] {
                if on_board(f + df, r + 1) {
                    pawn[0][sq] |= sq_bit(f + df, r + 1);
                }
                if on_board(f + df, r - 1) {
                    pawn[1][sq] |= sq_bit(f + df, r - 1);
                }
            }
            for &(df, dr) in &[
                (1, 2),
                (2, 1),
                (2, -1),
                (1, -2),
                (-1, -2),
                (-2, -1),
                (-2, 1),
                (-1, 2),
            ] {
                if on_board(f + df, r + dr) {
                    knight[sq] |= sq_bit(f + df, r + dr);
                }
            }
            for df in -1..=1 {
                for dr in -1..=1 {
                    if (df != 0 || dr != 0) && on_board(f + df, r + dr) {
                        king[sq] |= sq_bit(f + df, r + dr);
                    }
                }
            }
        }

        let mut between = [[0u64; 64]; 64];
        let mut line = [[0u64; 64]; 64];
        for a in 0..64 {
            let (fa, ra) = ((a % 8) as i32, (a / 8) as i32);
            for b in 0..64 {
                if a == b {
                    continue;
                }
                let (fb, rb) = ((b % 8) as i32, (b / 8) as i32);
                let ba = 1u64 << a;
                let bb = 1u64 << b;
                if fa == fb || ra == rb {
                    between[a][b] = slider_attacks_slow(a, bb, &ROOK_DELTAS)
                        & slider_attacks_slow(b, ba, &ROOK_DELTAS);
                    line[a][b] = (slider_attacks_slow(a, 0, &ROOK_DELTAS)
                        & slider_attacks_slow(b, 0, &ROOK_DELTAS))
                        | ba
                        | bb;
                } else if (fa - fb).abs() == (ra - rb).abs() {
                    between[a][b] = slider_attacks_slow(a, bb, &BISHOP_DELTAS)
                        & slider_attacks_slow(b, ba, &BISHOP_DELTAS);
                    line[a][b] = (slider_attacks_slow(a, 0, &BISHOP_DELTAS)
                        & slider_attacks_slow(b, 0, &BISHOP_DELTAS))
                        | ba
                        | bb;
                }
            }
        }

        Self {
            rook,
            bishop,
            attacks,
            pawn,
            knight,
            king,
            between,
            line,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slider_attacks_match_slow_rays() {
        let mut s = 0x1234_5678_9ABC_DEF0u64;
        let mut next = || {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };

        for sq in 0..64 {
            for _ in 0..250 {
                let occ = next() & next();
                assert_eq!(
                    rook_attacks(sq, occ),
                    slider_attacks_slow(sq, occ, &ROOK_DELTAS),
                    "Rook mismatch on sq {sq}"
                );
                assert_eq!(
                    bishop_attacks(sq, occ),
                    slider_attacks_slow(sq, occ, &BISHOP_DELTAS),
                    "Bishop mismatch on sq {sq}"
                );
            }
        }
    }

    #[test]
    fn between_and_line_sanity() {
        // a1 = 0, d4 = 27 -> strictly between: b2 (9), c3 (18)
        assert_eq!(between_bb(0, 27), (1u64 << 9) | (1u64 << 18));
        // a1 = 0, a8 = 56 -> file A
        assert_eq!(line_bb(0, 56), 0x0101_0101_0101_0101);
        // Adjacent squares a1 (0) and a2 (8) -> between is 0
        assert_eq!(between_bb(0, 8), 0);
    }
}
