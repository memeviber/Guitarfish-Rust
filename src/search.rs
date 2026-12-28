//! Legal move generation is supplied by cozy-chess (MIT).
//! Independent Rust PVS search with Lockless Atomic TT, Prefetch, Lazy SMP,
//! Correction History, Threat-Aware History, Double/Negative Extensions, and bmFrac Timeman.
use crate::eval_stack::{EvalStack, MAX_PLY};
use crate::model::Model;
#[cfg(test)]
use crate::see::tactical;
use crate::see::{capture, see_ge, value};
use cozy_chess::util::display_uci_move;
use cozy_chess::{
    get_bishop_moves, get_bishop_rays, get_king_moves, get_knight_moves, get_line_rays,
    get_pawn_attacks, get_rook_moves, get_rook_rays, BitBoard, Board, Color, Move, Piece, Rank,
    Square,
};
use std::io::{self, Write};
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

const INF: i32 = 32000;
const MATE: i32 = 31000;
const MATE_THRESHOLD: i32 = 30000;
const EXACT: u8 = 1;
const LOWER: u8 = 2;
const UPPER: u8 = 3;
const LMR_SCALE: i32 = 1024;
const MAX_MOVES: usize = 256;
const HISTORY_LIMIT: i32 = 16384;
const CORR_SIZE: usize = 16384;
const CORR_MAX: i32 = 16384;
const SEE_UNKNOWN: i8 = 0;
const SEE_GOOD: i8 = 1;
const SEE_BAD: i8 = -1;
const NO_CAP: u8 = 7;
const EMPTY: Move = Move {
    from: Square::A1,
    to: Square::A1,
    promotion: None,
};

#[derive(Clone, Copy, Default)]
struct Entry {
    key_tag: u64,
    best: u16,
    score: i16,
    eval: i16,
    depth: u8,
    flag: u8,
    clock_b: u8,
    age: u8,
    tt_pv: bool,
}
impl Entry {
    #[inline]
    fn encode_move(mv: Option<Move>) -> u16 {
        match mv {
            None => 0,
            Some(m) => {
                let promo = match m.promotion {
                    None => 0,
                    Some(Piece::Knight) => 1,
                    Some(Piece::Bishop) => 2,
                    Some(Piece::Rook) => 3,
                    Some(Piece::Queen) => 4,
                    Some(_) => 0,
                };
                (m.from as u16) | ((m.to as u16) << 6) | (promo << 12) | 0x8000
            }
        }
    }
    #[inline]
    fn best_move(self) -> Option<Move> {
        if self.best == 0 {
            return None;
        }
        Some(Self::decode_move(self.best))
    }
    #[inline]
    fn value(self, ply: usize) -> i32 {
        let s = self.score as i32;
        if s >= MATE_THRESHOLD {
            s - ply as i32
        } else if s <= -MATE_THRESHOLD {
            s + ply as i32
        } else {
            s
        }
    }
    #[inline]
    fn clock_bucket(clock: u8) -> u8 {
        if clock < 80 {
            0
        } else {
            (clock - 79).min(31)
        }
    }
    #[inline]
    fn clock_ok(self, clock: u8) -> bool {
        self.clock_b == Self::clock_bucket(clock)
    }
    #[inline]
    fn cuts(self, s: i32, alpha: i32, beta: i32) -> bool {
        self.flag == EXACT
            || (self.flag == LOWER && s >= beta)
            || (self.flag == UPPER && s <= alpha)
    }
    #[inline]
    fn pack(self) -> (u64, u64) {
        let data = (self.best as u64)
            | (((self.score as u16) as u64) << 16)
            | (((self.eval as u16) as u64) << 32)
            | ((self.depth as u64) << 48)
            | (((self.flag & 3) as u64) << 56)
            | (((self.clock_b & 31) as u64) << 58)
            | (u64::from(self.tt_pv) << 63);
        let key_word = (self.key_tag & !0xFFu64) | (self.age as u64);
        (key_word ^ data, data)
    }
    #[inline]
    fn unpack(key_xor: u64, data: u64) -> Self {
        let kw = key_xor ^ data;
        Self {
            key_tag: kw & !0xFFu64,
            best: data as u16,
            score: (data >> 16) as u16 as i16,
            eval: (data >> 32) as u16 as i16,
            depth: (data >> 48) as u8,
            flag: ((data >> 56) & 3) as u8,
            clock_b: ((data >> 58) & 31) as u8,
            age: kw as u8,
            tt_pv: (data >> 63) != 0,
        }
    }
    #[inline]
    fn decode_move(raw: u16) -> Move {
        let from = Square::try_index((raw & 63) as usize).unwrap();
        let to = Square::try_index(((raw >> 6) & 63) as usize).unwrap();
        let promotion = match (raw >> 12) & 7 {
            1 => Some(Piece::Knight),
            2 => Some(Piece::Bishop),
            3 => Some(Piece::Rook),
            4 => Some(Piece::Queen),
            _ => None,
        };
        Move {
            from,
            to,
            promotion,
        }
    }
}

#[repr(align(16))]
#[derive(Default)]
struct AtomicSlot {
    key_xor: AtomicU64,
    data: AtomicU64,
}
impl AtomicSlot {
    #[inline]
    fn load(&self) -> (u64, u64) {
        (
            self.key_xor.load(Ordering::Relaxed),
            self.data.load(Ordering::Relaxed),
        )
    }
    #[inline]
    fn store(&self, key_xor: u64, data: u64) {
        self.data.store(data, Ordering::Relaxed);
        self.key_xor.store(key_xor, Ordering::Relaxed);
    }
}

#[repr(align(64))]
#[derive(Default)]
struct Bucket([AtomicSlot; 4]);

pub struct Table {
    buckets: Vec<Bucket>,
    age: u8,
}
impl Table {
    pub fn new(mb: usize) -> Self {
        let bytes = mb.max(1).saturating_mul(1024 * 1024);
        let count = (bytes / std::mem::size_of::<Bucket>()).max(1);
        let mut buckets = Vec::with_capacity(count);
        buckets.resize_with(count, Bucket::default);
        Self { buckets, age: 0 }
    }
    pub fn clear(&mut self) {
        for b in &mut self.buckets {
            for s in &mut b.0 {
                *s.key_xor.get_mut() = 0;
                *s.data.get_mut() = 0;
            }
        }
        self.age = self.age.wrapping_add(1);
    }
    #[inline]
    fn bucket_idx(&self, key: u64) -> usize {
        ((u128::from(key) * self.buckets.len() as u128) >> 64) as usize
    }
    #[inline]
    pub fn prefetch(&self, key: u64) {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            use std::arch::x86_64::{_mm_prefetch, _MM_HINT_T0};
            let ptr = self.buckets.as_ptr().add(self.bucket_idx(key)).cast::<i8>();
            _mm_prefetch(ptr, _MM_HINT_T0);
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = key;
    }
    #[inline]
    fn probe(&self, key: u64) -> Option<Entry> {
        let slots = &self.buckets[self.bucket_idx(key)].0;
        let want_tag = key & !0xFFu64;
        for slot in slots {
            let (kx, d) = slot.load();
            if ((d >> 56) & 3) != 0 && ((kx ^ d) & !0xFFu64) == want_tag {
                return Some(Entry::unpack(kx, d));
            }
        }
        None
    }
    #[allow(clippy::too_many_arguments)]
    fn store(
        &self,
        key: u64,
        mv: Option<Move>,
        score: i32,
        depth: i32,
        flag: u8,
        eval: i32,
        clock: u8,
        ply: usize,
        tt_pv: bool,
    ) {
        let slots = &self.buckets[self.bucket_idx(key)].0;
        let want_tag = key & !0xFFu64;
        let clock_b = Entry::clock_bucket(clock);
        let mut victim = 0usize;
        let mut victim_empty = false;
        let mut victim_age = 0u8;
        let mut victim_depth = 0u8;
        let mut quality = i32::MAX;
        let mut old_matched = false;
        let mut old_best = 0u16;
        let mut old_tt_pv = false;

        for (i, slot) in slots.iter().enumerate() {
            let (kx, d) = slot.load();
            let raw_flag = ((d >> 56) & 3) as u8;
            if raw_flag == 0 {
                victim = i;
                victim_empty = true;
                break;
            }
            let kw = kx ^ d;
            if (kw & !0xFFu64) == want_tag {
                let e = Entry::unpack(kx, d);
                let keep = e.clock_b == clock_b
                    && ((depth == 0 && e.depth > 0)
                        || (e.age == self.age
                            && (e.depth as i32
                                > depth
                                    + if flag == EXACT && e.flag != EXACT {
                                        2
                                    } else {
                                        0
                                    }
                                || (e.depth as i32 == depth && e.flag == EXACT && flag != EXACT)))
                        || (e.age != self.age
                            && self.age.wrapping_sub(e.age) <= 2
                            && e.depth as i32 > depth + 3
                            && flag != EXACT));
                if keep {
                    if (mv.is_some() && e.best == 0) || (tt_pv && !e.tt_pv) {
                        let mut updated = e;
                        if mv.is_some() && e.best == 0 {
                            updated.best = Entry::encode_move(mv);
                        }
                        updated.tt_pv |= tt_pv;
                        let (nkx, nd) = updated.pack();
                        slot.store(nkx, nd);
                    }
                    return;
                }
                victim = i;
                old_matched = true;
                old_best = e.best;
                old_tt_pv = e.tt_pv;
                break;
            }
            let raw_depth = (d >> 48) as u8;
            let raw_tt_pv = (d >> 63) != 0;
            let raw_age = kw as u8;
            let q = raw_depth as i32
                + (if raw_flag == EXACT { 4 } else { 0 })
                + (if raw_tt_pv { 2 } else { 0 })
                - 8 * self.age.wrapping_sub(raw_age).min(8) as i32;
            if q < quality {
                quality = q;
                victim = i;
                victim_empty = false;
                victim_age = raw_age;
                victim_depth = raw_depth;
            }
        }
        if depth == 0 && !old_matched && !victim_empty && victim_age == self.age && victim_depth > 0
        {
            return;
        }
        let adjusted = if score >= MATE_THRESHOLD {
            score + ply as i32
        } else if score <= -MATE_THRESHOLD {
            score - ply as i32
        } else {
            score
        };
        let packed_mv = Entry::encode_move(mv);
        let best = if packed_mv != 0 {
            packed_mv
        } else if old_matched {
            old_best
        } else {
            0
        };
        let entry = Entry {
            key_tag: want_tag,
            best,
            score: adjusted.clamp(-INF, INF) as i16,
            eval: eval.clamp(-MATE_THRESHOLD + 1, MATE_THRESHOLD - 1) as i16,
            depth: depth.clamp(0, 255) as u8,
            flag,
            clock_b,
            age: self.age,
            tt_pv: tt_pv || old_tt_pv,
        };
        let (kx, d) = entry.pack();
        slots[victim].store(kx, d);
    }
    fn next_search(&mut self) {
        self.age = self.age.wrapping_add(1);
    }
    fn hashfull(&self) -> usize {
        let n = self.buckets.len().min(1000);
        let filled = self.buckets[..n]
            .iter()
            .flat_map(|b| b.0.iter())
            .filter(|s| {
                let (kx, d) = s.load();
                ((d >> 56) & 3) != 0 && ((kx ^ d) as u8) == self.age
            })
            .count();
        filled * 1000 / (n * 4)
    }
}

pub struct History {
    quiet: Vec<i16>,
    cont: Vec<i16>,
    cap: Vec<i16>,
    counter: Vec<Option<Move>>,
    pawn_corr: Vec<i16>,
    nonpawn_corr: Vec<i16>,
}
impl History {
    fn new() -> Self {
        Self {
            quiet: vec![0; 2 * 64 * 64 * 4],
            cont: vec![0; 768 * 768],
            cap: vec![0; 768 * 6],
            counter: vec![None; 768],
            pawn_corr: vec![0; 2 * CORR_SIZE],
            nonpawn_corr: vec![0; 2 * 2 * CORR_SIZE],
        }
    }
    fn clear(&mut self) {
        self.quiet.fill(0);
        self.cont.fill(0);
        self.cap.fill(0);
        self.counter.fill(None);
        self.pawn_corr.fill(0);
        self.nonpawn_corr.fill(0);
    }
}

pub struct SearchState {
    histories: Vec<History>,
    last_score: [Option<i32>; 2],
}
impl SearchState {
    pub fn new(threads: usize) -> Self {
        let n = threads.clamp(1, 256);
        let histories = (0..n).map(|_| History::new()).collect();
        Self {
            histories,
            last_score: [None; 2],
        }
    }
    pub fn resize(&mut self, threads: usize) {
        let n = threads.clamp(1, 256);
        if self.histories.len() < n {
            self.histories.resize_with(n, History::new);
        } else {
            self.histories.truncate(n);
        }
    }
    pub fn clear(&mut self) {
        for h in &mut self.histories {
            h.clear();
        }
        self.last_score = [None; 2];
    }
}

#[derive(Clone)]
pub struct Limits {
    pub depth: Option<u8>,
    pub movetime_ms: Option<u64>,
    pub soft_ms: Option<u64>,
    pub hard_ms: Option<u64>,
    pub nodes: Option<u64>,
    pub infinite: bool,
    pub selective: bool,
    pub chess960: bool,
    pub threads: usize,
    pub silent: bool,
    pub root_moves: Option<Vec<Move>>,
}
impl Default for Limits {
    fn default() -> Self {
        Self {
            depth: None,
            movetime_ms: None,
            soft_ms: None,
            hard_ms: None,
            nodes: None,
            infinite: false,
            selective: true,
            chess960: false,
            threads: 1,
            silent: false,
            root_moves: None,
        }
    }
}

pub fn clock_budget(remaining: u64, inc: u64, overhead: u64, moves: u64) -> (u64, u64) {
    let available = remaining.saturating_sub(overhead).max(1);
    let horizon = if moves == 0 {
        30.0
    } else {
        (moves as f64).max(1.0)
    };
    let a = available as f64;
    let increment = inc as f64;
    let opt_base = a / horizon + 0.80 * increment;

    let (soft, hard) = if inc > 0 {
        if a <= 3.5 * increment {
            let s = opt_base.min(0.24 * a).max(1.0);
            let cap = (0.38 * a).min(0.92 * increment).max(1.0);
            let h = s.max((1.50 * s).min(cap)).min(a);
            (s, h)
        } else {
            let s = opt_base.clamp(1.0, 0.25 * a);
            let hard_cap = (0.28 * a + 0.50 * increment).min(0.70 * a).max(s);
            let h = s.max((1.85 * s).min(hard_cap)).min(a);
            (s, h)
        }
    } else if a <= 8000.0 {
        let s = (a / horizon).min(0.16 * a).max(1.0);
        let h = s.max((1.60 * s).min(0.25 * a)).min(a);
        (s, h)
    } else {
        let s = (a / horizon).clamp(1.0, 0.16 * a);
        let h = s.max((1.85 * s).min(0.20 * a)).min(a);
        (s, h)
    };
    (soft as u64, hard as u64)
}

#[inline]
pub fn format_move(b: &Board, m: Move, chess960: bool) -> String {
    if chess960 {
        format!("{m}")
    } else {
        format!("{}", display_uci_move(b, m))
    }
}

/// Repetition identity differs from TT identity if FEN has unusable EP rights.
pub fn repetition_key(b: &Board) -> u64 {
    if let Some(ep_file) = b.en_passant() {
        let stm = b.side_to_move();
        let ep_sq = Square::new(ep_file, Rank::Sixth.relative_to(stm));
        let candidates = get_pawn_attacks(ep_sq, !stm) & b.colored_pieces(stm, Piece::Pawn);
        if candidates.is_empty() {
            return b.hash_without_ep();
        }
        let ep_bb = ep_sq.bitboard();
        let has_ep = b.generate_moves_for(candidates, |group| !(group.to & ep_bb).is_empty());
        if !has_ep {
            return b.hash_without_ep();
        }
    }
    b.hash()
}

#[inline]
fn has_legal(b: &Board) -> bool {
    if b.checkers().is_empty() {
        let stm = b.side_to_move();
        let occ = b.occupied().0;
        let not_pinned = !b.pinned();
        let unpinned_pawns = (b.colored_pieces(stm, Piece::Pawn) & not_pinned).0;
        let push = if stm == Color::White {
            (unpinned_pawns << 8) & !occ
        } else {
            (unpinned_pawns >> 8) & !occ
        };
        if push != 0 {
            return true;
        }
        let own = b.colors(stm);
        for sq in b.colored_pieces(stm, Piece::Knight) & not_pinned {
            if !(get_knight_moves(sq) & !own).is_empty() {
                return true;
            }
        }
    }
    b.generate_moves(|_| true)
}

fn insufficient(b: &Board) -> bool {
    if !(b.pieces(Piece::Pawn) | b.pieces(Piece::Rook) | b.pieces(Piece::Queen)).is_empty() {
        return false;
    }
    let bishops = b.pieces(Piece::Bishop);
    let knights = b.pieces(Piece::Knight);
    if (bishops | knights).len() <= 1 {
        return true;
    }
    knights.is_empty()
        && (bishops.0 & 0xaa55aa55aa55aa55 == 0 || bishops.0 & 0x55aa55aa55aa55aa == 0)
}

#[inline]
fn has_sq(bb: BitBoard, sq: Square) -> bool {
    !(bb & sq.bitboard()).is_empty()
}

#[inline]
fn gives_check(b: &Board, m: Move) -> bool {
    let stm = b.side_to_move();
    let moved = b.piece_on(m.from).expect("legal move");

    let is_castle = b.color_on(m.to) == Some(stm)
        || (moved == Piece::King
            && m.from.rank() == m.to.rank()
            && (m.from.file() as i32 - m.to.file() as i32).abs() > 1);
    let is_ep = moved == Piece::Pawn && m.from.file() != m.to.file() && b.piece_on(m.to).is_none();

    if is_castle || is_ep {
        let mut child = b.clone();
        child.play_unchecked(m);
        return !child.checkers().is_empty();
    }

    let opp = !stm;
    let opp_king = b.king(opp);
    let occ_after = (b.occupied() ^ m.from.bitboard()) | m.to.bitboard();
    let piece = m.promotion.unwrap_or(moved);

    let direct = match piece {
        Piece::Pawn => has_sq(get_pawn_attacks(opp_king, opp), m.to),
        Piece::Knight => has_sq(get_knight_moves(opp_king), m.to),
        Piece::Bishop => {
            has_sq(get_bishop_rays(opp_king), m.to)
                && has_sq(get_bishop_moves(opp_king, occ_after), m.to)
        }
        Piece::Rook => {
            has_sq(get_rook_rays(opp_king), m.to)
                && has_sq(get_rook_moves(opp_king, occ_after), m.to)
        }
        Piece::Queen => {
            (has_sq(get_bishop_rays(opp_king), m.to)
                && has_sq(get_bishop_moves(opp_king, occ_after), m.to))
                || (has_sq(get_rook_rays(opp_king), m.to)
                    && has_sq(get_rook_moves(opp_king, occ_after), m.to))
        }
        Piece::King => false,
    };
    if direct {
        return true;
    }

    let not_from = !m.from.bitboard().0;
    if has_sq(get_bishop_rays(opp_king), m.from) && !has_sq(get_line_rays(opp_king, m.from), m.to) {
        let sliders = (b.colored_pieces(stm, Piece::Bishop).0
            | b.colored_pieces(stm, Piece::Queen).0)
            & not_from;
        if sliders != 0 && (get_bishop_moves(opp_king, occ_after).0 & sliders) != 0 {
            return true;
        }
    }
    if has_sq(get_rook_rays(opp_king), m.from) && !has_sq(get_line_rays(opp_king, m.from), m.to) {
        let sliders = (b.colored_pieces(stm, Piece::Rook).0
            | b.colored_pieces(stm, Piece::Queen).0)
            & not_from;
        if sliders != 0 && (get_rook_moves(opp_king, occ_after).0 & sliders) != 0 {
            return true;
        }
    }

    false
}

#[inline]
fn piece_value(code: u8) -> i32 {
    if code == Piece::Pawn as u8 {
        value(Piece::Pawn)
    } else if code == Piece::Knight as u8 {
        value(Piece::Knight)
    } else if code == Piece::Bishop as u8 {
        value(Piece::Bishop)
    } else if code == Piece::Rook as u8 {
        value(Piece::Rook)
    } else if code == Piece::Queen as u8 {
        value(Piece::Queen)
    } else {
        value(Piece::King)
    }
}

#[inline]
fn cap_value(code: u8) -> i32 {
    if code == NO_CAP {
        0
    } else {
        piece_value(code)
    }
}

#[inline]
fn nonpawn(b: &Board) -> i32 {
    [Piece::Knight, Piece::Bishop, Piece::Rook, Piece::Queen]
        .iter()
        .map(|&p| b.colored_pieces(b.side_to_move(), p).len() as i32 * value(p))
        .sum()
}

#[inline]
fn rank7_mask(c: Color) -> u64 {
    if c == Color::White {
        0x00FF_0000_0000_0000
    } else {
        0x0000_0000_0000_FF00
    }
}

#[inline]
fn mix64(mut z: u64) -> usize {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (z ^ (z >> 31)) as usize & (CORR_SIZE - 1)
}

#[inline]
fn pawn_hash(b: &Board) -> usize {
    let wp = b.colored_pieces(Color::White, Piece::Pawn).0;
    let bp = b.colored_pieces(Color::Black, Piece::Pawn).0;
    mix64(wp.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ bp.wrapping_mul(0xD6E8_FEB8_6659_FD93))
}

#[inline]
fn nonpawn_hash(b: &Board, c: Color) -> usize {
    let n = b.colored_pieces(c, Piece::Knight).0;
    let bi = b.colored_pieces(c, Piece::Bishop).0;
    let r = b.colored_pieces(c, Piece::Rook).0;
    let q = b.colored_pieces(c, Piece::Queen).0;
    mix64(
        n.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ bi.wrapping_mul(0xBF58_476D_1CE4_E5B9)
            ^ r.wrapping_mul(0x94D0_49BB_1331_11EB)
            ^ q.wrapping_mul(0xD6E8_FEB8_6659_FD93),
    )
}

#[inline]
fn enemy_attacks(b: &Board) -> u64 {
    let opp = !b.side_to_move();
    let occ = b.occupied();
    let pawns = b.colored_pieces(opp, Piece::Pawn).0;
    let mut atk = if opp == Color::White {
        ((pawns & !0x0101_0101_0101_0101) << 7) | ((pawns & !0x8080_8080_8080_8080) << 9)
    } else {
        ((pawns & !0x8080_8080_8080_8080) >> 7) | ((pawns & !0x0101_0101_0101_0101) >> 9)
    };
    for sq in b.colored_pieces(opp, Piece::Knight) {
        atk |= get_knight_moves(sq).0;
    }
    for sq in b.colored_pieces(opp, Piece::Bishop) | b.colored_pieces(opp, Piece::Queen) {
        atk |= get_bishop_moves(sq, occ).0;
    }
    for sq in b.colored_pieces(opp, Piece::Rook) | b.colored_pieces(opp, Piece::Queen) {
        atk |= get_rook_moves(sq, occ).0;
    }
    atk |= get_king_moves(b.king(opp)).0;
    atk
}

#[inline]
fn piece_to_raw(side: usize, moved: usize, to: usize) -> usize {
    ((side * 6 + moved) * 64) + to
}

#[inline]
fn piece_to(b: &Board, m: Move) -> usize {
    piece_to_raw(
        usize::from(b.side_to_move() == Color::Black),
        b.piece_on(m.from).expect("legal move") as usize,
        m.to as usize,
    )
}

#[inline]
fn quiet_index_raw(side: usize, from: usize, to: usize, threatened: u64) -> usize {
    let f_atk = ((threatened >> from) & 1) as usize;
    let t_atk = ((threatened >> to) & 1) as usize;
    (((side * 64 + from) * 64 + to) * 2 + f_atk) * 2 + t_atk
}

#[inline]
fn gravity(old: i16, bonus: i32) -> i16 {
    let o = old as i32;
    (o + bonus - (o * bonus.abs()).div_euclid(HISTORY_LIMIT)).clamp(-HISTORY_LIMIT, HISTORY_LIMIT)
        as i16
}

#[derive(Clone, Copy)]
struct Scored {
    mv: u16,
    exchange: i8,
    meta: u8, // bits 0..3: moved piece (`Piece as u8`), bits 3..6: cap (`Piece as u8` | NO_CAP)
    score: i32,
}
impl Scored {
    #[inline]
    fn move_val(self) -> Move {
        Entry::decode_move(self.mv)
    }
    #[inline]
    fn from_sq(self) -> usize {
        (self.mv & 63) as usize
    }
    #[inline]
    fn to_sq(self) -> usize {
        ((self.mv >> 6) & 63) as usize
    }
    #[inline]
    fn has_promo(self) -> bool {
        (self.mv & 0x7000) != 0
    }
    #[inline]
    fn moved_code(self) -> usize {
        (self.meta & 7) as usize
    }
    #[inline]
    fn cap_code(self) -> u8 {
        (self.meta >> 3) & 7
    }
    #[inline]
    fn set_cap(&mut self, cap: Option<Piece>) {
        let code = cap.map_or(NO_CAP, |c| c as u8);
        self.meta = (self.meta & 7) | (code << 3);
    }
}

struct MoveBuf<const N: usize> {
    data: [MaybeUninit<Scored>; N],
    len: usize,
    any_legal: bool,
}
type MoveList = MoveBuf<MAX_MOVES>;

#[inline(always)]
fn push_bb<const N: usize>(buf: &mut MoveBuf<N>, base: u16, meta: u8, mut bb: u64) {
    while bb != 0 {
        let to = bb.trailing_zeros() as u16;
        bb &= bb - 1;
        assert!(buf.len < N, "move buffer overflow");
        buf.data[buf.len].write(Scored {
            mv: base | (to << 6),
            exchange: SEE_UNKNOWN,
            meta,
            score: 0,
        });
        buf.len += 1;
    }
}

#[inline(always)]
fn push_promos<const N: usize>(buf: &mut MoveBuf<N>, base: u16, meta: u8, mut bb: u64) {
    while bb != 0 {
        let to = bb.trailing_zeros() as u16;
        bb &= bb - 1;
        let sq_base = base | (to << 6);
        assert!(buf.len + 4 <= N, "move buffer overflow");
        for promo in [4u16, 3, 2, 1] {
            buf.data[buf.len].write(Scored {
                mv: sq_base | (promo << 12),
                exchange: SEE_UNKNOWN,
                meta,
                score: 0,
            });
            buf.len += 1;
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
    TTMove,
    GenNoisies,
    GoodNoisies,
    GenQuiets,
    Quiets,
    BadNoisies,
    Done,
}

struct MovePicker {
    stage: Stage,
    ttmove: Option<Move>,
    tt_raw: Option<u16>,
    noisies: MoveBuf<128>,
    noisy_cur: usize,
    bad_len: usize,
    bad_cur: usize,
    quiets: MoveBuf<MAX_MOVES>,
    quiet_cur: usize,
    threatened: Option<u64>,
}

impl MovePicker {
    #[inline]
    fn new(ttmove: Option<Move>) -> Self {
        Self {
            stage: Stage::TTMove,
            ttmove,
            tt_raw: ttmove.map(|m| Entry::encode_move(Some(m))),
            noisies: MoveBuf::empty(),
            noisy_cur: 0,
            bad_len: 0,
            bad_cur: 0,
            quiets: MoveBuf::empty(),
            quiet_cur: 0,
            threatened: None,
        }
    }

    #[inline]
    fn threatened(&mut self, b: &Board) -> u64 {
        *self.threatened.get_or_insert_with(|| enemy_attacks(b))
    }

    #[allow(clippy::too_many_arguments)]
    fn next(
        &mut self,
        b: &Board,
        history: &History,
        frames: &[Node; MAX_PLY],
        killers: &[[Option<Move>; 2]; MAX_PLY],
        ply: usize,
        excluded: Option<Move>,
        root: bool,
        root_moves: Option<&Vec<Move>>,
    ) -> Option<Scored> {
        loop {
            match self.stage {
                Stage::TTMove => {
                    self.stage = Stage::GenNoisies;
                    if let Some(tm) = self.ttmove {
                        if Some(tm) != excluded
                            && (!root || root_moves.is_none_or(|r| r.contains(&tm)))
                            && b.is_legal(tm)
                        {
                            let moved = b.piece_on(tm.from).expect("legal move") as u8;
                            let cap = capture(b, tm).map_or(NO_CAP, |c| c as u8);
                            return Some(Scored {
                                mv: Entry::encode_move(Some(tm)),
                                exchange: SEE_UNKNOWN,
                                meta: moved | (cap << 3),
                                score: 2_000_000_000,
                            });
                        }
                    }
                }
                Stage::GenNoisies => {
                    MoveBuf::<MAX_MOVES>::fill_split(b, &mut self.noisies, &mut self.quiets);
                    let stm = usize::from(b.side_to_move() == Color::Black);
                    let mut i = 0;
                    while i < self.noisies.len {
                        if Some(self.noisies.items()[i].mv) == self.tt_raw {
                            let last = self.noisies.len - 1;
                            self.noisies.items_mut().swap(i, last);
                            self.noisies.len = last;
                            continue;
                        }
                        let v = &mut self.noisies.items_mut()[i];
                        let m = v.move_val();
                        let cap = capture(b, m);
                        v.set_cap(cap);
                        let mut score = 16 * cap.map(value).unwrap_or(0)
                            - piece_value(v.moved_code() as u8)
                            + m.promotion.map(value).unwrap_or(0);
                        if let Some(c) = cap {
                            score += history.cap
                                [piece_to_raw(stm, v.moved_code(), v.to_sq()) * 6 + c as usize]
                                as i32;
                        }
                        v.score = score;
                        i += 1;
                    }
                    self.noisy_cur = 0;
                    self.stage = Stage::GoodNoisies;
                }
                Stage::GoodNoisies => {
                    let stm = usize::from(b.side_to_move() == Color::Black);
                    while self.noisy_cur < self.noisies.len {
                        let mut v = self.noisies.pick(self.noisy_cur);
                        self.noisy_cur += 1;
                        let m = v.move_val();
                        if Some(m) == excluded
                            || (root && root_moves.is_some_and(|r| !r.contains(&m)))
                        {
                            continue;
                        }
                        let cap_code = v.cap_code();
                        let thr = if cap_code != NO_CAP {
                            let ch = history.cap[piece_to_raw(stm, v.moved_code(), v.to_sq()) * 6
                                + cap_code as usize] as i32;
                            (-ch / 32).clamp(-200, 200)
                        } else {
                            0
                        };
                        if see_ge(b, m, thr) {
                            v.exchange = SEE_GOOD;
                            v.score += 1_000_000;
                            return Some(v);
                        }
                        v.exchange = SEE_BAD;
                        v.score -= 100_000;
                        // Invariant: `self.bad_len < self.noisy_cur <= self.noisies.len <= 128`,
                        // so `self.noisies.data[..self.noisy_cur]` holds only already-consumed slots.
                        self.noisies.data[self.bad_len].write(v);
                        self.bad_len += 1;
                    }
                    self.stage = Stage::GenQuiets;
                }
                Stage::GenQuiets => {
                    if self.tt_raw.is_some() {
                        let mut i = 0;
                        while i < self.quiets.len {
                            if Some(self.quiets.items()[i].mv) == self.tt_raw {
                                let last = self.quiets.len - 1;
                                self.quiets.items_mut().swap(i, last);
                                self.quiets.len = last;
                                break;
                            }
                            i += 1;
                        }
                    }
                    if self.quiets.len == 0 {
                        self.stage = Stage::BadNoisies;
                        continue;
                    }
                    let thr = *self.threatened.get_or_insert_with(|| enemy_attacks(b));
                    let side = usize::from(b.side_to_move() == Color::Black);
                    let k0_raw = killers[ply][0].map(|m| Entry::encode_move(Some(m)));
                    let k1_raw = killers[ply][1].map(|m| Entry::encode_move(Some(m)));
                    let p1 = frames[ply].previous;
                    let p2 = if ply >= 2 {
                        frames[ply - 1].previous
                    } else {
                        None
                    };
                    let counter_raw = p1
                        .and_then(|p| history.counter[p])
                        .map(|m| Entry::encode_move(Some(m)));
                    let c1 = p1.map(|p| &history.cont[p * 768..(p + 1) * 768]);
                    let c2 = p2.map(|p| &history.cont[p * 768..(p + 1) * 768]);
                    for v in self.quiets.items_mut() {
                        if Some(v.mv) == k0_raw {
                            v.score = 900_000;
                        } else if Some(v.mv) == k1_raw {
                            v.score = 899_000;
                        } else if Some(v.mv) == counter_raw {
                            v.score = 850_000;
                        } else {
                            let from = v.from_sq();
                            let to = v.to_sq();
                            let key = piece_to_raw(side, v.moved_code(), to);
                            let mut s = history.quiet[quiet_index_raw(side, from, to, thr)] as i32;
                            if let Some(row) = c1 {
                                s += row[key] as i32;
                            }
                            if let Some(row) = c2 {
                                s += row[key] as i32;
                            }
                            v.score = s;
                        }
                    }
                    self.quiet_cur = 0;
                    self.stage = Stage::Quiets;
                }
                Stage::Quiets => {
                    while self.quiet_cur < self.quiets.len {
                        let v = self.quiets.pick(self.quiet_cur);
                        self.quiet_cur += 1;
                        let m = v.move_val();
                        if Some(m) == excluded
                            || (root && root_moves.is_some_and(|r| !r.contains(&m)))
                        {
                            continue;
                        }
                        return Some(v);
                    }
                    self.stage = Stage::BadNoisies;
                }
                Stage::BadNoisies => {
                    while self.bad_cur < self.bad_len {
                        // Safety: `noisies.data[..bad_len]` is initialized before `bad_len` advances.
                        let v = unsafe { self.noisies.data[self.bad_cur].assume_init() };
                        self.bad_cur += 1;
                        return Some(v);
                    }
                    self.stage = Stage::Done;
                }
                Stage::Done => return None,
            }
        }
    }

    #[inline]
    fn skip_quiets(&mut self) {
        if self.stage == Stage::Quiets {
            self.stage = Stage::BadNoisies;
        }
    }
}

impl<const N: usize> MoveBuf<N> {
    #[inline]
    fn empty() -> Self {
        Self {
            data: [MaybeUninit::uninit(); N],
            len: 0,
            any_legal: false,
        }
    }
    fn new(b: &Board, noisy: bool) -> Self {
        let mut list = Self::empty();
        list.fill(b, noisy);
        list
    }
    fn fill(&mut self, b: &Board, noisy: bool) {
        self.len = 0;
        self.any_legal = false;
        let stm = b.side_to_move();
        let opp_colors = b.colors(!stm).0;
        let promo_rank = if stm == Color::White {
            Rank::Seventh
        } else {
            Rank::Second
        };
        b.generate_moves(|group| {
            self.any_legal = true;
            let base = (group.from as u16) | 0x8000;
            let meta = (group.piece as u8) | (NO_CAP << 3);
            let mut to_bb = group.to.0;
            if group.piece == Piece::Pawn {
                if group.from.rank() == promo_rank {
                    push_promos(self, base, meta, to_bb);
                    return false;
                }
                if noisy {
                    to_bb &= get_pawn_attacks(group.from, stm).0;
                }
            } else if noisy {
                to_bb &= opp_colors;
            }
            push_bb(self, base, meta, to_bb);
            false
        });
    }
    fn fill_split(b: &Board, noisies: &mut MoveBuf<128>, quiets: &mut MoveBuf<MAX_MOVES>) {
        noisies.len = 0;
        noisies.any_legal = false;
        quiets.len = 0;
        quiets.any_legal = false;
        let stm = b.side_to_move();
        let opp_colors = b.colors(!stm).0;
        let promo_rank = if stm == Color::White {
            Rank::Seventh
        } else {
            Rank::Second
        };
        b.generate_moves(|group| {
            noisies.any_legal = true;
            quiets.any_legal = true;
            let base = (group.from as u16) | 0x8000;
            let meta = (group.piece as u8) | (NO_CAP << 3);
            let to_bb = group.to.0;
            if group.piece == Piece::Pawn {
                if group.from.rank() == promo_rank {
                    push_promos(noisies, base, meta, to_bb);
                    return false;
                }
                let pawn_atk = get_pawn_attacks(group.from, stm).0;
                push_bb(noisies, base, meta, to_bb & pawn_atk);
                push_bb(quiets, base, meta, to_bb & !pawn_atk);
            } else {
                push_bb(noisies, base, meta, to_bb & opp_colors);
                push_bb(quiets, base, meta, to_bb & !opp_colors);
            }
            false
        });
    }
    #[inline]
    fn items(&self) -> &[Scored] {
        // Safety: `data[..len]` is initialized via `.write(...)` whenever `len` increases.
        unsafe { std::slice::from_raw_parts(self.data.as_ptr().cast::<Scored>(), self.len) }
    }
    #[inline]
    fn items_mut(&mut self) -> &mut [Scored] {
        // Safety: `data[..len]` is initialized via `.write(...)` whenever `len` increases.
        unsafe { std::slice::from_raw_parts_mut(self.data.as_mut_ptr().cast::<Scored>(), self.len) }
    }
    fn pick(&mut self, i: usize) -> Scored {
        let items = self.items_mut();
        let mut best = i;
        for j in i + 1..items.len() {
            if items[j].score > items[best].score {
                best = j;
            }
        }
        items.swap(best, i);
        items[i]
    }
}

#[derive(Clone, Copy, Default)]
struct Node {
    previous: Option<usize>,
    extensions: u8,
    eval: Option<i32>,
    cut_node: bool,
    rep_floor: usize,
}

struct Worker<'a> {
    model: &'a Model,
    tt: &'a Table,
    history: &'a mut History,
    stop: &'a AtomicBool,
    local_stop: &'a AtomicBool,
    deadline: Option<Instant>,
    stack: EvalStack,
    frames: [Node; MAX_PLY],
    killers: [[Option<Move>; 2]; MAX_PLY],
    reps: Vec<u64>,
    root_rep: usize,
    nodes: u64,
    max_nodes: Option<u64>,
    seldepth: usize,
    selective: bool,
    chess960: bool,
    report_currmove: bool,
    search_start: Instant,
    current_depth: i32,
    tid: usize,
    root_moves: Option<Vec<Move>>,
    root_node_counts: [(Move, u64); MAX_MOVES],
    root_node_len: usize,
    reductions: &'static [i16],
    pv: Vec<[Move; MAX_PLY]>,
    pvlen: [usize; MAX_PLY],
}
impl<'a> Worker<'a> {
    fn stopped(&self) -> bool {
        self.stop.load(Ordering::Relaxed)
            || self.local_stop.load(Ordering::Relaxed)
            || self.deadline.is_some_and(|t| Instant::now() >= t)
            || self.max_nodes.is_some_and(|n| self.nodes >= n)
    }
    #[inline]
    fn tick(&mut self, ply: usize) -> Result<(), ()> {
        if self.max_nodes.is_some_and(|n| self.nodes >= n)
            || ((self.nodes & 1023) == 0
                && (self.stop.load(Ordering::Relaxed)
                    || self.local_stop.load(Ordering::Relaxed)
                    || self.deadline.is_some_and(|t| Instant::now() >= t)))
        {
            return Err(());
        }
        self.nodes += 1;
        self.seldepth = self.seldepth.max(ply);
        Ok(())
    }
    #[inline]
    fn draw_score(&self, ply: usize) -> i32 {
        if self.selective && ply > 0 {
            ((self.nodes & 2) as i32) - 1
        } else {
            0
        }
    }
    fn repeated(&self, b: &Board, ply: usize) -> bool {
        let index = self.reps.len() - 1;
        let dist =
            (b.halfmove_clock() as usize).min(index.saturating_sub(self.frames[ply].rep_floor));
        if dist < 4 {
            return false;
        }
        let lower = index - dist;
        let mut i = index - 4;
        let key = self.reps[index];
        let mut count = 0;
        loop {
            if self.reps[i] == key {
                count += 1;
                if i >= self.root_rep || count >= 2 {
                    return true;
                }
            }
            if i < lower + 2 {
                break;
            }
            i -= 2;
        }
        false
    }
    fn terminal(&self, b: &Board, ply: usize) -> Option<i32> {
        if ply > 0 && (b.halfmove_clock() >= 100 || self.repeated(b, ply) || insufficient(b)) {
            if !b.checkers().is_empty() && !has_legal(b) {
                return Some(-MATE + ply as i32);
            }
            return Some(self.draw_score(ply));
        }
        None
    }
    #[inline]
    fn correct_eval(&self, b: &Board, raw: i32) -> i32 {
        let stm = usize::from(b.side_to_move() == Color::Black);
        let p_c = self.history.pawn_corr[stm * CORR_SIZE + pawn_hash(b)] as i32;
        let w_c =
            self.history.nonpawn_corr[stm * 2 * CORR_SIZE + nonpawn_hash(b, Color::White)] as i32;
        let b_c = self.history.nonpawn_corr
            [(stm * 2 + 1) * CORR_SIZE + nonpawn_hash(b, Color::Black)] as i32;
        (raw + (p_c + w_c + b_c) / 768).clamp(-MATE_THRESHOLD + 1, MATE_THRESHOLD - 1)
    }
    #[inline]
    fn update_correction(&mut self, b: &Board, raw_eval: i32, best_score: i32, depth: i32) {
        let stm = usize::from(b.side_to_move() == Color::Black);
        let target = ((best_score - raw_eval) * 256).clamp(-CORR_MAX, CORR_MAX);
        let weight = (depth + 1).min(16);
        let ph = pawn_hash(b);
        let wh = nonpawn_hash(b, Color::White);
        let bh = nonpawn_hash(b, Color::Black);

        let upd = |slot: &mut i16| {
            let old = *slot as i32;
            *slot = (old + ((target - old) * weight) / 256).clamp(-CORR_MAX, CORR_MAX) as i16;
        };
        upd(&mut self.history.pawn_corr[stm * CORR_SIZE + ph]);
        upd(&mut self.history.nonpawn_corr[stm * 2 * CORR_SIZE + wh]);
        upd(&mut self.history.nonpawn_corr[(stm * 2 + 1) * CORR_SIZE + bh]);
    }
    #[inline]
    fn history_score_raw(
        &self,
        side: usize,
        from: usize,
        to: usize,
        moved: usize,
        ply: usize,
        threatened: u64,
    ) -> i32 {
        let h = &self.history;
        let key = piece_to_raw(side, moved, to);
        let p2 = if ply >= 2 {
            self.frames[ply - 1].previous
        } else {
            None
        };
        h.quiet[quiet_index_raw(side, from, to, threatened)] as i32
            + self.frames[ply]
                .previous
                .map(|prev| h.cont[prev * 768 + key] as i32)
                .unwrap_or(0)
            + p2.map(|prev2| h.cont[prev2 * 768 + key] as i32)
                .unwrap_or(0)
    }
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn update_quiet_raw(
        &mut self,
        side: usize,
        from: usize,
        to: usize,
        key: usize,
        p1: Option<usize>,
        p2: Option<usize>,
        bonus: i32,
        threatened: u64,
    ) {
        let i = quiet_index_raw(side, from, to, threatened);
        let h = &mut self.history;
        h.quiet[i] = gravity(h.quiet[i], bonus);
        if let Some(prev) = p1 {
            let ci = prev * 768 + key;
            h.cont[ci] = gravity(h.cont[ci], bonus);
        }
        if let Some(prev2) = p2 {
            let ci = prev2 * 768 + key;
            h.cont[ci] = gravity(h.cont[ci], bonus);
        }
    }
    fn update_quiet(&mut self, b: &Board, m: Move, ply: usize, bonus: i32, threatened: u64) {
        let side = usize::from(b.side_to_move() == Color::Black);
        let key = piece_to(b, m);
        let p1 = self.frames[ply].previous;
        let p2 = if ply >= 2 {
            self.frames[ply - 1].previous
        } else {
            None
        };
        self.update_quiet_raw(
            side,
            m.from as usize,
            m.to as usize,
            key,
            p1,
            p2,
            bonus,
            threatened,
        );
    }
    fn score_moves<const N: usize>(
        &self,
        b: &Board,
        list: &mut MoveBuf<N>,
        ttmove: Option<Move>,
        ply: usize,
        threatened: u64,
    ) -> bool {
        let tt_raw = ttmove.map(|m| Entry::encode_move(Some(m)));
        let defer = tt_raw.is_some_and(|raw| list.items().iter().any(|v| v.mv == raw));
        let side = usize::from(b.side_to_move() == Color::Black);
        let k0_raw = self.killers[ply][0].map(|m| Entry::encode_move(Some(m)));
        let k1_raw = self.killers[ply][1].map(|m| Entry::encode_move(Some(m)));
        let p1 = self.frames[ply].previous;
        let p2 = if ply >= 2 {
            self.frames[ply - 1].previous
        } else {
            None
        };
        let counter_raw = p1
            .and_then(|p| self.history.counter[p])
            .map(|m| Entry::encode_move(Some(m)));
        for v in list.items_mut() {
            let m = v.move_val();
            let cap = capture(b, m);
            v.set_cap(cap);
            if Some(v.mv) == tt_raw {
                v.score = 2_000_000_000;
                continue;
            }
            if cap.is_some() || v.has_promo() {
                v.score = 16 * cap.map(value).unwrap_or(0) - piece_value(v.moved_code() as u8)
                    + m.promotion.map(value).unwrap_or(0);
                if let Some(c) = cap {
                    v.score += self.history.cap
                        [piece_to_raw(side, v.moved_code(), v.to_sq()) * 6 + c as usize]
                        as i32;
                }
                if !defer {
                    v.exchange = if see_ge(b, m, 0) { SEE_GOOD } else { SEE_BAD };
                    v.score += if v.exchange == SEE_GOOD {
                        1_000_000
                    } else {
                        -100_000
                    };
                }
            } else if Some(v.mv) == k0_raw {
                v.score = 900_000;
            } else if Some(v.mv) == k1_raw {
                v.score = 899_000;
            } else if Some(v.mv) == counter_raw {
                v.score = 850_000;
            } else {
                let from = v.from_sq();
                let to = v.to_sq();
                let key = piece_to_raw(side, v.moved_code(), to);
                let mut s = self.history.quiet[quiet_index_raw(side, from, to, threatened)] as i32;
                if let Some(prev) = p1 {
                    s += self.history.cont[prev * 768 + key] as i32;
                }
                if let Some(prev2) = p2 {
                    s += self.history.cont[prev2 * 768 + key] as i32;
                }
                v.score = s;
            }
        }
        defer
    }
    fn finish_see<const N: usize>(&self, b: &Board, list: &mut MoveBuf<N>) {
        if list.len <= 1 {
            return;
        }
        for v in &mut list.items_mut()[1..] {
            if v.has_promo() || v.cap_code() != NO_CAP {
                let m = v.move_val();
                v.exchange = if see_ge(b, m, 0) { SEE_GOOD } else { SEE_BAD };
                v.score += if v.exchange == SEE_GOOD {
                    1_000_000
                } else {
                    -100_000
                };
            }
        }
    }
    #[inline]
    fn prepare_child_raw(
        &mut self,
        b: &Board,
        m: Move,
        key: usize,
        ply: usize,
        extensions: u8,
        cut_node: bool,
    ) {
        self.stack.note_move(ply + 1, b, m);
        self.frames[ply + 1] = Node {
            previous: Some(key),
            extensions,
            eval: None,
            cut_node,
            rep_floor: self.frames[ply].rep_floor,
        };
    }
    #[inline]
    fn record_root_nodes(&mut self, m: Move, delta: u64) {
        for i in 0..self.root_node_len {
            if self.root_node_counts[i].0 == m {
                self.root_node_counts[i].1 += delta;
                return;
            }
        }
        if self.root_node_len < MAX_MOVES {
            self.root_node_counts[self.root_node_len] = (m, delta);
            self.root_node_len += 1;
        }
    }
    #[inline]
    fn best_root_nodes(&self, best: Move) -> u64 {
        for i in 0..self.root_node_len {
            if self.root_node_counts[i].0 == best {
                return self.root_node_counts[i].1;
            }
        }
        0
    }
    fn set_pv(&mut self, ply: usize, m: Move) {
        self.pv[ply][ply] = m;
        let end = self.pvlen[ply + 1].max(ply + 1);
        let (left, right) = self.pv.split_at_mut(ply + 1);
        left[ply][ply + 1..end].copy_from_slice(&right[0][ply + 1..end]);
        self.pvlen[ply] = end;
    }
    fn qsearch(&mut self, b: &Board, ply: usize, mut alpha: i32, beta: i32) -> Result<i32, ()> {
        self.tick(ply)?;
        let pv = beta - alpha > 1;
        if pv {
            self.pvlen[ply] = ply;
        }
        if let Some(v) = self.terminal(b, ply) {
            return Ok(v);
        }
        let check = !b.checkers().is_empty();
        let key = b.hash();
        let clock = b.halfmove_clock();
        if ply + 1 >= MAX_PLY {
            if !has_legal(b) {
                return Ok(if check {
                    -MATE + ply as i32
                } else {
                    self.draw_score(ply)
                });
            }
            self.stack.sync(b, ply, self.model);
            let raw = self.stack.eval(b, ply, self.model);
            return Ok(self.correct_eval(b, raw));
        }
        let probe = self.tt.probe(key);
        let tt_pv = pv || probe.is_some_and(|e| e.tt_pv);
        let ttmove = probe.and_then(|e| e.best_move());
        if !pv && ply > 0 {
            if let Some(e) = probe {
                let s = e.value(ply);
                if e.clock_ok(clock) && e.cuts(s, alpha, beta) {
                    return Ok(s);
                }
            }
        }
        let raw_eval = if check {
            0
        } else if let Some(e) = probe {
            e.eval as i32
        } else {
            self.stack.sync(b, ply, self.model);
            self.stack.eval(b, ply, self.model)
        };
        let static_eval = if check {
            -INF
        } else {
            self.correct_eval(b, raw_eval)
        };
        let orig = alpha;
        let mut best = static_eval;
        let mut bm = None;
        if !check {
            if best >= beta {
                return Ok(if has_legal(b) {
                    best
                } else {
                    self.draw_score(ply)
                });
            }
            if self.selective
                && !pv
                && static_eval + 1150 < alpha
                && (b.colored_pieces(b.side_to_move(), Piece::Pawn).0
                    & rank7_mask(b.side_to_move()))
                    == 0
            {
                return Ok(static_eval);
            }
            alpha = alpha.max(best);
        }
        let mut moves = MoveList::new(b, !check);
        if !moves.any_legal {
            return Ok(if check {
                -MATE + ply as i32
            } else {
                self.draw_score(ply)
            });
        }
        if check || probe.is_some() {
            self.stack.sync(b, ply, self.model);
        }
        let defer = self.score_moves(b, &mut moves, ttmove, ply, 0);
        let stm = usize::from(b.side_to_move() == Color::Black);
        let ext = self.frames[ply].extensions;
        let mut searched_any = false;
        for i in 0..moves.len {
            if i == 1 && defer {
                self.finish_see(b, &mut moves);
            }
            let v = moves.pick(i);
            let m = v.move_val();
            if self.selective && !check {
                let delta_fail =
                    !v.has_promo() && static_eval + cap_value(v.cap_code()) + 170 < alpha;
                if delta_fail {
                    if !gives_check(b, m) {
                        continue;
                    }
                    if v.exchange != SEE_GOOD && !see_ge(b, m, -100) {
                        continue;
                    }
                } else {
                    let ok = if v.exchange == SEE_GOOD {
                        true
                    } else if v.exchange == SEE_BAD {
                        gives_check(b, m) && see_ge(b, m, -100)
                    } else if see_ge(b, m, 0) {
                        true
                    } else {
                        gives_check(b, m) && see_ge(b, m, -100)
                    };
                    if !ok {
                        continue;
                    }
                }
            }
            let mut child = b.clone();
            child.play_unchecked(m);
            self.tt.prefetch(child.hash());
            searched_any = true;
            let mv_key = piece_to_raw(stm, v.moved_code(), v.to_sq());
            self.prepare_child_raw(b, m, mv_key, ply, ext, false);
            self.reps.push(repetition_key(&child));
            let result = self.qsearch(&child, ply + 1, -beta, -alpha);
            self.reps.pop();
            let s = -result?;
            if s > best {
                best = s;
                bm = Some(m);
            }
            if s > alpha {
                alpha = s;
                if pv {
                    self.set_pv(ply, m);
                }
                if alpha >= beta {
                    break;
                }
            }
        }
        if check || searched_any {
            let flag = if best >= beta {
                LOWER
            } else if best > orig {
                EXACT
            } else {
                UPPER
            };
            self.tt
                .store(key, bm, best, 0, flag, raw_eval, clock, ply, tt_pv);
        }
        Ok(best)
    }
    #[allow(clippy::too_many_arguments)]
    fn search(
        &mut self,
        b: &Board,
        mut depth: i32,
        ply: usize,
        mut alpha: i32,
        mut beta: i32,
        allow_null: bool,
        excluded: Option<Move>,
    ) -> Result<i32, ()> {
        if depth <= 0 || ply + 1 >= MAX_PLY {
            return self.qsearch(b, ply, alpha, beta);
        }
        self.tick(ply)?;
        if beta - alpha > 1 {
            self.pvlen[ply] = ply;
        }
        if let Some(v) = self.terminal(b, ply) {
            return Ok(v);
        }
        let root = ply == 0;
        let check = !b.checkers().is_empty();
        if !root {
            alpha = alpha.max(-MATE + ply as i32);
            beta = beta.min(MATE - ply as i32 - 1);
            if alpha >= beta {
                return Ok(alpha);
            }
        }
        let pv = beta - alpha > 1;
        let orig = alpha;
        let mut ext = self.frames[ply].extensions;
        if self.selective && check && ext < 8 {
            depth += 1;
            ext += 1;
        }
        let key = b.hash();
        let clock = b.halfmove_clock();
        let probe = self.tt.probe(key);
        let tt_pv = pv || probe.is_some_and(|e| e.tt_pv);
        let ttmove = probe.and_then(|e| e.best_move());
        let tscore = probe.map(|e| e.value(ply)).unwrap_or(0);

        if !root && excluded.is_none() && !pv {
            if let Some(e) = probe {
                if e.clock_ok(clock) && e.depth as i32 >= depth && e.cuts(tscore, alpha, beta) {
                    if tscore >= beta {
                        if let Some(tm) = ttmove {
                            if b.is_legal(tm) && capture(b, tm).is_none() && tm.promotion.is_none()
                            {
                                let thr = enemy_attacks(b);
                                self.update_quiet(b, tm, ply, (depth * depth).min(400), thr);
                            }
                        }
                    }
                    return Ok(tscore);
                }
            }
        }

        let raw_eval = if check {
            0
        } else if let Some(e) = probe {
            e.eval as i32
        } else {
            self.stack.sync(b, ply, self.model);
            self.stack.eval(b, ply, self.model)
        };
        let static_eval = if check {
            0
        } else {
            self.correct_eval(b, raw_eval)
        };
        self.frames[ply].eval = if check { None } else { Some(static_eval) };
        let improving =
            ply >= 2 && !check && self.frames[ply - 2].eval.is_some_and(|v| static_eval > v);
        let stm = usize::from(b.side_to_move() == Color::Black);

        if self.selective
            && !root
            && excluded.is_none()
            && !check
            && !pv
            && beta.abs() < MATE_THRESHOLD
        {
            let rfp_margin = 75 * depth + 5 * depth * depth - 25 * (improving as i32);
            if depth <= 7 && static_eval - rfp_margin >= beta {
                return Ok(if has_legal(b) {
                    (static_eval + beta).div_euclid(2)
                } else {
                    self.draw_score(ply)
                });
            }
            if depth <= 3 && static_eval + 180 + 120 * depth < alpha {
                let razor = self.qsearch(b, ply, alpha, beta)?;
                if razor <= alpha {
                    return Ok(razor);
                }
            }
            if allow_null && depth >= 3 && static_eval >= beta && nonpawn(b) >= 500 && clock < 80 {
                let r = 3 + depth / 3 + ((static_eval - beta) / 200).clamp(0, 3);
                let nmp_skip = probe.is_some_and(|e| {
                    e.clock_ok(clock)
                        && e.depth as i32 >= depth - r
                        && e.flag == UPPER
                        && tscore < beta
                });
                if !nmp_skip {
                    if !has_legal(b) {
                        return Ok(self.draw_score(ply));
                    }
                    if let Some(nb) = b.null_move() {
                        self.tt.prefetch(nb.hash());
                        self.stack.sync(b, ply, self.model);
                        self.stack.note_null(ply + 1, b.hash());
                        self.frames[ply + 1] = Node {
                            previous: None,
                            extensions: ext,
                            eval: None,
                            cut_node: !self.frames[ply].cut_node,
                            rep_floor: self.reps.len(),
                        };
                        self.reps.push(repetition_key(&nb));
                        let result =
                            self.search(&nb, depth - r, ply + 1, -beta, 1 - beta, false, None);
                        self.reps.pop();
                        let s = -result?;
                        if s >= beta {
                            if depth < 10 {
                                return Ok(s.min(MATE_THRESHOLD - 1));
                            }
                            let saved = self.frames[ply];
                            self.frames[ply].cut_node = false;
                            let v = self.search(
                                b,
                                (depth - r).max(1),
                                ply,
                                beta - 1,
                                beta,
                                false,
                                None,
                            )?;
                            self.frames[ply] = saved;
                            if v >= beta {
                                return Ok(s.min(MATE_THRESHOLD - 1));
                            }
                        }
                    }
                }
            }
            let pb = beta + 180 - 30 * (improving as i32);
            let skip = probe.is_some_and(|e| {
                e.clock_ok(clock)
                    && e.depth as i32 >= depth - 3
                    && (e.flag == EXACT || e.flag == UPPER)
                    && tscore < pb
            });
            if depth >= 5 && pb.abs() < MATE_THRESHOLD && !skip {
                let mut caps = MoveBuf::<96>::new(b, true);
                let defer = self.score_moves(b, &mut caps, ttmove, ply, 0);
                let mut pc_synced = false;
                for i in 0..caps.len {
                    if i == 1 && defer {
                        self.finish_see(b, &mut caps);
                    }
                    let v = caps.pick(i);
                    let m = v.move_val();
                    let thr = (pb - static_eval).max(0);
                    let ok = if v.exchange == SEE_BAD {
                        false
                    } else if v.exchange == SEE_GOOD && thr == 0 {
                        true
                    } else {
                        see_ge(b, m, thr)
                    };
                    if !ok {
                        continue;
                    }
                    let mut child = b.clone();
                    child.play_unchecked(m);
                    self.tt.prefetch(child.hash());
                    if !pc_synced {
                        self.stack.sync(b, ply, self.model);
                        pc_synced = true;
                    }
                    let mv_key = piece_to_raw(stm, v.moved_code(), v.to_sq());
                    self.prepare_child_raw(b, m, mv_key, ply, ext, true);
                    self.reps.push(repetition_key(&child));
                    let r = self.qsearch(&child, ply + 1, -pb, 1 - pb).and_then(|s| {
                        if -s >= pb {
                            self.search(&child, depth - 4, ply + 1, -pb, 1 - pb, true, None)
                        } else {
                            Ok(s)
                        }
                    });
                    self.reps.pop();
                    let s = -r?;
                    if s >= pb {
                        self.tt.store(
                            key,
                            Some(m),
                            s,
                            depth - 3,
                            LOWER,
                            raw_eval,
                            clock,
                            ply,
                            tt_pv,
                        );
                        return Ok(s);
                    }
                }
            }
        }
        if self.selective && depth >= 4 && ttmove.is_none() && !root && !check && excluded.is_none()
        {
            depth -= 1;
        }
        let mut singular_ext = 0i32;
        let mut singular_mv = None;
        if self.selective
            && !root
            && excluded.is_none()
            && !check
            && depth >= 8
            && ext < 8
            && tscore.abs() < MATE_THRESHOLD
        {
            if let (Some(e), Some(tm)) = (probe, ttmove) {
                if e.clock_ok(clock)
                    && e.depth as i32 >= depth - 3
                    && (e.flag == EXACT || e.flag == LOWER)
                    && b.is_legal(tm)
                {
                    let sb = tscore - 2 * depth;
                    let saved = self.frames[ply];
                    self.frames[ply].cut_node = false;
                    let v = self.search(b, (depth - 1) / 2, ply, sb - 1, sb, false, Some(tm))?;
                    self.frames[ply] = saved;
                    singular_mv = Some(tm);
                    if v < sb {
                        singular_ext = if !pv && v < sb - 20 && ext < 7 { 2 } else { 1 };
                    } else if !pv && sb >= beta {
                        return Ok(sb);
                    } else if !tt_pv && tscore >= beta {
                        singular_ext = -1;
                    }
                }
            }
        }
        let mut picker = MovePicker::new(ttmove);
        let mut synced = false;
        let mut best = -INF;
        let mut bm = None;
        let mut bm_quiet = false;
        let mut searched = 0usize;
        let mut quiet_count = 0i32;
        let mut tried = [MaybeUninit::<u16>::uninit(); MAX_MOVES];
        let mut tried_len = 0usize;
        let mut tried_caps = [MaybeUninit::<u16>::uninit(); 128];
        let mut tried_caps_len = 0usize;
        let mut tt_cap = false;

        while let Some(v) = picker.next(
            b,
            self.history,
            &self.frames,
            &self.killers,
            ply,
            excluded,
            root,
            self.root_moves.as_ref(),
        ) {
            if !synced {
                if check || probe.is_some() {
                    self.stack.sync(b, ply, self.model);
                }
                synced = true;
            }
            let m = v.move_val();
            let from = v.from_sq();
            let to = v.to_sq();
            let moved = v.moved_code();
            let cap_code = v.cap_code();
            let quiet = cap_code == NO_CAP && !v.has_promo();
            if searched == 0 && Some(m) == ttmove {
                tt_cap = !quiet;
            }
            let hist = if quiet && searched > 0 {
                if v.score < 800_000 {
                    v.score
                } else {
                    let thr = picker.threatened(b);
                    self.history_score_raw(stm, from, to, moved, ply, thr)
                }
            } else {
                0
            };
            if quiet {
                quiet_count += 1;
            }
            let mut gc: Option<bool> = None;
            if self.selective
                && searched > 0
                && !root
                && !check
                && !v.has_promo()
                && Some(m) != ttmove
                && best > -MATE_THRESHOLD
            {
                let is_check = |gc: &mut Option<bool>| *gc.get_or_insert_with(|| gives_check(b, m));
                if quiet && !pv {
                    if depth <= 7
                        && quiet_count > (3 + depth * depth) / (2 - (improving as i32))
                        && !is_check(&mut gc)
                    {
                        picker.skip_quiets();
                        continue;
                    }
                    if depth <= 6 && static_eval + 100 * depth + 80 <= alpha && !is_check(&mut gc) {
                        picker.skip_quiets();
                        continue;
                    }
                    if depth <= 4 && hist < -2000 * depth && !is_check(&mut gc) {
                        continue;
                    }
                }
                if depth <= 7 && gc != Some(true) {
                    let thr = if quiet {
                        -20 * depth * depth
                    } else {
                        -90 * depth
                    };
                    if v.exchange != SEE_GOOD && !see_ge(b, m, thr) && !is_check(&mut gc) {
                        continue;
                    }
                }
            }
            let mut child = b.clone();
            child.play_unchecked(m);
            self.tt.prefetch(child.hash());
            let gives_check = gc.unwrap_or_else(|| !child.checkers().is_empty());
            if root
                && self.tid == 0
                && self.report_currmove
                && self.search_start.elapsed().as_millis() >= 3000
            {
                println!(
                    "info depth {} currmove {} currmovenumber {}",
                    self.current_depth,
                    format_move(b, m, self.chess960),
                    searched + 1
                );
                let _ = io::stdout().flush();
            }
            let extension = if singular_mv == Some(m) {
                singular_ext
            } else {
                0
            };
            let d = (depth - 1 + extension).max(0);
            let child_ext = ext + extension.max(0) as u8;
            let child_cut = if searched == 0 {
                if pv {
                    false
                } else {
                    !self.frames[ply].cut_node
                }
            } else {
                true
            };
            let mv_key = piece_to_raw(stm, moved, to);
            self.prepare_child_raw(b, m, mv_key, ply, child_ext, child_cut);
            let mut reduction = 0;
            if self.selective
                && depth >= 3
                && searched >= 1 + (pv as usize)
                && (quiet || (!pv && v.exchange == SEE_BAD))
                && !check
                && !gives_check
                && extension <= 0
            {
                let mut r = self.reductions[depth.min((MAX_PLY - 1) as i32) as usize * MAX_MOVES
                    + (searched + 1).min(MAX_MOVES - 1)] as i32;
                if !pv {
                    r += LMR_SCALE;
                }
                if !improving && ply > 0 {
                    r += 768;
                }
                if self.frames[ply].cut_node {
                    r += LMR_SCALE;
                }
                if tt_pv {
                    r -= LMR_SCALE;
                }
                if tt_cap {
                    r += 512;
                }
                if self.tid > 0 && ((depth + self.tid as i32 + searched as i32) & 7) == 0 {
                    r += 512;
                }
                if self.killers[ply].contains(&Some(m)) {
                    r -= LMR_SCALE;
                }
                if quiet {
                    r -= hist / 10;
                }
                reduction = ((r + 512) >> 10).clamp(0, (d - 1).max(0));
            }
            let nodes_before = if root { self.nodes } else { 0 };
            self.reps.push(repetition_key(&child));
            let r = if searched == 0 {
                self.search(&child, d, ply + 1, -beta, -alpha, true, None)
            } else {
                self.search(
                    &child,
                    d - reduction,
                    ply + 1,
                    -alpha - 1,
                    -alpha,
                    true,
                    None,
                )
                .and_then(|mut s| {
                    if reduction > 0 && -s > alpha {
                        self.frames[ply + 1].cut_node = !self.frames[ply].cut_node;
                        s = self.search(&child, d, ply + 1, -alpha - 1, -alpha, true, None)?;
                    }
                    if pv && -s > alpha && -s < beta {
                        self.frames[ply + 1].cut_node = false;
                        s = self.search(&child, d, ply + 1, -beta, -alpha, true, None)?;
                    }
                    Ok(s)
                })
            };
            self.reps.pop();
            if root {
                self.record_root_nodes(m, self.nodes - nodes_before);
            }
            let s = -r?;
            searched += 1;
            if s > best {
                best = s;
                bm = Some(m);
                bm_quiet = quiet;
            }
            if s > alpha {
                alpha = s;
                if pv {
                    self.set_pv(ply, m);
                }
                if alpha >= beta {
                    if excluded.is_none() {
                        let bonus = (24 * depth * depth + 40 * depth).min(1600);
                        for slot in &tried_caps[..tried_caps_len] {
                            // Safety: `tried_caps[..tried_caps_len]` is initialized before `tried_caps_len` advances.
                            let idx = unsafe { slot.assume_init() } as usize;
                            self.history.cap[idx] = gravity(self.history.cap[idx], -bonus);
                        }
                        if quiet {
                            if self.killers[ply][0] != Some(m) {
                                self.killers[ply][1] = self.killers[ply][0];
                                self.killers[ply][0] = Some(m);
                            }
                            let thr = picker.threatened(b);
                            let p1 = self.frames[ply].previous;
                            let p2 = if ply >= 2 {
                                self.frames[ply - 1].previous
                            } else {
                                None
                            };
                            self.update_quiet_raw(stm, from, to, mv_key, p1, p2, bonus, thr);
                            if let Some(p) = p1 {
                                self.history.counter[p] = Some(m);
                            }
                            for slot in &tried[..tried_len] {
                                // Safety: `tried[..tried_len]` is initialized before `tried_len` advances.
                                let packed = unsafe { slot.assume_init() };
                                let o_from = (packed & 63) as usize;
                                let o_to = ((packed >> 6) & 63) as usize;
                                let o_moved = (packed >> 12) as usize;
                                let o_key = piece_to_raw(stm, o_moved, o_to);
                                self.update_quiet_raw(
                                    stm, o_from, o_to, o_key, p1, p2, -bonus, thr,
                                );
                            }
                        } else if cap_code != NO_CAP {
                            let i = mv_key * 6 + cap_code as usize;
                            self.history.cap[i] = gravity(self.history.cap[i], bonus);
                        }
                    }
                    break;
                }
            }
            if quiet {
                tried[tried_len].write((v.mv & 0x0FFF) | ((moved as u16) << 12));
                tried_len += 1;
            } else if cap_code != NO_CAP && tried_caps_len < 128 {
                tried_caps[tried_caps_len].write((mv_key * 6 + cap_code as usize) as u16);
                tried_caps_len += 1;
            }
        }
        if searched == 0 {
            return Ok(if excluded.is_some() {
                orig
            } else if check {
                -MATE + ply as i32
            } else {
                self.draw_score(ply)
            });
        }
        if excluded.is_none() && !(root && self.root_moves.is_some()) {
            let flag = if best >= beta {
                LOWER
            } else if best > orig {
                EXACT
            } else {
                UPPER
            };
            if !check
                && (bm.is_none() || bm_quiet)
                && (flag == EXACT
                    || (flag == LOWER && best > static_eval)
                    || (flag == UPPER && best < static_eval))
            {
                self.update_correction(b, raw_eval, best, depth);
            }
            self.tt
                .store(key, bm, best, depth, flag, raw_eval, clock, ply, tt_pv);
        }
        Ok(best)
    }
    fn pv_text(&self, b: &Board, chess960: bool) -> String {
        let mut board = b.clone();
        let mut moves = Vec::new();
        for &m in &self.pv[0][..self.pvlen[0]] {
            if !board.is_legal(m) {
                break;
            }
            moves.push(format_move(&board, m, chess960));
            board.play_unchecked(m);
        }
        moves.join(" ")
    }
}

fn reductions() -> &'static [i16] {
    static RED: std::sync::OnceLock<Vec<i16>> = std::sync::OnceLock::new();
    RED.get_or_init(|| {
        let mut r = vec![0i16; MAX_PLY * MAX_MOVES];
        for d in 1..MAX_PLY {
            for m in 1..MAX_MOVES {
                let val = 0.90 + (d as f64).ln() * (m as f64).ln() / 2.15;
                r[d * MAX_MOVES + m] = (val * LMR_SCALE as f64).round() as i16;
            }
        }
        r
    })
    .as_slice()
}

pub fn initialize() {
    let _ = reductions();
}

struct ThreadOutcome {
    best: Move,
    score: i32,
    depth: u8,
    seldepth: usize,
    nodes: u64,
    pv: String,
}

#[allow(clippy::too_many_arguments)]
fn run_worker(
    tid: usize,
    model: &Model,
    tt: &Table,
    history: &mut History,
    b: &Board,
    reps: Vec<u64>,
    root_rep: usize,
    limits: &Limits,
    stop: &AtomicBool,
    local_stop: &AtomicBool,
    deadline: Option<Instant>,
    total_nodes: &AtomicU64,
    fallback_best: Move,
    legal_count: usize,
    ply_in_game: usize,
    prev_game_score: Option<i32>,
    now: Instant,
) -> ThreadOutcome {
    let mut w = Worker {
        model,
        tt,
        history,
        stop,
        local_stop,
        deadline,
        stack: EvalStack::new(model),
        frames: [Node::default(); MAX_PLY],
        killers: [[None; 2]; MAX_PLY],
        reps,
        root_rep,
        nodes: 0,
        max_nodes: limits.nodes,
        seldepth: 0,
        selective: limits.selective,
        chess960: limits.chess960,
        report_currmove: !limits.silent,
        search_start: now,
        current_depth: 0,
        tid,
        root_moves: limits.root_moves.clone(),
        root_node_counts: [(EMPTY, 0); MAX_MOVES],
        root_node_len: 0,
        reductions: reductions(),
        pv: vec![[EMPTY; MAX_PLY]; MAX_PLY],
        pvlen: [0; MAX_PLY],
    };
    let mut best = fallback_best;
    let mut prev_best = fallback_best;
    let mut stability = 0usize;
    let mut previous = 0i32;
    let mut last_drop = 0i32;
    let mut completed_depth = 0u8;
    let mut best_pv = String::new();
    let mut iteration_ms = 0u64;
    let single_reply = legal_count == 1
        && limits.depth.is_none()
        && limits.nodes.is_none()
        && limits.movetime_ms.is_none()
        && !limits.infinite;
    let max_depth = if single_reply {
        2
    } else {
        limits
            .depth
            .unwrap_or(if limits.infinite { 126 } else { 112 })
            .min(126)
    };
    let start_d = if tid == 0 { 1 } else { 1 + (tid % 2) as u8 };

    'depths: for d in start_d..=max_depth {
        if w.stopped() {
            break;
        }
        w.current_depth = d as i32;
        if tid == 0 && d > 1 {
            let elapsed = now.elapsed().as_millis() as u64;
            if single_reply && elapsed >= 5 {
                break;
            }
            if let Some(s) = limits.soft_ms {
                let mut scaled_soft = s;
                if d >= 5 {
                    const STAB_SCALE: [f64; 7] = [1.22, 1.12, 1.04, 0.96, 0.89, 0.83, 0.78];
                    let bm_frac = w.best_root_nodes(best) as f64 / w.nodes.max(1) as f64;
                    let node_scale = (1.40 - 0.75 * bm_frac).clamp(0.68, 1.32);
                    let fall_scale = (1.0 + (last_drop as f64) * 0.005).clamp(1.0, 1.45);
                    let phase_scale = if ply_in_game < 16 {
                        0.60 + 0.40 * (ply_in_game as f64 / 16.0)
                    } else if ply_in_game < 64 {
                        1.08
                    } else {
                        1.0
                    };
                    let cap = limits.hard_ms.unwrap_or(s.saturating_mul(2)) as f64;
                    scaled_soft = ((s as f64)
                        * STAB_SCALE[stability]
                        * node_scale
                        * fall_scale
                        * phase_scale)
                        .clamp(1.0, cap) as u64;
                }
                if elapsed >= scaled_soft
                    || (d >= 6 && elapsed.saturating_add((iteration_ms * 12) / 10) >= scaled_soft)
                {
                    break;
                }
            }
        }
        let started = Instant::now();
        let mut delta = if d >= 5 && limits.selective && previous.abs() < MATE_THRESHOLD {
            (16 + (previous * previous) / 16384).min(INF)
        } else {
            INF
        };
        let mut alpha = (previous - delta).max(-INF);
        let mut beta = (previous + delta).min(INF);
        let mut search_depth = d as i32;
        let mut fail_high = 0i32;
        let nodes_start = w.nodes;
        w.root_node_len = 0;

        let score = loop {
            let v = match w.search(b, search_depth, 0, alpha, beta, true, None) {
                Ok(v) => v,
                Err(()) => break 'depths,
            };
            if v <= alpha && alpha > -INF {
                beta = (alpha + beta) / 2;
                alpha = (alpha - delta).max(-INF);
                fail_high = 0;
                search_depth = d as i32;
            } else if v >= beta && beta < INF {
                beta = (beta + delta).min(INF);
                if v < MATE_THRESHOLD && fail_high < 3 {
                    fail_high += 1;
                    search_depth = (d as i32 - fail_high).max(1);
                } else {
                    search_depth = d as i32;
                }
            } else {
                break v;
            }
            delta = (delta + delta / 2).min(INF);
        };
        let iter_drop = if d >= 5 { previous - score } else { 0 };
        let game_drop = if d >= 5 {
            prev_game_score.map_or(0, |gs| gs - score)
        } else {
            0
        };
        last_drop = iter_drop.max(game_drop).max(0);
        previous = score;
        completed_depth = d;
        if w.pvlen[0] > 0 && b.is_legal(w.pv[0][0]) {
            best = w.pv[0][0];
            if best == prev_best {
                stability = (stability + 1).min(6);
            } else {
                stability = 0;
                prev_best = best;
            }
        }
        best_pv = w.pv_text(b, limits.chess960);
        let iter_nodes = w.nodes - nodes_start;
        let all_nodes = if limits.threads <= 1 {
            w.nodes
        } else {
            total_nodes.fetch_add(iter_nodes, Ordering::Relaxed) + iter_nodes
        };
        let elapsed = now.elapsed().as_millis().max(1) as u64;
        iteration_ms = started.elapsed().as_millis().max(1) as u64;
        if tid == 0 && !limits.silent {
            let score_text = if score.abs() >= MATE_THRESHOLD {
                let m = (MATE - score.abs() + 1) / 2;
                format!("mate {}", if score >= 0 { m } else { -m })
            } else {
                format!("cp {score}")
            };
            println!(
                "info depth {} seldepth {} score {} nodes {} nps {} hashfull {} tbhits 0 time {} pv {}",
                d,
                w.seldepth,
                score_text,
                all_nodes,
                all_nodes.saturating_mul(1000) / elapsed,
                tt.hashfull(),
                elapsed,
                best_pv
            );
            let _ = io::stdout().flush();
        }
        if score.abs() >= MATE_THRESHOLD && MATE - score.abs() <= d as i32 {
            break;
        }
    }
    if tid == 0 && limits.threads > 1 {
        local_stop.store(true, Ordering::Relaxed);
    }
    ThreadOutcome {
        best,
        score: previous,
        depth: completed_depth,
        seldepth: w.seldepth,
        nodes: w.nodes,
        pv: best_pv,
    }
}

fn select_best_thread(outcomes: &[ThreadOutcome]) -> usize {
    if outcomes.len() <= 1 {
        return 0;
    }
    if let Some((idx, _)) = outcomes
        .iter()
        .enumerate()
        .filter(|(_, o)| o.depth > 0 && o.score >= MATE_THRESHOLD)
        .max_by_key(|(_, o)| (o.score, o.depth))
    {
        return idx;
    }
    let min_score = outcomes
        .iter()
        .filter(|o| o.depth > 0)
        .map(|o| o.score)
        .min()
        .unwrap_or(0);
    let mut best_mv = outcomes[0].best;
    let mut best_vote = i64::MIN;
    for o in outcomes.iter().filter(|o| o.depth > 0) {
        let mut vote = 0i64;
        for c in outcomes.iter().filter(|c| c.depth > 0 && c.best == o.best) {
            vote += ((c.score - min_score + 10).max(1) as i64) * (c.depth as i64);
        }
        if vote > best_vote {
            best_vote = vote;
            best_mv = o.best;
        }
    }
    outcomes
        .iter()
        .enumerate()
        .filter(|(_, o)| o.depth > 0 && o.best == best_mv)
        .max_by_key(|(idx, o)| (o.depth, o.score, usize::MAX - *idx))
        .map(|(idx, _)| idx)
        .unwrap_or(0)
}

pub fn think(
    model: &Model,
    table: &mut Table,
    state: &mut SearchState,
    b: &Board,
    prior: &[u64],
    limits: Limits,
    stop: &AtomicBool,
) -> Option<(Move, u64)> {
    table.next_search();
    let threads = limits.threads.clamp(1, 256);
    state.resize(threads);
    let now = Instant::now();
    let hard = limits
        .hard_ms
        .or(limits.movetime_ms)
        .map(|v| now + Duration::from_millis(v.max(1)));
    let mut reps = Vec::with_capacity(prior.len() + 2 * MAX_PLY + 1);
    reps.extend_from_slice(prior);
    let root_key = repetition_key(b);
    if reps.last() != Some(&root_key) {
        reps.push(root_key);
    }
    let root_rep = reps.len() - 1;
    let legal = MoveList::new(b, false);
    let allowed = legal
        .items()
        .iter()
        .map(|v| v.move_val())
        .find(|m| limits.root_moves.as_ref().map_or(true, |r| r.contains(m)));
    let Some(fallback) = allowed else {
        if !limits.silent {
            println!("bestmove 0000");
            let _ = io::stdout().flush();
        }
        return None;
    };

    let stm_idx = usize::from(b.side_to_move() == Color::Black);
    let prev_game_score = state.last_score[stm_idx];
    let ply_in_game = prior.len();
    let legal_count = legal.len;

    let local_stop = AtomicBool::new(false);
    let total_nodes = AtomicU64::new(0);

    let (chosen, win_score, sum_nodes) = if threads == 1 {
        let out = run_worker(
            0,
            model,
            table,
            &mut state.histories[0],
            b,
            reps,
            root_rep,
            &limits,
            stop,
            &local_stop,
            hard,
            &total_nodes,
            fallback,
            legal_count,
            ply_in_game,
            prev_game_score,
            now,
        );
        (out.best, out.score, out.nodes)
    } else {
        let mut hist_iter = state.histories.iter_mut();
        let h0 = hist_iter.next().unwrap();
        let outcomes = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(threads - 1);
            for (offset, h) in hist_iter.enumerate() {
                let tid = offset + 1;
                let reps_c = reps.clone();
                let lim_ref = &limits;
                let tt_ref = &*table;
                let ls_ref = &local_stop;
                let tn_ref = &total_nodes;
                handles.push(s.spawn(move || {
                    run_worker(
                        tid,
                        model,
                        tt_ref,
                        h,
                        b,
                        reps_c,
                        root_rep,
                        lim_ref,
                        stop,
                        ls_ref,
                        None,
                        tn_ref,
                        fallback,
                        legal_count,
                        ply_in_game,
                        prev_game_score,
                        now,
                    )
                }));
            }
            let main_out = run_worker(
                0,
                model,
                table,
                h0,
                b,
                reps,
                root_rep,
                &limits,
                stop,
                &local_stop,
                hard,
                &total_nodes,
                fallback,
                legal_count,
                ply_in_game,
                prev_game_score,
                now,
            );
            let mut all = Vec::with_capacity(threads);
            all.push(main_out);
            for handle in handles {
                all.push(handle.join().expect("SMP worker panicked"));
            }
            all
        });
        let win_idx = select_best_thread(&outcomes);
        let sum_n: u64 = outcomes.iter().map(|o| o.nodes).sum();
        if win_idx != 0 && !limits.silent {
            let win = &outcomes[win_idx];
            let elapsed = now.elapsed().as_millis().max(1) as u64;
            let score_text = if win.score.abs() >= MATE_THRESHOLD {
                let m = (MATE - win.score.abs() + 1) / 2;
                format!("mate {}", if win.score >= 0 { m } else { -m })
            } else {
                format!("cp {}", win.score)
            };
            println!(
                "info depth {} seldepth {} score {} nodes {} nps {} hashfull {} tbhits 0 time {} pv {}",
                win.depth,
                win.seldepth,
                score_text,
                sum_n,
                sum_n.saturating_mul(1000) / elapsed,
                table.hashfull(),
                elapsed,
                win.pv
            );
            let _ = io::stdout().flush();
        }
        (outcomes[win_idx].best, outcomes[win_idx].score, sum_n)
    };
    state.last_score[stm_idx] = Some(win_score);

    if limits.infinite
        && limits.depth.is_none()
        && limits.nodes.is_none()
        && limits.movetime_ms.is_none()
        && limits.hard_ms.is_none()
    {
        while !stop.load(Ordering::Relaxed) {
            std::thread::sleep(Duration::from_millis(5));
        }
    }
    if !limits.silent {
        println!("bestmove {}", format_move(b, chosen, limits.chess960));
        let _ = io::stdout().flush();
    }
    Some((chosen, sum_nodes))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn clock_is_conservative() {
        let (s, h) = clock_budget(5000, 2000, 100, 0);
        assert!(s <= h && h < 2000);
        assert_eq!(
            clock_budget(180000, 2000, 100, 0),
            clock_budget(180000, 2000, 100, 30)
        );
    }
    #[test]
    fn clock_blitz_2plus1_smooth() {
        let (s_start, h_start) = clock_budget(120_000, 1000, 100, 0);
        assert!(s_start >= 4500 && h_start >= 7000);
        let (s_low, h_low) = clock_budget(7500, 1000, 100, 0);
        assert!(s_low >= 900 && h_low <= 2500);
    }
    #[test]
    fn startpos_moves() {
        let l = MoveList::new(&Board::default(), false);
        assert_eq!(l.len, 20);
        let n = MoveList::new(&Board::default(), true);
        assert!(n.any_legal);
        assert_eq!(n.len, 0);
    }
    #[test]
    fn gives_check_matches_played_legal_moves() {
        let positions = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "4k3/8/8/8/8/8/4B3/4R1K1 w - - 0 1",
            "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",
            "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
            "4k3/P7/8/8/8/8/8/4K3 w - - 0 1",
        ];
        for fen in positions {
            let b: Board = fen.parse().unwrap();
            let moves = MoveBuf::<MAX_MOVES>::new(&b, false);
            for item in moves.items() {
                let m = item.move_val();
                let mut child = b.clone();
                child.play_unchecked(m);
                assert_eq!(
                    gives_check(&b, m),
                    !child.checkers().is_empty(),
                    "position {fen}, move {m}"
                );
            }
        }
    }
    #[test]
    fn legal_empty() {
        let b: Board = "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1".parse().unwrap();
        assert!(!MoveList::new(&b, true).any_legal);
        assert!(b.checkers().is_empty());
    }
    #[test]
    fn tt_mate_and_clock() {
        let mut tt = Table::new(1);
        tt.store(123, None, MATE - 7, 6, LOWER, 20, 10, 3, false);
        let e = tt.probe(123).unwrap();
        assert_eq!(e.value(5), MATE - 9);
        assert!(e.clock_ok(20));
        assert!(!e.clock_ok(90));
        tt.clear();
        assert!(tt.probe(123).is_none());
    }
    #[test]
    fn tt_entry_size_and_protection() {
        assert_eq!(std::mem::size_of::<AtomicSlot>(), 16);
        assert_eq!(std::mem::size_of::<Bucket>(), 64);
        assert_eq!(std::mem::align_of::<Bucket>(), 64);
        let b: Board = "4k3/P7/8/8/8/8/8/4K3 w - - 0 1".parse().unwrap();
        let promo = cozy_chess::util::parse_uci_move(&b, "a7a8q").unwrap();
        let tt = Table::new(1);
        tt.store(999, Some(promo), 120, 8, LOWER, 100, 0, 2, false);
        tt.store(999, None, 40, 0, EXACT, 100, 0, 2, false);
        let e = tt.probe(999).unwrap();
        assert_eq!(e.depth, 8);
        assert_eq!(e.flag, LOWER);
        assert_eq!(e.best_move(), Some(promo));
    }
    #[test]
    fn history_gravity() {
        let mut h = 0;
        for _ in 0..1000 {
            h = gravity(h, 1600);
        }
        assert!(h <= HISTORY_LIMIT as i16);
        for _ in 0..1000 {
            h = gravity(h, -1600);
        }
        assert!(h >= -HISTORY_LIMIT as i16);
    }
    #[test]
    fn noisy_keeps_ep_and_promo() {
        let b: Board = "4k3/P7/8/3pP3/8/8/8/4K3 w - d6 0 1".parse().unwrap();
        let l = MoveList::new(&b, true);
        assert_eq!(l.len, 5);
        assert!(l.items().iter().all(|m| tactical(&b, m.move_val())));
    }
    #[test]
    fn insufficient_same_color() {
        let b: Board = "7k/8/8/8/8/4B3/8/K1B5 w - - 0 1".parse().unwrap();
        assert!(insufficient(&b));
    }
    #[test]
    fn picker_score_alignment() {
        assert_eq!(std::mem::size_of::<Scored>(), 8);
        let b = Board::default();
        let mut l = MoveList::new(&b, false);
        for (i, item) in l.items_mut().iter_mut().enumerate() {
            item.score = i as i32;
            item.exchange = i as i8;
        }
        let v = l.pick(0);
        assert_eq!(v.score, 19);
        assert_eq!(v.exchange, l.items()[0].exchange);
    }

    fn test_worker<'a>(
        model: &'a Model,
        tt: &'a Table,
        history: &'a mut History,
        stop: &'a AtomicBool,
        local_stop: &'a AtomicBool,
        b: &Board,
        selective: bool,
    ) -> Worker<'a> {
        Worker {
            model,
            tt,
            history,
            stop,
            local_stop,
            deadline: None,
            stack: EvalStack::new(model),
            frames: [Node::default(); MAX_PLY],
            killers: [[None; 2]; MAX_PLY],
            reps: vec![repetition_key(b)],
            root_rep: 0,
            nodes: 0,
            max_nodes: None,
            seldepth: 0,
            selective,
            chess960: false,
            report_currmove: false,
            search_start: Instant::now(),
            current_depth: 0,
            tid: 0,
            root_moves: None,
            root_node_counts: [(EMPTY, 0); MAX_MOVES],
            root_node_len: 0,
            reductions: reductions(),
            pv: vec![[EMPTY; MAX_PLY]; MAX_PLY],
            pvlen: [0; MAX_PLY],
        }
    }
    fn test_net() -> Model {
        Model::load(std::path::Path::new("embedded")).unwrap()
    }
    #[test]
    fn search_terminal_and_mate() {
        let model = test_net();
        let stop = AtomicBool::new(false);
        let local_stop = AtomicBool::new(false);
        let mut tt = Table::new(1);
        for selective in [true, false] {
            let stale: Board = "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1".parse().unwrap();
            let mut hist = History::new();
            let mut w = test_worker(
                &model,
                &tt,
                &mut hist,
                &stop,
                &local_stop,
                &stale,
                selective,
            );
            assert_eq!(w.qsearch(&stale, 0, -10000, -9999).unwrap(), 0);
            assert_eq!(w.search(&stale, 4, 0, -INF, INF, true, None).unwrap(), 0);
            let mate: Board = "7k/6Q1/6K1/8/8/8/8/8 b - - 0 1".parse().unwrap();
            w.reps = vec![repetition_key(&mate)];
            assert_eq!(w.search(&mate, 3, 0, -INF, INF, true, None).unwrap(), -MATE);
            let win: Board = "7k/8/5KQ1/8/8/8/8/8 w - - 0 1".parse().unwrap();
            w.reps = vec![repetition_key(&win)];
            assert_eq!(
                w.search(&win, 2, 0, -INF, INF, true, None).unwrap(),
                MATE - 1
            );
            drop(w);
            tt.clear();
        }
    }
    #[test]
    fn root_restriction_and_interrupt() {
        let model = test_net();
        let stop = AtomicBool::new(false);
        let local_stop = AtomicBool::new(false);
        let tt = Table::new(1);
        let mut hist = History::new();
        let b = Board::default();
        let m = cozy_chess::util::parse_uci_move(&b, "e2e4").unwrap();
        let mut w = test_worker(&model, &tt, &mut hist, &stop, &local_stop, &b, true);
        w.root_moves = Some(vec![m]);
        assert!(w.search(&b, 2, 0, -INF, INF, true, None).is_ok());
        assert_eq!(w.pv[0][0], m);
        w.max_nodes = Some(w.nodes);
        assert!(w.search(&b, 3, 0, -INF, INF, true, None).is_err());
        assert_eq!(w.reps.len(), 1);
    }
    #[test]
    fn unused_ep_repetition_key() {
        let b: Board = "k3r3/8/8/3pP3/8/8/8/4K3 w - d6 0 1".parse().unwrap();
        let c: Board = "k3r3/8/8/3pP3/8/8/8/4K3 w - - 0 1".parse().unwrap();
        assert_eq!(repetition_key(&b), repetition_key(&c));
    }
    #[test]
    fn smp_multi_thread_search() {
        let model = test_net();
        let mut tt = Table::new(4);
        let mut state = SearchState::new(2);
        let stop = AtomicBool::new(false);
        let b = Board::default();
        let mut lim = Limits::default();
        lim.depth = Some(4);
        lim.threads = 2;
        lim.silent = true;
        let res = think(&model, &mut tt, &mut state, &b, &[], lim, &stop);
        assert!(res.is_some());
    }
}
