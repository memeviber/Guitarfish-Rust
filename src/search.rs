//! Legal move generation is supplied by cozy-chess (MIT).
//! GPL-3.0-or-later. Parameters are an untested parity baseline, not Elo-tuned.
use crate::eval_stack::{EvalStack, MAX_PLY};
use crate::model::Model;
use crate::see::{capture, see, tactical, value};
use cozy_chess::util::display_uci_move;
use cozy_chess::{get_pawn_attacks, Board, Color, Move, Piece, Square};
use std::io::{self, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};
const INF: i32 = 32000;
const MATE: i32 = 31000;
const MATE_THRESHOLD: i32 = 30000;
const EXACT: u8 = 1;
const LOWER: u8 = 2;
const UPPER: u8 = 3;
const MAX_MOVES: usize = 256;
const HISTORY_LIMIT: i32 = 16384;
const UNKNOWN_SEE: i32 = i32::MIN;
const EMPTY: Move = Move {
    from: Square::A1,
    to: Square::A1,
    promotion: None,
};
#[derive(Clone, Copy, Default)]
struct Entry {
    key_hi: u32,
    key_mid: u16,
    best: u16,
    score: i16,
    eval: i16,
    depth: u8,
    flag: u8,
    clock: u8,
    age: u8,
}
impl Entry {
    #[inline]
    fn matches(self, key: u64) -> bool {
        self.flag != 0 && self.key_hi == (key >> 32) as u32 && self.key_mid == (key >> 16) as u16
    }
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
        let from = Square::try_index((self.best & 63) as usize)?;
        let to = Square::try_index(((self.best >> 6) & 63) as usize)?;
        let promotion = match (self.best >> 12) & 7 {
            1 => Some(Piece::Knight),
            2 => Some(Piece::Bishop),
            3 => Some(Piece::Rook),
            4 => Some(Piece::Queen),
            _ => None,
        };
        Some(Move {
            from,
            to,
            promotion,
        })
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
    fn clock_ok(self, clock: u8) -> bool {
        self.clock == clock || (self.clock < 80 && clock < 80)
    }
    #[inline]
    fn cuts(self, s: i32, alpha: i32, beta: i32) -> bool {
        self.flag == EXACT || self.flag == LOWER && s >= beta || self.flag == UPPER && s <= alpha
    }
}
struct History {
    quiet: Vec<i16>,
    cont: Vec<i16>,
    cap: Vec<i16>,
    counter: Vec<Option<Move>>,
}
impl History {
    fn new() -> Self {
        Self {
            quiet: vec![0; 2 * 64 * 64],
            cont: vec![0; 768 * 768],
            cap: vec![0; 768 * 6],
            counter: vec![None; 768],
        }
    }
    fn clear(&mut self) {
        self.quiet.fill(0);
        self.cont.fill(0);
        self.cap.fill(0);
        self.counter.fill(None);
    }
}
pub struct Table {
    entries: Vec<Entry>,
    age: u8,
    history: History,
}
impl Table {
    pub fn new(mb: usize) -> Self {
        let wanted = ((mb.max(1) * 1024 * 1024) / std::mem::size_of::<Entry>()).max(4);
        let count = 1usize << (usize::BITS - 1 - wanted.leading_zeros());
        Self {
            entries: vec![Entry::default(); count],
            age: 0,
            history: History::new(),
        }
    }
    pub fn clear(&mut self) {
        self.entries.fill(Entry::default());
        self.age = self.age.wrapping_add(1);
        self.history.clear();
    }
    #[inline]
    fn slot(&self, key: u64) -> usize {
        ((key as usize) & ((self.entries.len() / 4) - 1)) * 4
    }
    #[inline]
    fn probe(&self, key: u64) -> Option<Entry> {
        let base = self.slot(key);
        self.entries[base..base + 4]
            .iter()
            .copied()
            .find(|e| e.matches(key))
    }
    fn store(
        &mut self,
        key: u64,
        mv: Option<Move>,
        score: i32,
        depth: i32,
        flag: u8,
        eval: i32,
        clock: u8,
        ply: usize,
    ) {
        let base = self.slot(key);
        let mut victim = base;
        let mut quality = i32::MAX;
        for i in base..base + 4 {
            let e = self.entries[i];
            if e.flag == 0 {
                victim = i;
                break;
            }
            if e.matches(key) {
                let keep = e.clock_ok(clock)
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
                    if mv.is_some() && e.best == 0 {
                        self.entries[i].best = Entry::encode_move(mv);
                    }
                    return;
                }
                victim = i;
                break;
            }
            let q = e.depth as i32 + (if e.flag == EXACT { 4 } else { 0 })
                - 8 * self.age.wrapping_sub(e.age).min(8) as i32;
            if q < quality {
                quality = q;
                victim = i;
            }
        }
        let old = self.entries[victim];
        if depth == 0 && old.flag != 0 && !old.matches(key) && old.age == self.age && old.depth > 0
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
        } else if old.matches(key) {
            old.best
        } else {
            0
        };
        self.entries[victim] = Entry {
            key_hi: (key >> 32) as u32,
            key_mid: (key >> 16) as u16,
            best,
            score: adjusted.clamp(-INF, INF) as i16,
            eval: eval.clamp(-MATE_THRESHOLD + 1, MATE_THRESHOLD - 1) as i16,
            depth: depth.clamp(0, 255) as u8,
            flag,
            clock,
            age: self.age,
        };
    }
    fn next_search(&mut self) {
        self.age = self.age.wrapping_add(1);
    }
    fn hashfull(&self) -> usize {
        let n = self.entries.len().min(1000);
        self.entries[..n]
            .iter()
            .filter(|e| e.flag != 0 && e.age == self.age)
            .count()
            * 1000
            / n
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
            root_moves: None,
        }
    }
}
pub fn clock_budget(remaining: u64, inc: u64, overhead: u64, moves: u64) -> (u64, u64) {
    let available = remaining.saturating_sub(overhead).max(1);
    let horizon = if moves == 0 { 30 } else { moves };
    let a = available as f64;
    let increment = inc as f64;
    let mut soft = (a / horizon as f64 + 0.75 * increment).clamp(1.0, a);
    let hard;
    if available <= 8000u64.max(inc.saturating_mul(4)) {
        if inc != 0 {
            soft = soft.min((0.45 * increment).max(1.0));
        }
        soft = soft.min((0.22 * a).max(1.0));
        let ceiling = (0.25 * a).max(1.0).min(if inc == 0 {
            a
        } else {
            (0.75 * increment).max(1.0)
        });
        hard = soft.max((1.4 * soft).min(ceiling)).min(a);
    } else {
        hard = soft.max((1.65 * soft).min((0.18 * a).max(soft))).min(a);
    }
    (soft as u64, hard as u64)
}
/// Repetition identity differs from TT identity if FEN has unusable EP rights.
pub fn repetition_key(b: &Board) -> u64 {
    if b.en_passant().is_some() {
        let pawns = b.colored_pieces(b.side_to_move(), Piece::Pawn);
        let has_ep = b.generate_moves_for(pawns, |group| {
            group
                .into_iter()
                .any(|m| m.from.file() != m.to.file() && b.piece_on(m.to).is_none())
        });
        if !has_ep {
            return b.hash_without_ep();
        }
    }
    b.hash()
}
#[inline]
fn has_legal(b: &Board) -> bool {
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
fn nonpawn(b: &Board) -> i32 {
    [Piece::Knight, Piece::Bishop, Piece::Rook, Piece::Queen]
        .iter()
        .map(|&p| b.colored_pieces(b.side_to_move(), p).len() as i32 * value(p))
        .sum()
}
#[inline]
fn piece_to(b: &Board, m: Move) -> usize {
    ((usize::from(b.side_to_move() == Color::Black) * 6
        + b.piece_on(m.from).expect("legal move") as usize)
        * 64)
        + m.to as usize
}
#[inline]
fn quiet_index(b: &Board, m: Move) -> usize {
    usize::from(b.side_to_move() == Color::Black) * 4096 + m.from as usize * 64 + m.to as usize
}
#[inline]
fn gravity(old: i16, bonus: i32) -> i16 {
    let o = old as i32;
    (o + bonus - (o * bonus.abs()).div_euclid(HISTORY_LIMIT)).clamp(-HISTORY_LIMIT, HISTORY_LIMIT)
        as i16
}
#[derive(Clone, Copy)]
struct Scored {
    mv: Move,
    score: i32,
    exchange: i32,
}
const EMPTY_SCORED: Scored = Scored {
    mv: EMPTY,
    score: 0,
    exchange: UNKNOWN_SEE,
};
struct MoveList {
    data: [Scored; MAX_MOVES],
    len: usize,
    any_legal: bool,
}
impl MoveList {
    fn new(b: &Board, noisy: bool) -> Self {
        let mut list = Self {
            data: [EMPTY_SCORED; MAX_MOVES],
            len: 0,
            any_legal: false,
        };
        b.generate_moves(|mut group| {
            list.any_legal = true;
            if noisy {
                if b.piece_on(group.from) == Some(Piece::Pawn) {
                    let rank = group.from as usize / 8;
                    if rank
                        != (if b.side_to_move() == Color::White {
                            6
                        } else {
                            1
                        })
                    {
                        group.to &= get_pawn_attacks(group.from, b.side_to_move());
                        // includes EP
                    }
                } else {
                    group.to &= b.colors(!b.side_to_move());
                }
            }
            for mv in group {
                assert!(list.len < MAX_MOVES, "legal move buffer overflow");
                list.data[list.len].mv = mv;
                list.len += 1;
            }
            false
        });
        list
    }
    fn pick(&mut self, i: usize) -> Scored {
        let mut best = i;
        for j in i + 1..self.len {
            if self.data[j].score > self.data[best].score {
                best = j;
            }
        }
        self.data.swap(best, i);
        self.data[i]
    }
}
#[derive(Clone, Copy, Default)]
struct Node {
    previous: Option<usize>,
    extensions: u8,
    eval: Option<i32>,
    cut_node: bool,
}
struct Worker<'a> {
    model: &'a Model,
    tt: &'a mut Table,
    stop: &'a AtomicBool,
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
    root_moves: Option<Vec<Move>>,
    reductions: &'static [i8],
    pv: Vec<[Move; MAX_PLY]>,
    pvlen: [usize; MAX_PLY],
}
impl<'a> Worker<'a> {
    fn stopped(&self) -> bool {
        self.stop.load(Ordering::Relaxed)
            || self.deadline.is_some_and(|t| Instant::now() >= t)
            || self.max_nodes.is_some_and(|n| self.nodes >= n)
    }
    #[inline]
    fn tick(&mut self, ply: usize) -> Result<(), ()> {
        self.pvlen[ply] = ply;
        if self.stop.load(Ordering::Relaxed)
            || self.max_nodes.is_some_and(|n| self.nodes >= n)
            || ((self.nodes & 127) == 0 && self.deadline.is_some_and(|t| Instant::now() >= t))
        {
            return Err(());
        }
        self.nodes += 1;
        self.seldepth = self.seldepth.max(ply);
        Ok(())
    }
    fn repeated(&self, b: &Board) -> bool {
        // Search-path cycles score as draw; historical repetitions need 3 occurrences.
        let index = self.reps.len() - 1;
        let lower = index.saturating_sub(b.halfmove_clock() as usize);
        let mut count = 0;
        let key = self.reps[index];
        for i in (lower..index).rev() {
            if self.reps[i] == u64::MAX {
                break;
            }
            if (index - i) % 2 == 0 && self.reps[i] == key {
                count += 1;
                if i >= self.root_rep || count >= 2 {
                    return true;
                }
            }
        }
        false
    }
    fn terminal(&self, b: &Board, ply: usize) -> Option<i32> {
        if ply > 0 && (b.halfmove_clock() >= 100 || self.repeated(b) || insufficient(b)) {
            if !b.checkers().is_empty() && !has_legal(b) {
                return Some(-MATE + ply as i32);
            }
            return Some(0);
        }
        None
    }
    fn history_score(&self, b: &Board, m: Move, ply: usize) -> i32 {
        let h = &self.tt.history;
        let key = piece_to(b, m);
        let p2 = if ply >= 2 {
            self.frames[ply - 1].previous
        } else {
            None
        };
        h.quiet[quiet_index(b, m)] as i32
            + self.frames[ply]
                .previous
                .map(|prev| h.cont[prev * 768 + key] as i32)
                .unwrap_or(0)
            + p2.map(|prev2| h.cont[prev2 * 768 + key] as i32)
                .unwrap_or(0)
    }
    fn update_quiet(&mut self, b: &Board, m: Move, ply: usize, bonus: i32) {
        let i = quiet_index(b, m);
        let p = self.frames[ply].previous;
        let p2 = if ply >= 2 {
            self.frames[ply - 1].previous
        } else {
            None
        };
        let key = piece_to(b, m);
        let h = &mut self.tt.history;
        h.quiet[i] = gravity(h.quiet[i], bonus);
        if let Some(prev) = p {
            let i = prev * 768 + key;
            h.cont[i] = gravity(h.cont[i], bonus);
        }
        if let Some(prev2) = p2 {
            let i = prev2 * 768 + key;
            h.cont[i] = gravity(h.cont[i], bonus);
        }
    }
    fn score_moves(
        &self,
        b: &Board,
        list: &mut MoveList,
        ttmove: Option<Move>,
        ply: usize,
    ) -> bool {
        let defer = ttmove.is_some_and(|m| list.data[..list.len].iter().any(|v| v.mv == m));
        let counter = self.frames[ply]
            .previous
            .and_then(|p| self.tt.history.counter[p]);
        for v in &mut list.data[..list.len] {
            let m = v.mv;
            if Some(m) == ttmove {
                v.score = 2_000_000_000;
                continue;
            }
            let cap = capture(b, m);
            if cap.is_some() || m.promotion.is_some() {
                v.score = 16 * cap.map(value).unwrap_or(0) - value(b.piece_on(m.from).unwrap())
                    + m.promotion.map(value).unwrap_or(0);
                if let Some(c) = cap {
                    v.score += self.tt.history.cap[piece_to(b, m) * 6 + c as usize] as i32;
                }
                if !defer {
                    v.exchange = see(b, m);
                    v.score += if v.exchange >= 0 { 1_000_000 } else { -100_000 };
                }
            } else if self.killers[ply][0] == Some(m) {
                v.score = 900_000;
            } else if self.killers[ply][1] == Some(m) {
                v.score = 899_000;
            } else if counter == Some(m) {
                v.score = 850_000;
            } else {
                v.score = self.history_score(b, m, ply);
            }
        }
        defer
    }
    fn finish_see(&self, b: &Board, list: &mut MoveList) {
        for v in &mut list.data[1..list.len] {
            if tactical(b, v.mv) {
                v.exchange = see(b, v.mv);
                v.score += if v.exchange >= 0 { 1_000_000 } else { -100_000 };
            }
        }
    }
    #[inline]
    fn prepare_child(&mut self, b: &Board, m: Move, ply: usize, extensions: u8, cut_node: bool) {
        self.frames[ply + 1] = Node {
            previous: Some(piece_to(b, m)),
            extensions,
            eval: None,
            cut_node,
        };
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
        if let Some(v) = self.terminal(b, ply) {
            return Ok(v);
        }
        let check = !b.checkers().is_empty();
        let key = b.hash();
        let clock = b.halfmove_clock();
        let pv = beta - alpha > 1;
        if ply + 1 >= MAX_PLY {
            if !has_legal(b) {
                return Ok(if check { -MATE + ply as i32 } else { 0 });
            }
            self.stack.sync(b, ply, self.model);
            return Ok(self.stack.eval(b, ply, self.model));
        }
        let probe = self.tt.probe(key);
        let ttmove = probe.and_then(|e| e.best_move());
        if !pv && ply > 0 {
            if let Some(e) = probe {
                let s = e.value(ply);
                if e.clock_ok(clock) && e.cuts(s, alpha, beta) {
                    return Ok(s);
                }
            }
        }
        self.stack.sync(b, ply, self.model);
        let static_eval = probe
            .map(|e| e.eval as i32)
            .unwrap_or_else(|| self.stack.eval(b, ply, self.model));
        let orig = alpha;
        let mut best = if check { -INF } else { static_eval };
        let mut bm = None;
        if !check {
            if best >= beta {
                return Ok(if has_legal(b) { best } else { 0 });
            }
            alpha = alpha.max(best);
        }
        let mut moves = MoveList::new(b, !check);
        if !moves.any_legal {
            return Ok(if check { -MATE + ply as i32 } else { 0 });
        }
        let defer = self.score_moves(b, &mut moves, ttmove, ply);
        let ext = self.frames[ply].extensions;
        let mut searched_any = false;
        for i in 0..moves.len {
            if i == 1 && defer {
                self.finish_see(b, &mut moves);
            }
            let v = moves.pick(i);
            let m = v.mv;
            let mut child = b.clone();
            child.play_unchecked(m);
            if self.selective && !check && child.checkers().is_empty() && m.promotion.is_none() {
                let exchange = if v.exchange == UNKNOWN_SEE {
                    see(b, m)
                } else {
                    v.exchange
                };
                if exchange < 0 || static_eval + capture(b, m).map(value).unwrap_or(0) + 170 < alpha
                {
                    continue;
                }
            }
            searched_any = true;
            self.prepare_child(b, m, ply, ext, false);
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
                self.set_pv(ply, m);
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
                .store(key, bm, best, 0, flag, static_eval, clock, ply);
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
        let ttmove = probe.and_then(|e| e.best_move());
        let tscore = probe.map(|e| e.value(ply)).unwrap_or(0);
        if !root && excluded.is_none() && !pv {
            if let Some(e) = probe {
                if e.clock_ok(clock) && e.depth as i32 >= depth && e.cuts(tscore, alpha, beta) {
                    return Ok(tscore);
                }
            }
        }
        // TT cutoffs need no move generation. A speculative RFP/NMP cutoff
        // must have a legal-move witness; otherwise return stalemate, not eval.
        // For ordinary nodes the legal list below itself supplies that witness.
        self.stack.sync(b, ply, self.model);
        let static_eval = probe
            .map(|e| e.eval as i32)
            .unwrap_or_else(|| self.stack.eval(b, ply, self.model));
        self.frames[ply].eval = if check { None } else { Some(static_eval) };
        let improving =
            ply >= 2 && !check && self.frames[ply - 2].eval.is_some_and(|v| static_eval > v);
        if self.selective
            && !root
            && excluded.is_none()
            && !check
            && !pv
            && beta.abs() < MATE_THRESHOLD
        {
            if depth <= 7 && static_eval - (75 * depth - 25 * (improving as i32)) >= beta {
                return Ok(if has_legal(b) {
                    (static_eval + beta).div_euclid(2)
                } else {
                    0
                });
            }
            if depth <= 3 && static_eval + 180 + 120 * depth < alpha {
                let razor = self.qsearch(b, ply, alpha, beta)?;
                if razor <= alpha {
                    return Ok(razor);
                }
                self.pvlen[ply] = ply;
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
                        return Ok(0);
                    }
                    if let Some(nb) = b.null_move() {
                        self.frames[ply + 1] = Node {
                            previous: None,
                            extensions: ext,
                            eval: None,
                            cut_node: !self.frames[ply].cut_node,
                        };
                        self.reps.push(u64::MAX);
                        self.reps.push(repetition_key(&nb));
                        let result =
                            self.search(&nb, depth - r, ply + 1, -beta, 1 - beta, false, None);
                        self.reps.pop();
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
                            self.pvlen[ply] = ply;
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
                let mut caps = MoveList::new(b, true);
                let defer = self.score_moves(b, &mut caps, ttmove, ply);
                for i in 0..caps.len {
                    if i == 1 && defer {
                        self.finish_see(b, &mut caps);
                    }
                    let v = caps.pick(i);
                    let m = v.mv;
                    let ex = if v.exchange == UNKNOWN_SEE {
                        see(b, m)
                    } else {
                        v.exchange
                    };
                    if ex < (pb - static_eval).max(0) {
                        continue;
                    }
                    let mut child = b.clone();
                    child.play_unchecked(m);
                    self.prepare_child(b, m, ply, ext, true);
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
                        self.tt
                            .store(key, Some(m), s, depth - 3, LOWER, static_eval, clock, ply);
                        return Ok(s);
                    }
                }
            }
        }
        if self.selective && depth >= 4 && ttmove.is_none() && !root && !check && excluded.is_none()
        {
            depth -= 1;
        }
        let mut singular = None;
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
                    self.pvlen[ply] = ply;
                    if v < sb {
                        singular = Some(tm);
                    } else if !pv && sb >= beta {
                        return Ok(sb);
                    }
                }
            }
        }
        let mut moves = MoveList::new(b, false);
        if !moves.any_legal {
            return Ok(if check { -MATE + ply as i32 } else { 0 });
        }
        let defer = self.score_moves(b, &mut moves, ttmove, ply);
        let mut best = -INF;
        let mut bm = None;
        let mut searched = 0usize;
        let mut quiet_count = 0i32;
        let mut tried = [EMPTY; MAX_MOVES];
        let mut tried_len = 0usize;
        for i in 0..moves.len {
            if i == 1 && defer {
                self.finish_see(b, &mut moves);
            }
            let v = moves.pick(i);
            let m = v.mv;
            if Some(m) == excluded
                || root && self.root_moves.as_ref().is_some_and(|r| !r.contains(&m))
            {
                continue;
            }
            let cap = capture(b, m);
            let quiet = cap.is_none() && m.promotion.is_none();
            let hist = if quiet {
                self.history_score(b, m, ply)
            } else {
                0
            };
            let mut child = b.clone();
            child.play_unchecked(m);
            let gives_check = !child.checkers().is_empty();
            if quiet {
                quiet_count += 1;
            }
            if self.selective
                && excluded.is_none()
                && searched > 0
                && !root
                && !check
                && !gives_check
                && m.promotion.is_none()
                && Some(m) != ttmove
                && best > -MATE_THRESHOLD
            {
                if quiet && !pv {
                    if depth <= 5 && quiet_count > (3 + depth * depth) / (2 - (improving as i32)) {
                        continue;
                    }
                    if depth <= 6 && static_eval + 100 * depth + 80 <= alpha {
                        continue;
                    }
                    if depth <= 4 && hist < -2000 * depth {
                        continue;
                    }
                }
                // Reuse exact capture SEE; quiet SEE only after the cheap pruners.
                if depth <= 7 {
                    let ex = if v.exchange == UNKNOWN_SEE {
                        see(b, m)
                    } else {
                        v.exchange
                    };
                    if ex
                        < (if quiet {
                            -20 * depth * depth
                        } else {
                            -90 * depth
                        })
                    {
                        continue;
                    }
                }
            }
            let extension = (singular == Some(m)) as i32;
            let d = depth - 1 + extension;
            let child_cut = if searched == 0 {
                if pv {
                    false
                } else {
                    !self.frames[ply].cut_node
                }
            } else {
                true
            };
            self.prepare_child(b, m, ply, ext + extension as u8, child_cut);
            let mut reduction = 0;
            if self.selective
                && excluded.is_none()
                && depth >= 3
                && searched >= 1 + (pv as usize)
                && (quiet || (!pv && v.exchange != UNKNOWN_SEE && v.exchange < 0))
                && !check
                && !gives_check
                && extension == 0
            {
                reduction = self.reductions[depth.min((MAX_PLY - 1) as i32) as usize * MAX_MOVES
                    + (searched + 1).min(MAX_MOVES - 1)] as i32;
                reduction +=
                    (!pv as i32) + (!improving as i32) + (self.frames[ply].cut_node as i32);
                reduction -= (self.killers[ply].contains(&Some(m)) as i32) + hist.div_euclid(8192);
                reduction = reduction.clamp(0, (d - 1).max(0));
            }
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
            let s = -r?;
            searched += 1;
            if quiet {
                tried[tried_len] = m;
                tried_len += 1;
            }
            if s > best {
                best = s;
                bm = Some(m);
            }
            if s > alpha {
                alpha = s;
                self.set_pv(ply, m);
                if alpha >= beta {
                    if excluded.is_none() {
                        let bonus = (24 * depth * depth + 40 * depth).min(1600);
                        if quiet {
                            if self.killers[ply][0] != Some(m) {
                                self.killers[ply][1] = self.killers[ply][0];
                                self.killers[ply][0] = Some(m);
                            }
                            self.update_quiet(b, m, ply, bonus);
                            if let Some(p) = self.frames[ply].previous {
                                self.tt.history.counter[p] = Some(m);
                            }
                            for &other in &tried[..tried_len - 1] {
                                self.update_quiet(b, other, ply, -bonus);
                            }
                        } else if let Some(c) = cap {
                            let i = piece_to(b, m) * 6 + c as usize;
                            self.tt.history.cap[i] = gravity(self.tt.history.cap[i], bonus);
                        }
                    }
                    break;
                }
            }
        }
        if searched == 0 {
            return Ok(if excluded.is_some() { orig } else { 0 });
        }
        if excluded.is_none() && !(root && self.root_moves.is_some()) {
            let flag = if best >= beta {
                LOWER
            } else if best > orig {
                EXACT
            } else {
                UPPER
            };
            self.tt
                .store(key, bm, best, depth, flag, static_eval, clock, ply);
        }
        Ok(best)
    }
    fn pv_text(&self, b: &Board) -> String {
        let mut board = b.clone();
        let mut moves = Vec::new();
        for &m in &self.pv[0][..self.pvlen[0]] {
            if !board.is_legal(m) {
                break;
            }
            moves.push(format!("{}", display_uci_move(&board, m)));
            board.play_unchecked(m);
        }
        moves.join(" ")
    }
}
fn reductions() -> &'static [i8] {
    static RED: std::sync::OnceLock<Vec<i8>> = std::sync::OnceLock::new();
    RED.get_or_init(|| {
        let mut r = vec![0; MAX_PLY * MAX_MOVES];
        for d in 1..MAX_PLY {
            for m in 1..MAX_MOVES {
                r[d * MAX_MOVES + m] = (0.75 + (d as f64).ln() * (m as f64).ln() / 2.0) as i8;
            }
        }
        r
    })
    .as_slice()
}
pub fn initialize() {
    let _ = reductions();
}
pub fn think(
    model: &Model,
    table: &mut Table,
    b: &Board,
    prior: &[u64],
    limits: Limits,
    stop: &AtomicBool,
) -> Option<Move> {
    table.next_search();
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
    let allowed = legal.data[..legal.len]
        .iter()
        .map(|v| v.mv)
        .find(|m| limits.root_moves.as_ref().map_or(true, |r| r.contains(m)));
    let Some(mut best) = allowed else {
        println!("bestmove 0000");
        let _ = io::stdout().flush();
        return None;
    };
    let mut w = Worker {
        model,
        tt: table,
        stop,
        deadline: hard,
        stack: EvalStack::new(model),
        frames: [Node::default(); MAX_PLY],
        killers: [[None; 2]; MAX_PLY],
        reps,
        root_rep,
        nodes: 0,
        max_nodes: limits.nodes,
        seldepth: 0,
        selective: limits.selective,
        root_moves: limits.root_moves,
        reductions: reductions(),
        pv: vec![[EMPTY; MAX_PLY]; MAX_PLY],
        pvlen: [0; MAX_PLY],
    };
    let mut previous = 0i32;
    let mut iteration_ms = 0u64;
    let max_depth = limits
        .depth
        .unwrap_or(if limits.infinite { 126 } else { 112 })
        .min(126);
    'depths: for d in 1..=max_depth {
        if w.stopped() {
            break;
        }
        let elapsed = now.elapsed().as_millis() as u64;
        if d > 1
            && limits.soft_ms.is_some_and(|s| {
                elapsed.saturating_mul(100) >= s.saturating_mul(65)
                    || elapsed.saturating_add(iteration_ms.saturating_mul(2)) >= s
            })
        {
            break;
        }
        let started = Instant::now();
        let mut delta = if d >= 5 && limits.selective { 22 } else { INF };
        let mut alpha = (previous - delta).max(-INF);
        let mut beta = (previous + delta).min(INF);
        let score = loop {
            let v = match w.search(b, d as i32, 0, alpha, beta, true, None) {
                Ok(v) => v,
                Err(()) => break 'depths,
            };
            if v <= alpha && alpha > -INF {
                beta = (alpha + beta) / 2;
                alpha = (alpha - delta).max(-INF);
            } else if v >= beta && beta < INF {
                beta = (beta + delta).min(INF);
            } else {
                break v;
            }
            delta = (delta * 2).min(INF);
        };
        previous = score;
        if w.pvlen[0] > 0 && b.is_legal(w.pv[0][0]) {
            best = w.pv[0][0];
        }
        let elapsed = now.elapsed().as_millis().max(1) as u64;
        iteration_ms = started.elapsed().as_millis().max(1) as u64;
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
            w.nodes,
            w.nodes.saturating_mul(1000) / elapsed,
            w.tt.hashfull(),
            elapsed,
            w.pv_text(b)
        );
        let _ = io::stdout().flush();
        if score.abs() >= MATE_THRESHOLD && MATE - score.abs() <= d as i32 {
            break;
        }
    }
    if limits.infinite
        && limits.depth.is_none()
        && limits.nodes.is_none()
        && limits.movetime_ms.is_none()
        && limits.hard_ms.is_none()
    {
        while !w.stopped() {
            std::thread::sleep(Duration::from_millis(5));
        }
    }
    println!("bestmove {}", display_uci_move(b, best));
    let _ = io::stdout().flush();
    Some(best)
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
    fn startpos_moves() {
        let l = MoveList::new(&Board::default(), false);
        assert_eq!(l.len, 20);
        let n = MoveList::new(&Board::default(), true);
        assert!(n.any_legal);
        assert_eq!(n.len, 0);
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
        tt.store(123, None, MATE - 7, 6, LOWER, 20, 10, 3);
        let e = tt.probe(123).unwrap();
        assert_eq!(e.value(5), MATE - 9);
        assert!(e.clock_ok(20));
        assert!(!e.clock_ok(90));
        tt.clear();
        assert!(tt.probe(123).is_none());
    }
    #[test]
    fn tt_entry_size_and_protection() {
        assert_eq!(std::mem::size_of::<Entry>(), 16);
        let b: Board = "4k3/P7/8/8/8/8/8/4K3 w - - 0 1".parse().unwrap();
        let promo = cozy_chess::util::parse_uci_move(&b, "a7a8q").unwrap();
        let mut tt = Table::new(1);
        tt.store(999, Some(promo), 120, 8, LOWER, 100, 0, 2);
        tt.store(999, None, 40, 0, EXACT, 100, 0, 2);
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
        assert!(l.data[..l.len].iter().all(|m| tactical(&b, m.mv)));
    }
    #[test]
    fn insufficient_same_color() {
        let b: Board = "7k/8/8/8/8/4B3/8/K1B5 w - - 0 1".parse().unwrap();
        assert!(insufficient(&b));
    }
    #[test]
    fn picker_score_alignment() {
        let b = Board::default();
        let mut l = MoveList::new(&b, false);
        for i in 0..l.len {
            l.data[i].score = i as i32;
            l.data[i].exchange = i as i32;
        }
        let v = l.pick(0);
        assert_eq!(v.score, 19);
        assert_eq!(v.exchange, l.data[0].exchange);
    }

    fn test_worker<'a>(
        model: &'a Model,
        tt: &'a mut Table,
        stop: &'a AtomicBool,
        b: &Board,
        selective: bool,
    ) -> Worker<'a> {
        Worker {
            model,
            tt,
            stop,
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
            root_moves: None,
            reductions: reductions(),
            pv: vec![[EMPTY; MAX_PLY]; MAX_PLY],
            pvlen: [0; MAX_PLY],
        }
    }
    fn test_net() -> Model {
        Model::load(
            &std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("models/stockfish12.gfnet"),
        )
        .unwrap()
    }
    #[test]
    fn search_terminal_and_mate() {
        let model = test_net();
        let stop = AtomicBool::new(false);
        let mut tt = Table::new(1);
        for selective in [true, false] {
            let stale: Board = "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1".parse().unwrap();
            let mut w = test_worker(&model, &mut tt, &stop, &stale, selective);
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
        let mut tt = Table::new(1);
        let b = Board::default();
        let m = cozy_chess::util::parse_uci_move(&b, "e2e4").unwrap();
        let mut w = test_worker(&model, &mut tt, &stop, &b, true);
        w.root_moves = Some(vec![m]);
        assert!(w.search(&b, 2, 0, -INF, INF, true, None).is_ok());
        assert_eq!(w.pv[0][0], m);
        w.max_nodes = Some(w.nodes);
        assert!(w.search(&b, 3, 0, -INF, INF, true, None).is_err());
        assert_eq!(w.reps.len(), 1);
    }
    #[test]
    fn unused_ep_repetition_key() {
        // d6 is a legal EP target but capture is pinned by rook on e8.
        let b: Board = "k3r3/8/8/3pP3/8/8/8/4K3 w - d6 0 1".parse().unwrap();
        let c: Board = "k3r3/8/8/3pP3/8/8/8/4K3 w - - 0 1".parse().unwrap();
        assert_eq!(repetition_key(&b), repetition_key(&c));
    }
}
