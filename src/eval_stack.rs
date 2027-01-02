//! Reusable per-ply feature lists and i16 accumulators with half-size Finny cache.
use crate::model::Model;
use crate::simd::{
    add4_i16, add_i16, sub2_add2_i16, sub2_add_copy_i16, sub2_add_i16, sub4_i16, sub_add_copy_i16,
    sub_add_i16, sub_i16,
};
use cozy_chess::{Board, Color, Move, Piece};

pub const MAX_PLY: usize = 128;

const COLORS: [Color; 2] = [Color::White, Color::Black];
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

#[inline]
fn finny_slot(ctx: (usize, usize)) -> usize {
    (ctx.0 / 768) * 2 + usize::from((ctx.1 & 7) != 0)
}

#[inline]
fn apply_simple_delta(acc: &mut [i16], adds: &[usize], subs: &[usize], model: &Model) {
    let (mut ai, mut si) = (0usize, 0usize);
    while ai + 2 <= adds.len() && si + 2 <= subs.len() {
        sub2_add2_i16(
            acc,
            model.row_i16(subs[si]),
            model.row_i16(subs[si + 1]),
            model.row_i16(adds[ai]),
            model.row_i16(adds[ai + 1]),
        );
        ai += 2;
        si += 2;
    }
    while ai + 4 <= adds.len() {
        add4_i16(
            acc,
            model.row_i16(adds[ai]),
            model.row_i16(adds[ai + 1]),
            model.row_i16(adds[ai + 2]),
            model.row_i16(adds[ai + 3]),
        );
        ai += 4;
    }
    while si + 4 <= subs.len() {
        sub4_i16(
            acc,
            model.row_i16(subs[si]),
            model.row_i16(subs[si + 1]),
            model.row_i16(subs[si + 2]),
            model.row_i16(subs[si + 3]),
        );
        si += 4;
    }
    match (adds.len() - ai, subs.len() - si) {
        (0, 0) => {}
        (1, 1) => sub_add_i16(acc, model.row_i16(subs[si]), model.row_i16(adds[ai])),
        (1, 2) => sub2_add_i16(
            acc,
            model.row_i16(subs[si]),
            model.row_i16(subs[si + 1]),
            model.row_i16(adds[ai]),
        ),
        _ => {
            while ai < adds.len() {
                add_i16(acc, model.row_i16(adds[ai]));
                ai += 1;
            }
            while si < subs.len() {
                sub_i16(acc, model.row_i16(subs[si]));
                si += 1;
            }
        }
    }
}

pub struct Frame {
    hash: u64,
    valid: bool,
    ctx: [(usize, usize); 2],
    hint: Option<Transition>,
    pub integer: Vec<i16>,
}

#[derive(Clone, Copy)]
enum Transition {
    Null {
        parent_hash: u64,
    },
    Move {
        parent_hash: u64,
        stm: usize,
        moved_ty: usize,
        add_ty: usize,
        from: usize,
        to: usize,
        cap_ty: Option<usize>,
    },
}

impl Frame {
    fn new(width: usize) -> Self {
        Self {
            hash: 0,
            valid: false,
            ctx: [(usize::MAX, 0); 2],
            hint: None,
            integer: vec![0; 2 * width],
        }
    }
}

pub struct EvalStack {
    frames: Vec<Frame>,
    finny_pieces: Vec<[[u64; 6]; 2]>,
    finny_accs: Vec<i16>,
}
impl EvalStack {
    pub fn new(model: &Model) -> Self {
        let width = model.width();
        let mut frames = Vec::with_capacity(MAX_PLY);
        for _ in 0..MAX_PLY {
            frames.push(Frame::new(width));
        }
        let finny_pieces = vec![[[0u64; 6]; 2]; 64];
        let mut finny_accs = vec![0i16; 64 * width];
        for slot_acc in finny_accs.chunks_exact_mut(width) {
            model.initialize(slot_acc);
        }
        Self {
            frames,
            finny_pieces,
            finny_accs,
        }
    }
    #[inline]
    pub fn note_move(&mut self, child_ply: usize, parent: &Board, m: Move) {
        if child_ply >= MAX_PLY {
            return;
        }
        let stm_color = parent.side_to_move();
        let moved = parent
            .piece_on(m.from)
            .expect("move must have a source piece");
        if moved == Piece::King
            && (parent.color_on(m.to) == Some(stm_color)
                || (m.from.rank() == m.to.rank()
                    && (m.from.file() as i32 - m.to.file() as i32).abs() > 1))
        {
            self.frames[child_ply].hint = None;
            return;
        }
        let cap = parent.piece_on(m.to);
        if moved == Piece::Pawn && m.from.file() != m.to.file() && cap.is_none() {
            self.frames[child_ply].hint = None;
            return;
        }
        let add_ty = m.promotion.unwrap_or(moved) as usize;
        let cap_ty = cap.map(|p| p as usize);
        self.frames[child_ply].hint = Some(Transition::Move {
            parent_hash: parent.hash(),
            stm: usize::from(stm_color == Color::Black),
            moved_ty: moved as usize,
            add_ty,
            from: m.from as usize,
            to: m.to as usize,
            cap_ty,
        });
    }
    #[inline]
    pub fn note_null(&mut self, child_ply: usize, parent_hash: u64) {
        if child_ply < MAX_PLY {
            self.frames[child_ply].hint = Some(Transition::Null { parent_hash });
        }
    }
    pub fn sync(&mut self, board: &Board, ply: usize, model: &Model) {
        assert!(ply < MAX_PLY);
        let hash = board.hash();
        if self.frames[ply].valid && self.frames[ply].hash == hash {
            self.frames[ply].hint = None;
            return;
        }
        self.sync_simple(board, ply, model, hash);
    }
    fn sync_simple(&mut self, board: &Board, ply: usize, model: &Model, hash: u64) {
        let width = model.width();
        let (previous, rest) = self.frames.split_at_mut(ply);
        let current = &mut rest[0];
        let parent = previous.last().filter(|f| f.valid);
        let hint = current.hint;
        if let Some(Transition::Null { parent_hash }) = hint {
            if let Some(p) = parent.filter(|p| p.hash == parent_hash) {
                current.ctx = p.ctx;
                current.integer.copy_from_slice(&p.integer);
                current.hash = hash;
                current.valid = true;
                current.hint = None;
                return;
            }
        }
        let transition = hint.filter(|tr| {
            let parent_hash = match tr {
                Transition::Null { parent_hash } | Transition::Move { parent_hash, .. } => {
                    parent_hash
                }
            };
            parent.is_some_and(|p| p.hash == *parent_hash)
        });
        for view in 0..2 {
            let context = simple_context(board, view);
            current.ctx[view] = context;
            let acc = &mut current.integer[view * width..(view + 1) * width];

            if let (Some(p), Some(tr)) = (parent.filter(|p| p.ctx[view] == context), transition) {
                let p_acc = &p.integer[view * width..(view + 1) * width];
                match tr {
                    Transition::Null { .. } => acc.copy_from_slice(p_acc),
                    Transition::Move {
                        stm,
                        moved_ty,
                        add_ty,
                        from,
                        to,
                        cap_ty,
                        ..
                    } => {
                        let sub_from = simple_index(view, context, stm, moved_ty, from);
                        let add_to = simple_index(view, context, stm, add_ty, to);
                        if let Some(cty) = cap_ty {
                            let sub_cap = simple_index(view, context, stm ^ 1, cty, to);
                            sub2_add_copy_i16(
                                acc,
                                p_acc,
                                model.row_i16(sub_from),
                                model.row_i16(sub_cap),
                                model.row_i16(add_to),
                            );
                        } else {
                            sub_add_copy_i16(
                                acc,
                                p_acc,
                                model.row_i16(sub_from),
                                model.row_i16(add_to),
                            );
                        }
                    }
                }
            } else {
                let slot = view * 32 + finny_slot(context);
                let entry_pieces = &mut self.finny_pieces[slot];
                let entry_acc = &mut self.finny_accs[slot * width..(slot + 1) * width];
                let mut adds = [0usize; 64];
                let mut subs = [0usize; 64];
                let mut n_add = 0usize;
                let mut n_sub = 0usize;
                for (c, &color) in COLORS.iter().enumerate() {
                    for (ty, &piece) in PIECES.iter().enumerate() {
                        let new = board.colored_pieces(color, piece).0;
                        let old = entry_pieces[c][ty];
                        let diff = old ^ new;
                        if diff == 0 {
                            continue;
                        }
                        entry_pieces[c][ty] = new;
                        let mut rem = old & diff;
                        while rem != 0 {
                            let sq = rem.trailing_zeros() as usize;
                            rem &= rem - 1;
                            subs[n_sub] = simple_index(view, context, c, ty, sq);
                            n_sub += 1;
                        }
                        let mut ins = new & diff;
                        while ins != 0 {
                            let sq = ins.trailing_zeros() as usize;
                            ins &= ins - 1;
                            adds[n_add] = simple_index(view, context, c, ty, sq);
                            n_add += 1;
                        }
                    }
                }
                apply_simple_delta(entry_acc, &adds[..n_add], &subs[..n_sub], model);
                acc.copy_from_slice(entry_acc);
            }
        }
        current.hash = hash;
        current.valid = true;
        current.hint = None;
    }
    #[inline]
    pub fn eval(&self, board: &Board, ply: usize, model: &Model) -> i32 {
        let frame = &self.frames[ply];
        let stm = usize::from(board.side_to_move() == cozy_chess::Color::Black);
        model.eval(&frame.integer, stm, board.occupied().len() as usize)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn embedded_v9() -> Model {
        Model::load(std::path::Path::new("embedded")).expect("Embedded V9 model must load")
    }
    fn synthetic_v9() -> Model {
        let mut ft = vec![0i16; 12288 * 512];
        for i in 0..12288 {
            ft[i * 512] = (i % 31) as i16 - 15;
            ft[i * 512 + 1] = (i % 13) as i16 - 6;
        }
        let mut h1 = vec![0i8; 32 * 1024];
        h1[0] = 64;
        h1[512] = 32;
        let mut out = vec![0i8; 8 * 48];
        for h in 0..8 {
            out[h * 48] = 64;
        }
        Model::V9 {
            ft_bias: vec![77; 512],
            ft,
            h1_bias: vec![813; 32],
            h1: Model::pack_v9_h1(&h1, 512),
            h2_bias: vec![0; 16],
            h2: vec![0; 16 * 32],
            out_bias: (0..8)
                .map(|h| (h as f32 * 0.01 * 127.0 * 64.0).round() as i32)
                .collect(),
            out,
            scale: 400.0 / 64.0,
        }
    }
    fn check_line(model: &Model, fen: &str, moves: &[&str]) {
        let mut stack = EvalStack::new(model);
        let mut b: Board = fen.parse().unwrap();
        stack.sync(&b, 0, model);
        for (i, text) in moves.iter().enumerate() {
            let m = cozy_chess::util::parse_uci_move(&b, text).unwrap();
            assert!(b.is_legal(m));
            stack.note_move(i + 1, &b, m);
            b.play_unchecked(m);
            stack.sync(&b, i + 1, model);
            let mut fresh = EvalStack::new(model);
            fresh.sync(&b, 0, model);
            let a = &stack.frames[i + 1];
            let r = &fresh.frames[0];
            assert_eq!(a.integer, r.integer, "{text}");
            assert!(
                (stack.eval(&b, i + 1, model) - fresh.eval(&b, 0, model)).abs() <= 3,
                "{text}"
            );
        }
        if let Some(nb) = b.null_move() {
            let ply = moves.len() + 1;
            stack.note_null(ply, b.hash());
            stack.sync(&nb, ply, model);
            let mut fresh = EvalStack::new(model);
            fresh.sync(&nb, 0, model);
            assert!((stack.eval(&nb, ply, model) - fresh.eval(&nb, 0, model)).abs() <= 3);
        }
    }
    #[test]
    fn v9_special_moves() {
        for model in [embedded_v9(), synthetic_v9()] {
            check_line(
                &model,
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                &["e2e4", "e7e5", "g1f3", "b8c6", "f1c4", "g8f6", "e1g1"],
            );
            check_line(
                &model,
                "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",
                &["e5d6", "e8d7"],
            );
            check_line(&model, "7k/P7/8/8/8/8/8/4K3 w - - 0 1", &["a7a8n", "h8g7"]);
            check_line(
                &model,
                "7k/8/8/8/8/8/3K4/8 w - - 0 1",
                &["d2e2", "h8g8", "e2e3"],
            );
        }
    }
    #[test]
    fn finny_cache_cross_bucket_matches_fresh() {
        for model in [embedded_v9(), synthetic_v9()] {
            check_line(
                &model,
                "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1",
                &[
                    "e1d1", "e8f8", "d1c1", "f8g8", "c1d1", "g8f8", "d1e1", "f8e8",
                ],
            );
        }
    }
    #[test]
    fn v9_reference_formula() {
        let model = synthetic_v9();
        let b = Board::default();
        let mut st = EvalStack::new(&model);
        st.sync(&b, 0, &model);
        let mut features = [Vec::new(), Vec::new()];
        for view in 0..2 {
            let ctx = simple_context(&b, view);
            for (c, &color) in COLORS.iter().enumerate() {
                for (ty, &piece) in PIECES.iter().enumerate() {
                    let mut bb = b.colored_pieces(color, piece).0;
                    while bb != 0 {
                        let sq = bb.trailing_zeros() as usize;
                        bb &= bb - 1;
                        features[view].push(simple_index(view, ctx, c, ty, sq) as u16);
                    }
                }
            }
        }
        let Model::V9 {
            ft,
            ft_bias,
            h1_bias,
            out_bias,
            scale,
            ..
        } = &model
        else {
            panic!("expected V9 model");
        };
        let act: Vec<i32> = features
            .iter()
            .map(|f| {
                let acc = f
                    .iter()
                    .fold(ft_bias[0] as i32, |v, &id| v + ft[id as usize * 512] as i32);
                let x = acc.clamp(0, 255) as u32;
                ((x * x) >> 9) as i32
            })
            .collect();
        let sum_h1 = h1_bias[0] + 64 * act[0] + 32 * act[1];
        let c = (sum_h1 >> 6).clamp(0, 127) as u32;
        let hid0 = ((c * c) / 127) as i32;
        let val = out_bias[7] + 64 * hid0;
        let s_fixed = (scale * 1024.0).round() as i64;
        let expected = ((val as i64 * s_fixed) / (127 * 1024)) as i32;
        assert_eq!(st.eval(&b, 0, &model), expected);
    }
}
