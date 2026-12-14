//! Reusable per-ply feature lists and i16 accumulators with half-size Finny cache.
use crate::features;
use crate::model::Model;
use crate::simd::{add4_i16, add_i16, sub2_add_i16, sub_add_i16, sub_i16};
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

struct FinnyEntry {
    pieces: [[u64; 6]; 2],
    acc: Vec<i16>,
}
impl FinnyEntry {
    fn new(model: &Model) -> Self {
        let mut acc = vec![0i16; model.width()];
        model.initialize(&mut acc);
        Self {
            pieces: [[0u64; 6]; 2],
            acc,
        }
    }
}

#[inline]
fn finny_slot(ctx: (usize, usize)) -> usize {
    (ctx.0 / 768) * 2 + usize::from((ctx.1 & 7) != 0)
}

#[inline]
fn apply_simple_delta(acc: &mut [i16], adds: &[usize], subs: &[usize], model: &Model) {
    if subs.len() == 1 && adds.len() == 1 {
        sub_add_i16(acc, model.row_i16(subs[0]), model.row_i16(adds[0]));
    } else if subs.len() == 2 && adds.len() == 1 {
        sub2_add_i16(
            acc,
            model.row_i16(subs[0]),
            model.row_i16(subs[1]),
            model.row_i16(adds[0]),
        );
    } else {
        let mut idx = 0;
        while idx + 4 <= adds.len() {
            add4_i16(
                acc,
                model.row_i16(adds[idx]),
                model.row_i16(adds[idx + 1]),
                model.row_i16(adds[idx + 2]),
                model.row_i16(adds[idx + 3]),
            );
            idx += 4;
        }
        while idx < adds.len() {
            add_i16(acc, model.row_i16(adds[idx]));
            idx += 1;
        }
        for &s in subs {
            sub_i16(acc, model.row_i16(s));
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
    finny: [Vec<FinnyEntry>; 2],
}
impl EvalStack {
    pub fn new(model: &Model) -> Self {
        let mut frames = Vec::with_capacity(MAX_PLY);
        for _ in 0..MAX_PLY {
            frames.push(Frame::new(model.width()));
        }
        let slots = 32;
        let finny = [
            (0..slots).map(|_| FinnyEntry::new(model)).collect(),
            (0..slots).map(|_| FinnyEntry::new(model)).collect(),
        ];
        Self { frames, finny }
    }
    #[inline]
    pub fn note_move(&mut self, child_ply: usize, parent: &Board, m: Move) {
        if child_ply >= MAX_PLY {
            return;
        }
        let stm_color = parent.side_to_move();
        if parent.color_on(m.to) == Some(stm_color) {
            self.frames[child_ply].hint = None;
            return;
        }
        let moved = parent
            .piece_on(m.from)
            .expect("move must have a source piece");
        if moved == Piece::Pawn && m.from.file() != m.to.file() && parent.piece_on(m.to).is_none() {
            self.frames[child_ply].hint = None;
            return;
        }
        if moved == Piece::King
            && m.from.rank() == m.to.rank()
            && (m.from.file() as i32 - m.to.file() as i32).abs() > 1
        {
            self.frames[child_ply].hint = None;
            return;
        }
        let add_ty = m.promotion.unwrap_or(moved) as usize;
        let cap_ty = parent.piece_on(m.to).map(|p| p as usize);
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
        if self.frames[ply].valid && self.frames[ply].hash == board.hash() {
            self.frames[ply].hint = None;
            return;
        }
        self.sync_simple(board, ply, model);
    }
    fn sync_simple(&mut self, board: &Board, ply: usize, model: &Model) {
        let width = model.width();
        let (previous, rest) = self.frames.split_at_mut(ply);
        let current = &mut rest[0];
        let parent = previous.last().filter(|f| f.valid);
        let hint = current.hint;
        let types = 6;
        for view in 0..2 {
            let context = features::simple_context(board, view);
            current.ctx[view] = context;
            let acc = &mut current.integer[view * width..(view + 1) * width];
            let transition = hint.filter(|tr| {
                let parent_hash = match tr {
                    Transition::Null { parent_hash } | Transition::Move { parent_hash, .. } => {
                        parent_hash
                    }
                };
                parent.is_some_and(|p| p.hash == *parent_hash)
            });

            if let (Some(p), Some(tr)) = (parent.filter(|p| p.ctx[view] == context), transition) {
                acc.copy_from_slice(&p.integer[view * width..(view + 1) * width]);
                if let Transition::Move {
                    stm,
                    moved_ty,
                    add_ty,
                    from,
                    to,
                    cap_ty,
                    ..
                } = tr
                {
                    let mut adds = [0usize; 1];
                    let mut subs = [0usize; 2];
                    let mut n_add = 0usize;
                    let mut n_sub = 0usize;
                    if moved_ty < types {
                        subs[n_sub] = features::simple_index(view, context, stm, moved_ty, from);
                        n_sub += 1;
                    }
                    if add_ty < types {
                        adds[n_add] = features::simple_index(view, context, stm, add_ty, to);
                        n_add += 1;
                    }
                    if let Some(cty) = cap_ty {
                        if cty < types {
                            subs[n_sub] = features::simple_index(view, context, stm ^ 1, cty, to);
                            n_sub += 1;
                        }
                    }
                    apply_simple_delta(acc, &adds[..n_add], &subs[..n_sub], model);
                }
            } else {
                let entry = &mut self.finny[view][finny_slot(context)];
                let mut adds = [0usize; 64];
                let mut subs = [0usize; 64];
                let mut n_add = 0usize;
                let mut n_sub = 0usize;
                for (c, &color) in COLORS.iter().enumerate() {
                    for (ty, &piece) in PIECES.iter().take(types).enumerate() {
                        let new = board.colored_pieces(color, piece).0;
                        let old = entry.pieces[c][ty];
                        entry.pieces[c][ty] = new;
                        let mut rem = old & !new;
                        while rem != 0 {
                            let sq = rem.trailing_zeros() as usize;
                            rem &= rem - 1;
                            subs[n_sub] = features::simple_index(view, context, c, ty, sq);
                            n_sub += 1;
                        }
                        let mut ins = new & !old;
                        while ins != 0 {
                            let sq = ins.trailing_zeros() as usize;
                            ins &= ins - 1;
                            adds[n_add] = features::simple_index(view, context, c, ty, sq);
                            n_add += 1;
                        }
                    }
                }
                apply_simple_delta(&mut entry.acc, &adds[..n_add], &subs[..n_sub], model);
                acc.copy_from_slice(&entry.acc);
            }
        }
        current.hash = board.hash();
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
        crate::features::extract(&b, &mut features);
        let Model::V9 {
            ft,
            ft_bias,
            h1_bias,
            out_bias,
            scale,
            ..
        } = &model;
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
