//! Custom bitboard representation with Make/Undo, incremental Zobrist hashing,
//! Chess960 castling, and Magic/PEXT move generation.

use crate::magics;
use std::fmt;
use std::sync::OnceLock;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum Color {
    White = 0,
    Black = 1,
}

impl Color {
    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }
    #[inline]
    pub const fn flip(self) -> Color {
        match self {
            Color::White => Color::Black,
            Color::Black => Color::White,
        }
    }
}

impl std::ops::Not for Color {
    type Output = Color;
    #[inline]
    fn not(self) -> Self::Output {
        self.flip()
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum Piece {
    Pawn = 0,
    Knight = 1,
    Bishop = 2,
    Rook = 3,
    Queen = 4,
    King = 5,
}

impl Piece {
    pub const ALL: [Piece; 6] = [
        Piece::Pawn,
        Piece::Knight,
        Piece::Bishop,
        Piece::Rook,
        Piece::Queen,
        Piece::King,
    ];
    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }
    #[inline]
    pub const fn from_index(i: usize) -> Option<Piece> {
        match i {
            0 => Some(Piece::Pawn),
            1 => Some(Piece::Knight),
            2 => Some(Piece::Bishop),
            3 => Some(Piece::Rook),
            4 => Some(Piece::Queen),
            5 => Some(Piece::King),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Default, Debug)]
pub struct Square(pub u8);

impl Square {
    #[inline]
    pub const fn new(idx: u8) -> Self {
        Self(idx & 63)
    }
    #[inline]
    pub const fn try_index(idx: usize) -> Option<Self> {
        if idx < 64 {
            Some(Self(idx as u8))
        } else {
            None
        }
    }
    #[inline]
    pub const fn from_fr(file: usize, rank: usize) -> Self {
        Self(((rank << 3) | file) as u8)
    }
    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
    #[inline]
    pub const fn file(self) -> usize {
        (self.0 & 7) as usize
    }
    #[inline]
    pub const fn rank(self) -> usize {
        (self.0 >> 3) as usize
    }
    #[inline]
    pub const fn bit(self) -> u64 {
        1u64 << self.0
    }
    #[inline]
    pub const fn flip_rank(self) -> Self {
        Self(self.0 ^ 56)
    }
    #[inline]
    pub const fn flip_file(self) -> Self {
        Self(self.0 ^ 7)
    }
    pub fn from_algebraic(s: &str) -> Option<Self> {
        let b = s.as_bytes();
        if b.len() != 2 {
            return None;
        }
        let f = b[0].wrapping_sub(b'a');
        let r = b[1].wrapping_sub(b'1');
        if f < 8 && r < 8 {
            Some(Self::from_fr(f as usize, r as usize))
        } else {
            None
        }
    }
}

impl fmt::Display for Square {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let fc = (b'a' + self.file() as u8) as char;
        let rc = (b'1' + self.rank() as u8) as char;
        write!(f, "{fc}{rc}")
    }
}

const FLAG_NORMAL: u16 = 0;
const FLAG_PROMO: u16 = 1 << 14;
const FLAG_EP: u16 = 2 << 14;
const FLAG_CASTLE: u16 = 3 << 14;
const FLAG_MASK: u16 = 3 << 14;

/// 16-bit packed move:
/// - bits 0..6: from square
/// - bits 6..12: to square (rook square for castling)
/// - bits 12..14: promo piece (0=N, 1=B, 2=R, 3=Q)
/// - bits 14..16: flag (0=Normal, 1=Promo, 2=EP, 3=Castle)
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct Move(pub u16);

impl Move {
    pub const NULL: Move = Move(0);

    #[inline]
    pub const fn new_normal(from: Square, to: Square) -> Self {
        Self((from.0 as u16) | ((to.0 as u16) << 6))
    }
    #[inline]
    pub const fn new_promo(from: Square, to: Square, promo: Piece) -> Self {
        let p = (promo as u16).saturating_sub(1) & 3;
        Self((from.0 as u16) | ((to.0 as u16) << 6) | (p << 12) | FLAG_PROMO)
    }
    #[inline]
    pub const fn new_ep(from: Square, to: Square) -> Self {
        Self((from.0 as u16) | ((to.0 as u16) << 6) | FLAG_EP)
    }
    #[inline]
    pub const fn new_castle(king_sq: Square, rook_sq: Square) -> Self {
        Self((king_sq.0 as u16) | ((rook_sq.0 as u16) << 6) | FLAG_CASTLE)
    }
    #[inline]
    pub const fn is_null(self) -> bool {
        self.0 == 0
    }
    #[inline]
    pub const fn from(self) -> Square {
        Square((self.0 & 63) as u8)
    }
    #[inline]
    pub const fn to(self) -> Square {
        Square(((self.0 >> 6) & 63) as u8)
    }
    #[inline]
    pub const fn is_promo(self) -> bool {
        (self.0 & FLAG_MASK) == FLAG_PROMO
    }
    #[inline]
    pub const fn is_ep(self) -> bool {
        (self.0 & FLAG_MASK) == FLAG_EP
    }
    #[inline]
    pub const fn is_castle(self) -> bool {
        (self.0 & FLAG_MASK) == FLAG_CASTLE
    }
    #[inline]
    pub const fn promotion(self) -> Option<Piece> {
        if self.is_promo() {
            Some(match (self.0 >> 12) & 3 {
                0 => Piece::Knight,
                1 => Piece::Bishop,
                2 => Piece::Rook,
                _ => Piece::Queen,
            })
        } else {
            None
        }
    }
    pub fn format_uci(self, chess960: bool) -> String {
        if self.is_null() {
            return "0000".to_string();
        }
        let from = self.from();
        let to = if self.is_castle() && !chess960 {
            let dst_file = if self.to().file() > from.file() { 6 } else { 2 };
            Square::from_fr(dst_file, from.rank())
        } else {
            self.to()
        };
        match self.promotion() {
            Some(Piece::Knight) => format!("{from}{to}n"),
            Some(Piece::Bishop) => format!("{from}{to}b"),
            Some(Piece::Rook) => format!("{from}{to}r"),
            Some(Piece::Queen) => format!("{from}{to}q"),
            _ => format!("{from}{to}"),
        }
    }
}

struct Zobrist {
    psq: [[u64; 64]; 12],
    stm: u64,
    castle: [u64; 16],
    ep_file: [u64; 8],
}

fn zobrist() -> &'static Zobrist {
    static ZOB: OnceLock<Zobrist> = OnceLock::new();
    ZOB.get_or_init(|| {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            state = state.wrapping_add(0xD6E8_FEB8_6659_FD93);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        let mut psq = [[0u64; 64]; 12];
        for row in &mut psq {
            for cell in row {
                *cell = next();
            }
        }
        let stm = next();
        let mut castle = [0u64; 16];
        for c in &mut castle {
            *c = next();
        }
        let mut ep_file = [0u64; 8];
        for e in &mut ep_file {
            *e = next();
        }
        Zobrist {
            psq,
            stm,
            castle,
            ep_file,
        }
    })
}

#[derive(Clone, Copy)]
pub struct UndoInfo {
    captured: Option<Piece>,
    castle_rooks: [[Option<Square>; 2]; 2],
    castle_mask: u8,
    ep: Option<Square>,
    halfmove: u8,
    hash: u64,
    pawn_key: u64,
    non_pawn_key: [u64; 2],
    checkers: u64,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Board {
    pieces: [u64; 6],
    colors: [u64; 2],
    mailbox: [Option<Piece>; 64],
    stm: Color,
    castle_rooks: [[Option<Square>; 2]; 2], // [color][0=short, 1=long]
    castle_mask: u8,
    ep: Option<Square>,
    halfmove: u8,
    fullmove: u16,
    hash: u64,
    pawn_key: u64,
    non_pawn_key: [u64; 2],
    checkers: u64,
}

impl Default for Board {
    fn default() -> Self {
        Self::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")
            .expect("valid startpos")
    }
}

impl Board {
    #[inline]
    pub fn side_to_move(&self) -> Color {
        self.stm
    }
    #[inline]
    pub fn occupied(&self) -> u64 {
        self.colors[0] | self.colors[1]
    }
    #[inline]
    pub fn colors(&self, c: Color) -> u64 {
        self.colors[c.index()]
    }
    #[inline]
    pub fn pieces(&self, p: Piece) -> u64 {
        self.pieces[p.index()]
    }
    #[inline]
    pub fn colored_pieces(&self, c: Color, p: Piece) -> u64 {
        self.colors[c.index()] & self.pieces[p.index()]
    }
    #[inline]
    pub fn king(&self, c: Color) -> Square {
        let bb = self.colored_pieces(c, Piece::King);
        debug_assert!(bb != 0);
        Square(bb.trailing_zeros() as u8)
    }
    #[inline]
    pub fn piece_on(&self, sq: Square) -> Option<Piece> {
        self.mailbox[sq.index()]
    }
    #[inline]
    pub fn color_on(&self, sq: Square) -> Option<Color> {
        let b = sq.bit();
        if (self.colors[0] & b) != 0 {
            Some(Color::White)
        } else if (self.colors[1] & b) != 0 {
            Some(Color::Black)
        } else {
            None
        }
    }
    #[inline]
    pub fn checkers(&self) -> u64 {
        self.checkers
    }
    #[inline]
    pub fn halfmove_clock(&self) -> u8 {
        self.halfmove
    }
    #[inline]
    pub fn en_passant(&self) -> Option<Square> {
        self.ep
    }
    #[inline]
    pub fn hash(&self) -> u64 {
        self.hash
    }
    #[inline]
    pub fn hash_without_ep(&self) -> u64 {
        match self.ep {
            Some(sq) => self.hash ^ zobrist().ep_file[sq.file()],
            None => self.hash,
        }
    }
    #[inline]
    pub fn pawn_key(&self) -> u64 {
        self.pawn_key
    }
    #[inline]
    pub fn non_pawn_key(&self, c: Color) -> u64 {
        self.non_pawn_key[c.index()]
    }

    pub fn from_fen(fen: &str) -> Result<Self, String> {
        magics::init();
        let parts: Vec<&str> = fen.split_whitespace().collect();
        if parts.len() < 4 {
            return Err("FEN has fewer than 4 fields".into());
        }

        let mut b = Self {
            pieces: [0; 6],
            colors: [0; 2],
            mailbox: [None; 64],
            stm: Color::White,
            castle_rooks: [[None; 2]; 2],
            castle_mask: 0,
            ep: None,
            halfmove: 0,
            fullmove: 1,
            hash: 0,
            pawn_key: 0,
            non_pawn_key: [0; 2],
            checkers: 0,
        };

        let ranks: Vec<&str> = parts[0].split('/').collect();
        if ranks.len() != 8 {
            return Err("FEN must have 8 ranks".into());
        }
        for (ri, r_str) in ranks.iter().enumerate() {
            let rank = 7 - ri;
            let mut file = 0usize;
            for ch in r_str.chars() {
                if let Some(skip) = ch.to_digit(10) {
                    file += skip as usize;
                } else {
                    if file >= 8 {
                        return Err("FEN rank overflow".into());
                    }
                    let color = if ch.is_uppercase() {
                        Color::White
                    } else {
                        Color::Black
                    };
                    let piece = match ch.to_ascii_lowercase() {
                        'p' => Piece::Pawn,
                        'n' => Piece::Knight,
                        'b' => Piece::Bishop,
                        'r' => Piece::Rook,
                        'q' => Piece::Queen,
                        'k' => Piece::King,
                        _ => return Err(format!("Bad FEN piece '{ch}'")),
                    };
                    let sq = Square::from_fr(file, rank);
                    b.put_piece(color, piece, sq);
                    file += 1;
                }
            }
            if file != 8 {
                return Err("FEN rank does not span 8 files".into());
            }
        }

        if b.colored_pieces(Color::White, Piece::King).count_ones() != 1
            || b.colored_pieces(Color::Black, Piece::King).count_ones() != 1
        {
            return Err("FEN must have exactly one king per side".into());
        }

        b.stm = match parts[1] {
            "w" => Color::White,
            "b" => Color::Black,
            _ => return Err("Bad FEN side to move".into()),
        };

        if parts[2] != "-" {
            let wk = b.king(Color::White);
            let bk = b.king(Color::Black);
            for ch in parts[2].chars() {
                match ch {
                    'K' => {
                        let rooks =
                            b.colored_pieces(Color::White, Piece::Rook) & 0x0000_0000_0000_00FF;
                        let mut f = None;
                        let mut bb = rooks;
                        while bb != 0 {
                            let sq = Square(bb.trailing_zeros() as u8);
                            if sq.file() > wk.file() {
                                f = Some(sq);
                            }
                            bb &= bb - 1;
                        }
                        b.castle_rooks[0][0] = f;
                    }
                    'Q' => {
                        let rooks =
                            b.colored_pieces(Color::White, Piece::Rook) & 0x0000_0000_0000_00FF;
                        let mut bb = rooks;
                        while bb != 0 {
                            let sq = Square(bb.trailing_zeros() as u8);
                            if sq.file() < wk.file() {
                                b.castle_rooks[0][1] = Some(sq);
                                break;
                            }
                            bb &= bb - 1;
                        }
                    }
                    'k' => {
                        let rooks =
                            b.colored_pieces(Color::Black, Piece::Rook) & 0xFF00_0000_0000_0000;
                        let mut f = None;
                        let mut bb = rooks;
                        while bb != 0 {
                            let sq = Square(bb.trailing_zeros() as u8);
                            if sq.file() > bk.file() {
                                f = Some(sq);
                            }
                            bb &= bb - 1;
                        }
                        b.castle_rooks[1][0] = f;
                    }
                    'q' => {
                        let rooks =
                            b.colored_pieces(Color::Black, Piece::Rook) & 0xFF00_0000_0000_0000;
                        let mut bb = rooks;
                        while bb != 0 {
                            let sq = Square(bb.trailing_zeros() as u8);
                            if sq.file() < bk.file() {
                                b.castle_rooks[1][1] = Some(sq);
                                break;
                            }
                            bb &= bb - 1;
                        }
                    }
                    'A'..='H' => {
                        let sq = Square::from_fr((ch as u8 - b'A') as usize, 0);
                        if (b.colored_pieces(Color::White, Piece::Rook) & sq.bit()) != 0 {
                            if sq.file() > wk.file() {
                                b.castle_rooks[0][0] = Some(sq);
                            } else if sq.file() < wk.file() {
                                b.castle_rooks[0][1] = Some(sq);
                            }
                        }
                    }
                    'a'..='h' => {
                        let sq = Square::from_fr((ch as u8 - b'a') as usize, 7);
                        if (b.colored_pieces(Color::Black, Piece::Rook) & sq.bit()) != 0 {
                            if sq.file() > bk.file() {
                                b.castle_rooks[1][0] = Some(sq);
                            } else if sq.file() < bk.file() {
                                b.castle_rooks[1][1] = Some(sq);
                            }
                        }
                    }
                    _ => return Err(format!("Bad FEN castling char '{ch}'")),
                }
            }
        }
        b.castle_mask = b.compute_castle_mask();

        if parts[3] != "-" {
            b.ep = Some(Square::from_algebraic(parts[3]).ok_or("Bad FEN ep square")?);
        }
        if parts.len() >= 5 {
            b.halfmove = parts[4].parse().unwrap_or(0);
        }
        if parts.len() >= 6 {
            b.fullmove = parts[5].parse().unwrap_or(1);
        }

        b.recompute_hashes();
        b.checkers = b.attackers_to(b.king(b.stm).index(), !b.stm, b.occupied());
        Ok(b)
    }

    #[inline]
    fn compute_castle_mask(&self) -> u8 {
        u8::from(self.castle_rooks[0][0].is_some())
            | (u8::from(self.castle_rooks[0][1].is_some()) << 1)
            | (u8::from(self.castle_rooks[1][0].is_some()) << 2)
            | (u8::from(self.castle_rooks[1][1].is_some()) << 3)
    }

    #[inline]
    fn put_piece(&mut self, c: Color, p: Piece, sq: Square) {
        let bit = sq.bit();
        self.pieces[p.index()] |= bit;
        self.colors[c.index()] |= bit;
        self.mailbox[sq.index()] = Some(p);
    }

    #[inline]
    fn remove_piece(&mut self, c: Color, p: Piece, sq: Square) {
        let bit = sq.bit();
        self.pieces[p.index()] &= !bit;
        self.colors[c.index()] &= !bit;
        self.mailbox[sq.index()] = None;
    }

    fn recompute_hashes(&mut self) {
        let z = zobrist();
        let mut h = 0u64;
        let mut pk = 0u64;
        let mut npk = [0u64; 2];

        for c in [Color::White, Color::Black] {
            for p in Piece::ALL {
                let mut bb = self.colored_pieces(c, p);
                while bb != 0 {
                    let sq = bb.trailing_zeros() as usize;
                    let key = z.psq[c.index() * 6 + p.index()][sq];
                    h ^= key;
                    if p == Piece::Pawn {
                        pk ^= key;
                    } else if p != Piece::King {
                        npk[c.index()] ^= key;
                    }
                    bb &= bb - 1;
                }
            }
        }
        if self.stm == Color::Black {
            h ^= z.stm;
        }
        h ^= z.castle[self.castle_mask as usize];
        if let Some(ep) = self.ep {
            h ^= z.ep_file[ep.file()];
        }
        self.hash = h;
        self.pawn_key = pk;
        self.non_pawn_key = npk;
    }

    #[inline]
    pub fn attackers_to(&self, sq: usize, by: Color, occ: u64) -> u64 {
        let c_bb = self.colors[by.index()];
        let pawns = self.pieces[Piece::Pawn.index()] & c_bb;
        let knights = self.pieces[Piece::Knight.index()] & c_bb;
        let kings = self.pieces[Piece::King.index()] & c_bb;
        let bq = (self.pieces[Piece::Bishop.index()] | self.pieces[Piece::Queen.index()]) & c_bb;
        let rq = (self.pieces[Piece::Rook.index()] | self.pieces[Piece::Queen.index()]) & c_bb;

        (magics::pawn_attacks(by.flip().index(), sq) & pawns)
            | (magics::knight_attacks(sq) & knights)
            | (magics::king_attacks(sq) & kings)
            | (magics::bishop_attacks(sq, occ) & bq)
            | (magics::rook_attacks(sq, occ) & rq)
    }

    #[inline]
    pub fn is_attacked(&self, sq: usize, by: Color, occ: u64) -> bool {
        let c_bb = self.colors[by.index()];
        let pawns = self.pieces[Piece::Pawn.index()] & c_bb;
        if (magics::pawn_attacks(by.flip().index(), sq) & pawns) != 0 {
            return true;
        }
        let knights = self.pieces[Piece::Knight.index()] & c_bb;
        if (magics::knight_attacks(sq) & knights) != 0 {
            return true;
        }
        let kings = self.pieces[Piece::King.index()] & c_bb;
        if (magics::king_attacks(sq) & kings) != 0 {
            return true;
        }
        let bq = (self.pieces[Piece::Bishop.index()] | self.pieces[Piece::Queen.index()]) & c_bb;
        if (magics::bishop_attacks(sq, occ) & bq) != 0 {
            return true;
        }
        let rq = (self.pieces[Piece::Rook.index()] | self.pieces[Piece::Queen.index()]) & c_bb;
        (magics::rook_attacks(sq, occ) & rq) != 0
    }

    pub fn enemy_attacks(&self) -> u64 {
        let opp = !self.stm;
        let c_bb = self.colors[opp.index()];
        let occ = self.occupied();
        let pawns = self.pieces[Piece::Pawn.index()] & c_bb;
        let mut atk = if opp == Color::White {
            ((pawns & !0x0101_0101_0101_0101) << 7) | ((pawns & !0x8080_8080_8080_8080) << 9)
        } else {
            ((pawns & !0x8080_8080_8080_8080) >> 7) | ((pawns & !0x0101_0101_0101_0101) >> 9)
        };
        let mut bb = self.pieces[Piece::Knight.index()] & c_bb;
        while bb != 0 {
            atk |= magics::knight_attacks(bb.trailing_zeros() as usize);
            bb &= bb - 1;
        }
        let mut bq =
            (self.pieces[Piece::Bishop.index()] | self.pieces[Piece::Queen.index()]) & c_bb;
        while bq != 0 {
            atk |= magics::bishop_attacks(bq.trailing_zeros() as usize, occ);
            bq &= bq - 1;
        }
        let mut rq = (self.pieces[Piece::Rook.index()] | self.pieces[Piece::Queen.index()]) & c_bb;
        while rq != 0 {
            atk |= magics::rook_attacks(rq.trailing_zeros() as usize, occ);
            rq &= rq - 1;
        }
        atk | magics::king_attacks(self.king(opp).index())
    }

    #[inline]
    pub fn pinned(&self, c: Color) -> u64 {
        let ksq = self.king(c).index();
        let opp = !c;
        let opp_bb = self.colors[opp.index()];
        let us_bb = self.colors[c.index()];
        let occ = self.occupied();
        let bq = (self.pieces[Piece::Bishop.index()] | self.pieces[Piece::Queen.index()]) & opp_bb;
        let rq = (self.pieces[Piece::Rook.index()] | self.pieces[Piece::Queen.index()]) & opp_bb;

        let mut pinners =
            (magics::bishop_attacks(ksq, 0) & bq) | (magics::rook_attacks(ksq, 0) & rq);
        let mut pinned = 0u64;
        while pinners != 0 {
            let p_sq = pinners.trailing_zeros() as usize;
            let between = magics::between_bb(ksq, p_sq) & occ;
            if between.count_ones() == 1 {
                pinned |= between & us_bb;
            }
            pinners &= pinners - 1;
        }
        pinned
    }

    #[inline]
    fn ep_exposes_king(&self, ksq: usize, from: Square, cap_sq: Square, to: Square) -> bool {
        let opp = !self.stm;
        let opp_bb = self.colors[opp.index()];
        let occ_after = (self.occupied() ^ from.bit() ^ cap_sq.bit()) | to.bit();
        let rq = (self.pieces[Piece::Rook.index()] | self.pieces[Piece::Queen.index()]) & opp_bb;
        if (magics::rook_attacks(ksq, occ_after) & rq) != 0 {
            return true;
        }
        let bq = (self.pieces[Piece::Bishop.index()] | self.pieces[Piece::Queen.index()]) & opp_bb;
        (magics::bishop_attacks(ksq, occ_after) & bq) != 0
    }

    #[inline]
    fn can_castle(&self, ksq: Square, rsq: Square, short: bool) -> bool {
        let rank = ksq.rank();
        let k_dst = Square::from_fr(if short { 6 } else { 2 }, rank);
        let r_dst = Square::from_fr(if short { 5 } else { 3 }, rank);
        let both = ksq.bit() | rsq.bit();
        let occ_no_kr = self.occupied() & !both;
        let k_path = magics::between_bb(ksq.index(), k_dst.index()) | k_dst.bit();
        let r_path = magics::between_bb(rsq.index(), r_dst.index()) | r_dst.bit();
        if (occ_no_kr & (k_path | r_path)) != 0 {
            return false;
        }
        let opp = !self.stm;
        let occ_no_r = self.occupied() & !rsq.bit();
        let mut check_path = k_path;
        while check_path != 0 {
            let sq = check_path.trailing_zeros() as usize;
            if self.is_attacked(sq, opp, occ_no_r) {
                return false;
            }
            check_path &= check_path - 1;
        }
        true
    }

    pub fn make_move(&mut self, mv: Move) -> UndoInfo {
        let z = zobrist();
        let stm = self.stm;
        let opp = !stm;
        let from = mv.from();
        let to = mv.to();
        let moved = self.mailbox[from.index()].expect("valid from piece");
        let captured = if mv.is_castle() {
            None
        } else if mv.is_ep() {
            Some(Piece::Pawn)
        } else {
            self.mailbox[to.index()]
        };

        let undo = UndoInfo {
            captured,
            castle_rooks: self.castle_rooks,
            castle_mask: self.castle_mask,
            ep: self.ep,
            halfmove: self.halfmove,
            hash: self.hash,
            pawn_key: self.pawn_key,
            non_pawn_key: self.non_pawn_key,
            checkers: self.checkers,
        };

        let mut h = self.hash ^ z.stm;
        let mut pk = self.pawn_key;
        let mut npk = self.non_pawn_key;

        if let Some(old_ep) = self.ep {
            h ^= z.ep_file[old_ep.file()];
            self.ep = None;
        }

        if mv.is_castle() {
            let short = to.file() > from.file();
            let rank = from.rank();
            let k_dst = Square::from_fr(if short { 6 } else { 2 }, rank);
            let r_dst = Square::from_fr(if short { 5 } else { 3 }, rank);

            self.remove_piece(stm, Piece::King, from);
            self.remove_piece(stm, Piece::Rook, to);
            self.put_piece(stm, Piece::King, k_dst);
            self.put_piece(stm, Piece::Rook, r_dst);

            let k_base = stm.index() * 6 + Piece::King.index();
            let r_base = stm.index() * 6 + Piece::Rook.index();
            h ^= z.psq[k_base][from.index()]
                ^ z.psq[k_base][k_dst.index()]
                ^ z.psq[r_base][to.index()]
                ^ z.psq[r_base][r_dst.index()];
            npk[stm.index()] ^= z.psq[r_base][to.index()] ^ z.psq[r_base][r_dst.index()];

            self.castle_rooks[stm.index()] = [None, None];
            self.halfmove = self.halfmove.saturating_add(1);
        } else {
            if let Some(cap) = captured {
                let cap_sq = if mv.is_ep() {
                    Square::from_fr(to.file(), from.rank())
                } else {
                    to
                };
                self.remove_piece(opp, cap, cap_sq);
                let cap_key = z.psq[opp.index() * 6 + cap.index()][cap_sq.index()];
                h ^= cap_key;
                if cap == Piece::Pawn {
                    pk ^= cap_key;
                } else if cap != Piece::King {
                    npk[opp.index()] ^= cap_key;
                }
            }

            let dst_piece = mv.promotion().unwrap_or(moved);
            self.remove_piece(stm, moved, from);
            self.put_piece(stm, dst_piece, to);

            let from_key = z.psq[stm.index() * 6 + moved.index()][from.index()];
            let to_key = z.psq[stm.index() * 6 + dst_piece.index()][to.index()];
            h ^= from_key ^ to_key;

            if moved == Piece::Pawn {
                pk ^= from_key;
            } else if moved != Piece::King {
                npk[stm.index()] ^= from_key;
            }
            if dst_piece == Piece::Pawn {
                pk ^= to_key;
            } else if dst_piece != Piece::King {
                npk[stm.index()] ^= to_key;
            }

            if moved == Piece::Pawn && from.rank().abs_diff(to.rank()) == 2 {
                let ep_sq = Square::new(((from.index() + to.index()) / 2) as u8);
                self.ep = Some(ep_sq);
                h ^= z.ep_file[ep_sq.file()];
            }

            if moved == Piece::King {
                self.castle_rooks[stm.index()] = [None, None];
            } else if moved == Piece::Rook {
                if self.castle_rooks[stm.index()][0] == Some(from) {
                    self.castle_rooks[stm.index()][0] = None;
                }
                if self.castle_rooks[stm.index()][1] == Some(from) {
                    self.castle_rooks[stm.index()][1] = None;
                }
            }
            if captured == Some(Piece::Rook) {
                if self.castle_rooks[opp.index()][0] == Some(to) {
                    self.castle_rooks[opp.index()][0] = None;
                }
                if self.castle_rooks[opp.index()][1] == Some(to) {
                    self.castle_rooks[opp.index()][1] = None;
                }
            }

            if moved == Piece::Pawn || captured.is_some() {
                self.halfmove = 0;
            } else {
                self.halfmove = self.halfmove.saturating_add(1);
            }
        }

        let new_mask = self.compute_castle_mask();
        if new_mask != self.castle_mask {
            h ^= z.castle[self.castle_mask as usize] ^ z.castle[new_mask as usize];
            self.castle_mask = new_mask;
        }

        if stm == Color::Black {
            self.fullmove = self.fullmove.saturating_add(1);
        }
        self.stm = opp;
        self.hash = h;
        self.pawn_key = pk;
        self.non_pawn_key = npk;
        self.checkers = self.attackers_to(self.king(opp).index(), stm, self.occupied());
        undo
    }

    pub fn undo_move(&mut self, mv: Move, undo: UndoInfo) {
        let opp = self.stm;
        let stm = !opp;
        let from = mv.from();
        let to = mv.to();

        if stm == Color::Black {
            self.fullmove = self.fullmove.saturating_sub(1);
        }
        self.stm = stm;

        if mv.is_castle() {
            let short = to.file() > from.file();
            let rank = from.rank();
            let k_dst = Square::from_fr(if short { 6 } else { 2 }, rank);
            let r_dst = Square::from_fr(if short { 5 } else { 3 }, rank);

            self.remove_piece(stm, Piece::King, k_dst);
            self.remove_piece(stm, Piece::Rook, r_dst);
            self.put_piece(stm, Piece::King, from);
            self.put_piece(stm, Piece::Rook, to);
        } else {
            let dst_piece = self.mailbox[to.index()].expect("valid dst piece");
            let orig_piece = if mv.is_promo() {
                Piece::Pawn
            } else {
                dst_piece
            };
            self.remove_piece(stm, dst_piece, to);
            self.put_piece(stm, orig_piece, from);

            if let Some(cap) = undo.captured {
                let cap_sq = if mv.is_ep() {
                    Square::from_fr(to.file(), from.rank())
                } else {
                    to
                };
                self.put_piece(opp, cap, cap_sq);
            }
        }

        self.castle_rooks = undo.castle_rooks;
        self.castle_mask = undo.castle_mask;
        self.ep = undo.ep;
        self.halfmove = undo.halfmove;
        self.hash = undo.hash;
        self.pawn_key = undo.pawn_key;
        self.non_pawn_key = undo.non_pawn_key;
        self.checkers = undo.checkers;
    }

    pub fn make_null_move(&mut self) -> Option<UndoInfo> {
        if self.checkers != 0 {
            return None;
        }
        let z = zobrist();
        let undo = UndoInfo {
            captured: None,
            castle_rooks: self.castle_rooks,
            castle_mask: self.castle_mask,
            ep: self.ep,
            halfmove: self.halfmove,
            hash: self.hash,
            pawn_key: self.pawn_key,
            non_pawn_key: self.non_pawn_key,
            checkers: self.checkers,
        };
        let mut h = self.hash ^ z.stm;
        if let Some(old_ep) = self.ep {
            h ^= z.ep_file[old_ep.file()];
            self.ep = None;
        }
        self.stm = !self.stm;
        self.halfmove = self.halfmove.saturating_add(1);
        self.hash = h;
        Some(undo)
    }

    pub fn undo_null_move(&mut self, undo: UndoInfo) {
        self.stm = !self.stm;
        self.ep = undo.ep;
        self.halfmove = undo.halfmove;
        self.hash = undo.hash;
    }

    #[inline]
    pub fn gives_check(&self, mv: Move) -> bool {
        let stm = self.stm;
        let opp = !stm;
        let opp_king = self.king(opp);
        let king_bb = opp_king.bit();
        let from = mv.from();
        let to = mv.to();

        if mv.is_castle() {
            let short = to.file() > from.file();
            let rank = from.rank();
            let k_dst = Square::from_fr(if short { 6 } else { 2 }, rank);
            let r_dst = Square::from_fr(if short { 5 } else { 3 }, rank);
            let occ_after = (self.occupied() ^ from.bit() ^ to.bit()) | k_dst.bit() | r_dst.bit();
            return (magics::rook_attacks(r_dst.index(), occ_after) & king_bb) != 0;
        }

        let piece = self.mailbox[from.index()].expect("valid piece");
        let moved = mv.promotion().unwrap_or(piece);

        if mv.is_ep() {
            let cap_sq = Square::from_fr(to.file(), from.rank());
            let occ_after = (self.occupied() ^ from.bit() ^ cap_sq.bit()) | to.bit();
            if (magics::pawn_attacks(stm.index(), to.index()) & king_bb) != 0 {
                return true;
            }
            let bq = (self.pieces[Piece::Bishop.index()] | self.pieces[Piece::Queen.index()])
                & self.colors[stm.index()];
            let rq = (self.pieces[Piece::Rook.index()] | self.pieces[Piece::Queen.index()])
                & self.colors[stm.index()];
            return (magics::bishop_attacks(opp_king.index(), occ_after) & bq) != 0
                || (magics::rook_attacks(opp_king.index(), occ_after) & rq) != 0;
        }

        if moved == Piece::Pawn && (magics::pawn_attacks(stm.index(), to.index()) & king_bb) != 0 {
            return true;
        }
        if moved == Piece::Knight && (magics::knight_attacks(to.index()) & king_bb) != 0 {
            return true;
        }

        let from_bb = from.bit();
        let to_bb = to.bit();
        let occ_after = (self.occupied() ^ from_bb) | to_bb;
        let stm_bb = self.colors[stm.index()];
        let stm_diag = ((self.pieces[Piece::Bishop.index()] | self.pieces[Piece::Queen.index()])
            & stm_bb
            & !from_bb)
            | if matches!(moved, Piece::Bishop | Piece::Queen) {
                to_bb
            } else {
                0
            };
        let stm_ortho = ((self.pieces[Piece::Rook.index()] | self.pieces[Piece::Queen.index()])
            & stm_bb
            & !from_bb)
            | if matches!(moved, Piece::Rook | Piece::Queen) {
                to_bb
            } else {
                0
            };

        (magics::bishop_attacks(opp_king.index(), occ_after) & stm_diag) != 0
            || (magics::rook_attacks(opp_king.index(), occ_after) & stm_ortho) != 0
    }

    pub fn gen_moves_until<F: FnMut(Move, bool) -> bool>(&self, mut f: F) -> bool {
        let stm = self.stm;
        let opp = !stm;
        let us = self.colors[stm.index()];
        let them = self.colors[opp.index()];
        let occ = us | them;
        let ksq = self.king(stm);
        let n_checkers = self.checkers.count_ones();

        // King moves (always generated, even in double check)
        let occ_no_king = occ ^ ksq.bit();
        let mut king_targets = magics::king_attacks(ksq.index()) & !us;
        while king_targets != 0 {
            let to = Square(king_targets.trailing_zeros() as u8);
            if !self.is_attacked(to.index(), opp, occ_no_king)
                && f(Move::new_normal(ksq, to), (them & to.bit()) != 0)
            {
                return true;
            }
            king_targets &= king_targets - 1;
        }

        if n_checkers >= 2 {
            return false;
        }

        let pinned = self.pinned(stm);
        let check_mask = if n_checkers == 1 {
            let c_sq = self.checkers.trailing_zeros() as usize;
            self.checkers | magics::between_bb(ksq.index(), c_sq)
        } else {
            !0u64
        };

        // Castling (only when not in check)
        if n_checkers == 0 {
            for (i, &short) in [true, false].iter().enumerate() {
                if let Some(rsq) = self.castle_rooks[stm.index()][i] {
                    if self.can_castle(ksq, rsq, short) && f(Move::new_castle(ksq, rsq), false) {
                        return true;
                    }
                }
            }
        }

        // Pawns
        let pawns = self.pieces[Piece::Pawn.index()] & us;
        let (push_offset, start_rank, promo_rank) = if stm == Color::White {
            (8i32, 1usize, 7usize)
        } else {
            (-8i32, 6usize, 0usize)
        };
        let promo_rank_bb = 0xFFu64 << (promo_rank * 8);

        let mut p_bb = pawns;
        while p_bb != 0 {
            let from = Square(p_bb.trailing_zeros() as u8);
            p_bb &= p_bb - 1;
            let pin_ray = if (pinned & from.bit()) != 0 {
                magics::line_bb(ksq.index(), from.index())
            } else {
                !0u64
            };

            // Captures
            let mut caps =
                magics::pawn_attacks(stm.index(), from.index()) & them & check_mask & pin_ray;
            while caps != 0 {
                let to = Square(caps.trailing_zeros() as u8);
                caps &= caps - 1;
                if (to.bit() & promo_rank_bb) != 0 {
                    for promo in [Piece::Queen, Piece::Rook, Piece::Bishop, Piece::Knight] {
                        if f(Move::new_promo(from, to, promo), true) {
                            return true;
                        }
                    }
                } else if f(Move::new_normal(from, to), true) {
                    return true;
                }
            }

            // En passant
            if let Some(ep_sq) = self.ep {
                if (magics::pawn_attacks(stm.index(), from.index()) & ep_sq.bit()) != 0
                    && (pin_ray & ep_sq.bit()) != 0
                {
                    let cap_sq = Square::from_fr(ep_sq.file(), from.rank());
                    if ((ep_sq.bit() | cap_sq.bit()) & check_mask) != 0
                        && !self.ep_exposes_king(ksq.index(), from, cap_sq, ep_sq)
                        && f(Move::new_ep(from, ep_sq), true)
                    {
                        return true;
                    }
                }
            }

            // Pushes
            let one = Square(((from.index() as i32) + push_offset) as u8);
            if (occ & one.bit()) == 0 {
                if (one.bit() & check_mask & pin_ray) != 0 {
                    if (one.bit() & promo_rank_bb) != 0 {
                        for promo in [Piece::Queen, Piece::Rook, Piece::Bishop, Piece::Knight] {
                            if f(Move::new_promo(from, one, promo), true) {
                                return true;
                            }
                        }
                    } else if f(Move::new_normal(from, one), false) {
                        return true;
                    }
                }
                if from.rank() == start_rank {
                    let two = Square(((one.index() as i32) + push_offset) as u8);
                    if (occ & two.bit()) == 0
                        && (two.bit() & check_mask & pin_ray) != 0
                        && f(Move::new_normal(from, two), false)
                    {
                        return true;
                    }
                }
            }
        }

        // Knights (pinned knights can never move)
        let mut knights = self.pieces[Piece::Knight.index()] & us & !pinned;
        while knights != 0 {
            let from = Square(knights.trailing_zeros() as u8);
            knights &= knights - 1;
            let mut targets = magics::knight_attacks(from.index()) & !us & check_mask;
            while targets != 0 {
                let to = Square(targets.trailing_zeros() as u8);
                targets &= targets - 1;
                if f(Move::new_normal(from, to), (them & to.bit()) != 0) {
                    return true;
                }
            }
        }

        // Bishops
        let mut bishops = self.pieces[Piece::Bishop.index()] & us;
        while bishops != 0 {
            let from = Square(bishops.trailing_zeros() as u8);
            bishops &= bishops - 1;
            let pin_ray = if (pinned & from.bit()) != 0 {
                magics::line_bb(ksq.index(), from.index())
            } else {
                !0u64
            };
            let mut targets =
                magics::bishop_attacks(from.index(), occ) & !us & check_mask & pin_ray;
            while targets != 0 {
                let to = Square(targets.trailing_zeros() as u8);
                targets &= targets - 1;
                if f(Move::new_normal(from, to), (them & to.bit()) != 0) {
                    return true;
                }
            }
        }

        // Rooks
        let mut rooks = self.pieces[Piece::Rook.index()] & us;
        while rooks != 0 {
            let from = Square(rooks.trailing_zeros() as u8);
            rooks &= rooks - 1;
            let pin_ray = if (pinned & from.bit()) != 0 {
                magics::line_bb(ksq.index(), from.index())
            } else {
                !0u64
            };
            let mut targets = magics::rook_attacks(from.index(), occ) & !us & check_mask & pin_ray;
            while targets != 0 {
                let to = Square(targets.trailing_zeros() as u8);
                targets &= targets - 1;
                if f(Move::new_normal(from, to), (them & to.bit()) != 0) {
                    return true;
                }
            }
        }

        // Queens
        let mut queens = self.pieces[Piece::Queen.index()] & us;
        while queens != 0 {
            let from = Square(queens.trailing_zeros() as u8);
            queens &= queens - 1;
            let pin_ray = if (pinned & from.bit()) != 0 {
                magics::line_bb(ksq.index(), from.index())
            } else {
                !0u64
            };
            let mut targets = magics::queen_attacks(from.index(), occ) & !us & check_mask & pin_ray;
            while targets != 0 {
                let to = Square(targets.trailing_zeros() as u8);
                targets &= targets - 1;
                if f(Move::new_normal(from, to), (them & to.bit()) != 0) {
                    return true;
                }
            }
        }

        false
    }

    #[inline]
    pub fn gen_moves_split<FN, FQ>(&self, mut on_noisy: FN, mut on_quiet: FQ)
    where
        FN: FnMut(Move),
        FQ: FnMut(Move),
    {
        self.gen_moves_until(|m, noisy| {
            if noisy {
                on_noisy(m);
            } else {
                on_quiet(m);
            }
            false
        });
    }

    #[inline]
    pub fn gen_moves<F: FnMut(Move)>(&self, noisy_only: bool, mut f: F) {
        self.gen_moves_until(|m, noisy| {
            if !noisy_only || noisy {
                f(m);
            }
            false
        });
    }

    #[inline]
    pub fn has_legal(&self) -> bool {
        self.gen_moves_until(|_, _| true)
    }

    pub fn is_legal(&self, mv: Move) -> bool {
        if mv.is_null() || (!mv.is_promo() && ((mv.0 >> 12) & 3) != 0) {
            return false;
        }
        let from = mv.from();
        let to = mv.to();
        if from == to {
            return false;
        }
        let stm = self.stm;
        let opp = !stm;
        let us = self.colors[stm.index()];
        let them = self.colors[opp.index()];
        let occ = us | them;
        if (us & from.bit()) == 0 {
            return false;
        }
        let Some(pc) = self.mailbox[from.index()] else {
            return false;
        };

        if mv.is_castle() {
            if pc != Piece::King || self.checkers != 0 || mv.promotion().is_some() {
                return false;
            }
            for (i, &short) in [true, false].iter().enumerate() {
                if self.castle_rooks[stm.index()][i] == Some(to) {
                    return self.can_castle(from, to, short);
                }
            }
            return false;
        }

        if (us & to.bit()) != 0 {
            return false;
        }

        let ksq = self.king(stm);
        if pc == Piece::King {
            return !mv.is_promo()
                && !mv.is_ep()
                && (magics::king_attacks(from.index()) & to.bit()) != 0
                && !self.is_attacked(to.index(), opp, occ ^ from.bit());
        }

        let n_checkers = self.checkers.count_ones();
        if n_checkers >= 2 {
            return false;
        }
        let check_mask = if n_checkers == 1 {
            let c_sq = self.checkers.trailing_zeros() as usize;
            self.checkers | magics::between_bb(ksq.index(), c_sq)
        } else {
            !0u64
        };

        let pinned = self.pinned(stm);
        if (pinned & from.bit()) != 0
            && (magics::line_bb(ksq.index(), from.index()) & to.bit()) == 0
        {
            return false;
        }

        if mv.is_ep() {
            if pc != Piece::Pawn || self.ep != Some(to) {
                return false;
            }
            if (magics::pawn_attacks(stm.index(), from.index()) & to.bit()) == 0 {
                return false;
            }
            let cap_sq = Square::from_fr(to.file(), from.rank());
            return ((to.bit() | cap_sq.bit()) & check_mask) != 0
                && !self.ep_exposes_king(ksq.index(), from, cap_sq, to);
        }

        if (to.bit() & check_mask) == 0 {
            return false;
        }

        let promo_rank = if stm == Color::White { 7 } else { 0 };
        if mv.is_promo() {
            if pc != Piece::Pawn || to.rank() != promo_rank {
                return false;
            }
        } else if pc == Piece::Pawn && to.rank() == promo_rank {
            return false;
        }

        match pc {
            Piece::Pawn => {
                if (them & to.bit()) != 0 {
                    (magics::pawn_attacks(stm.index(), from.index()) & to.bit()) != 0
                } else {
                    let (push, start_rank) = if stm == Color::White {
                        (8i32, 1usize)
                    } else {
                        (-8i32, 6usize)
                    };
                    let one = from.index() as i32 + push;
                    if to.index() as i32 == one {
                        true
                    } else {
                        from.rank() == start_rank
                            && (occ & (1u64 << one)) == 0
                            && to.index() as i32 == one + push
                    }
                }
            }
            Piece::Knight => (magics::knight_attacks(from.index()) & to.bit()) != 0,
            Piece::Bishop => (magics::bishop_attacks(from.index(), occ) & to.bit()) != 0,
            Piece::Rook => (magics::rook_attacks(from.index(), occ) & to.bit()) != 0,
            Piece::Queen => (magics::queen_attacks(from.index(), occ) & to.bit()) != 0,
            Piece::King => unreachable!(),
        }
    }

    pub fn parse_uci(&self, s: &str) -> Option<Move> {
        let bytes = s.as_bytes();
        if bytes.len() != 4 && bytes.len() != 5 {
            return None;
        }
        let from = Square::from_algebraic(&s[0..2])?;
        let to = Square::from_algebraic(&s[2..4])?;
        let promo = if bytes.len() == 5 {
            Some(match bytes[4] {
                b'n' => Piece::Knight,
                b'b' => Piece::Bishop,
                b'r' => Piece::Rook,
                b'q' => Piece::Queen,
                _ => return None,
            })
        } else {
            None
        };

        let pc = self.piece_on(from)?;
        if pc == Piece::King && promo.is_none() {
            if self.castle_rooks[self.stm.index()].contains(&Some(to)) {
                let mv = Move::new_castle(from, to);
                return self.is_legal(mv).then_some(mv);
            }
            if from.file() == 4 && from.rank() == to.rank() && (to.file() == 6 || to.file() == 2) {
                let idx = usize::from(to.file() == 2);
                if let Some(rsq) = self.castle_rooks[self.stm.index()][idx] {
                    let mv = Move::new_castle(from, rsq);
                    return self.is_legal(mv).then_some(mv);
                }
            }
        }

        let mv = if let Some(p) = promo {
            Move::new_promo(from, to, p)
        } else if pc == Piece::Pawn && self.ep == Some(to) && from.file() != to.file() {
            Move::new_ep(from, to)
        } else {
            Move::new_normal(from, to)
        };
        self.is_legal(mv).then_some(mv)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn perft(b: &mut Board, depth: u32) -> u64 {
        if depth == 0 {
            return 1;
        }
        let mut moves = Vec::with_capacity(64);
        b.gen_moves(false, |m| moves.push(m));
        if depth == 1 {
            return moves.len() as u64;
        }
        let mut nodes = 0u64;
        for m in moves {
            let undo = b.make_move(m);
            nodes += perft(b, depth - 1);
            b.undo_move(m, undo);
        }
        nodes
    }

    #[test]
    fn perft_suite() {
        let cases: &[(&str, u32, u64)] = &[
            (
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                5,
                4_865_609,
            ),
            (
                "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
                4,
                4_085_603,
            ),
            ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 5, 674_624),
            (
                "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
                4,
                422_333,
            ),
            (
                "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
                4,
                2_103_487,
            ),
        ];
        for &(fen, d, expected) in cases {
            let mut b = Board::from_fen(fen).unwrap();
            let orig = b.clone();
            assert_eq!(perft(&mut b, d), expected, "Perft failed on {fen}");
            assert_eq!(b, orig, "Undo corrupted board on {fen}");
        }
    }

    #[test]
    fn legality_gives_check_and_threats_consistency() {
        let fens = [
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "4k3/P7/8/3pP3/8/8/8/4K3 w - d6 0 1",
            "k3r3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",
            "rk1q1r2/pppppppp/8/8/8/8/PPPPPPPP/1RKQ1R2 w HBhb - 0 1",
        ];
        for fen in fens {
            let mut b = Board::from_fen(fen).unwrap();
            let mut legal = Vec::new();
            b.gen_moves(false, |m| legal.push(m));
            assert_eq!(b.has_legal(), !legal.is_empty());

            // Check enemy_attacks matches square-by-square is_attacked
            let atk = b.enemy_attacks();
            for sq in 0..64 {
                assert_eq!(
                    (atk & (1u64 << sq)) != 0,
                    b.is_attacked(sq, !b.side_to_move(), b.occupied()),
                    "enemy_attacks mismatch at sq {sq} on {fen}"
                );
            }

            // Verify every legal move passes is_legal and gives_check matches child.checkers()
            for &m in &legal {
                assert!(b.is_legal(m), "legal move rejected: {m:?} on {fen}");
                let gc = b.gives_check(m);
                let u = b.make_move(m);
                assert_eq!(
                    gc,
                    b.checkers() != 0,
                    "gives_check mismatch: {m:?} on {fen}"
                );
                b.undo_move(m, u);
            }

            // Random illegal u16 moves must never pass is_legal unless in `legal`
            for raw in (1u16..=65535).step_by(97) {
                let m = Move(raw);
                assert_eq!(
                    b.is_legal(m),
                    legal.contains(&m),
                    "is_legal mismatch raw={raw}"
                );
            }
        }
    }
}
