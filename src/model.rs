//! Three explicitly versioned, pre-converted NNUE backends.
//! Binary weights are data, not executable serialized objects.
use crate::simd::{
    clamp_u8_127, dot4_f32, dot4_u8_i8, dot_u8_i8, init_i16_to_i32, pool_clamp_mul, v9_activate,
};
use std::fs;
use std::path::Path;

const EMBEDDED_V9_NET: &[u8] = include_bytes!("..\\models\\guitarfish_v9.gfnet");

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Kind {
    Sf12,
    V64,
    V9,
}

pub enum Model {
    Sf12 {
        ft_bias: Vec<i16>,
        ft: Vec<i16>,
        h1_bias: Vec<i32>,
        h1: Vec<i8>,
        h2_bias: Vec<i32>,
        h2: Vec<i8>,
        out_bias: i32,
        out: Vec<i8>,
    },
    V64 {
        ft_bias: Vec<f32>,
        ft: Vec<f32>,
        h1_bias: Vec<f32>,
        h1: Vec<f32>,
        h2_bias: Vec<f32>,
        h2: Vec<f32>,
        out_bias: f32,
        out: Vec<f32>,
        scale: f32,
    },
    V9 {
        ft_bias: Vec<i16>,
        ft: Vec<i16>,
        h1_bias: Vec<i32>,
        h1: Vec<i8>,
        h2_bias: Vec<i32>,
        h2: Vec<i8>,
        out_bias: Vec<i32>,
        out: Vec<i8>,
        scale: f32,
    },
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}
impl<'a> Reader<'a> {
    fn bytes(&mut self, len: usize) -> Result<&'a [u8], String> {
        let end = self.pos.checked_add(len).ok_or("Overflow in weights")?;
        if end > self.buf.len() {
            return Err("Truncated network".to_string());
        }
        let v = &self.buf[self.pos..end];
        self.pos = end;
        Ok(v)
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.bytes(4)?.try_into().unwrap()))
    }
    fn f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_le_bytes(self.bytes(4)?.try_into().unwrap()))
    }
    fn fvec(&mut self, n: usize) -> Result<Vec<f32>, String> {
        let b = self.bytes(n.checked_mul(4).ok_or("Weight array overflow")?)?;
        let v: Vec<f32> = b
            .chunks_exact(4)
            .map(|x| f32::from_le_bytes(x.try_into().unwrap()))
            .collect();
        if v.iter().any(|x| !x.is_finite()) {
            return Err("Nonfinite weights".to_string());
        }
        Ok(v)
    }
    fn i16vec(&mut self, n: usize) -> Result<Vec<i16>, String> {
        Ok(self
            .bytes(n.checked_mul(2).ok_or("Weight array overflow")?)?
            .chunks_exact(2)
            .map(|x| i16::from_le_bytes(x.try_into().unwrap()))
            .collect())
    }
    fn i32vec(&mut self, n: usize) -> Result<Vec<i32>, String> {
        Ok(self
            .bytes(n.checked_mul(4).ok_or("Weight array overflow")?)?
            .chunks_exact(4)
            .map(|x| i32::from_le_bytes(x.try_into().unwrap()))
            .collect())
    }
    fn i8vec(&mut self, n: usize) -> Result<Vec<i8>, String> {
        Ok(self.bytes(n)?.iter().map(|&x| x as i8).collect())
    }
}

impl Model {
    pub fn load(path: &Path) -> Result<Self, String> {
        if let Some(s) = path.to_str() {
            let trimmed = s.trim();
            if trimmed.is_empty()
                || trimmed.eq_ignore_ascii_case("default")
                || trimmed.eq_ignore_ascii_case("embedded")
                || trimmed == "<empty>"
            {
                return Self::from_bytes(EMBEDDED_V9_NET);
            }
            let clean = Path::new(trimmed);
            return if clean.is_file() {
                let data = fs::read(clean).map_err(|e| format!("{}: {e}", clean.display()))?;
                Self::from_bytes(&data)
            } else {
                Err(format!("EvalFile not found: {}", clean.display()))
            };
        }
        if path.is_file() {
            let data = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
            Self::from_bytes(&data)
        } else {
            Err(format!("EvalFile not found: {}", path.display()))
        }
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        if data.len() > 68_000_000 {
            return Err("Network exceeds 68 MB limit".into());
        }
        let mut r = Reader { buf: data, pos: 0 };
        if r.bytes(8)? != b"GFNETV01" {
            return Err("Bad .gfnet magic".into());
        }
        let kind = r.u32()?;
        let features = r.u32()? as usize;
        let width = r.u32()? as usize;
        let scale = r.f32()?;
        let result = match (kind, features, width) {
            (1, 41024, 256) => {
                let ft_bias = r.i16vec(256)?;
                let ft = r.i16vec(41024 * 256)?;
                let h1_bias = r.i32vec(32)?;
                let h1 = r.i8vec(32 * 512)?;
                let h2_bias = r.i32vec(32)?;
                let h2 = r.i8vec(32 * 32)?;
                let out_bias = r.i32vec(1)?[0];
                let out = r.i8vec(32)?;
                Model::Sf12 {
                    ft_bias,
                    ft,
                    h1_bias,
                    h1,
                    h2_bias,
                    h2,
                    out_bias,
                    out,
                }
            }
            (2, 7106, 1024) => {
                let ft_bias = r.fvec(1024)?;
                let ft = r.fvec(7106 * 1024)?;
                let h1_bias = r.fvec(64)?;
                let h1 = r.fvec(64 * 1024)?;
                let h2_bias = r.fvec(32)?;
                let h2 = r.fvec(32 * 128)?;
                let out_bias = r.fvec(1)?[0];
                let out = r.fvec(32)?;
                Model::V64 {
                    ft_bias,
                    ft,
                    h1_bias,
                    h1,
                    h2_bias,
                    h2,
                    out_bias,
                    out,
                    scale,
                }
            }
            (3, 12288, width) if (64..=1024).contains(&width) && width % 32 == 0 => {
                let ft_bias = r.i16vec(width)?;
                let ft = r.i16vec(12288 * width)?;
                let h1_bias = r.i32vec(32)?;
                let h1 = r.i8vec(32 * (2 * width))?;
                let h2_bias = r.i32vec(16)?;
                let h2 = r.i8vec(16 * 32)?;
                let out_bias = r.i32vec(8)?;
                let out = r.i8vec(8 * 48)?;
                Model::V9 {
                    ft_bias,
                    ft,
                    h1_bias,
                    h1,
                    h2_bias,
                    h2,
                    out_bias,
                    out,
                    scale,
                }
            }
            _ => {
                return Err(format!(
                    "Unsupported model kind={kind} features={features} width={width}"
                ))
            }
        };
        if r.pos != data.len() {
            return Err("Unexpected trailing bytes".into());
        }
        if !(0.1..=10000.0).contains(&scale) {
            return Err("Invalid score scale".into());
        }
        Ok(result)
    }

    pub fn kind(&self) -> Kind {
        match self {
            Model::Sf12 { .. } => Kind::Sf12,
            Model::V64 { .. } => Kind::V64,
            Model::V9 { .. } => Kind::V9,
        }
    }
    pub fn width(&self) -> usize {
        match self {
            Model::Sf12 { .. } => 256,
            Model::V64 { .. } => 1024,
            Model::V9 { ft_bias, .. } => ft_bias.len(),
        }
    }
    pub fn name(&self) -> &'static str {
        match self.kind() {
            Kind::Sf12 => "Stockfish 12 HalfKP",
            Kind::V64 => "Guitarfish V6.4 KingIn",
            Kind::V9 => "Guitarfish V9-EVO Int",
        }
    }

    pub fn row_i16(&self, idx: usize) -> &[i16] {
        match self {
            Model::Sf12 { ft, .. } => &ft[idx * 256..(idx + 1) * 256],
            Model::V9 { ft, ft_bias, .. } => {
                let w = ft_bias.len();
                &ft[idx * w..(idx + 1) * w]
            }
            _ => unreachable!(),
        }
    }
    pub fn row_f32(&self, idx: usize) -> &[f32] {
        match self {
            Model::V64 { ft, .. } => &ft[idx * 1024..(idx + 1) * 1024],
            _ => unreachable!(),
        }
    }
    pub fn initialize(&self, accf: &mut [f32], acci: &mut [i32]) {
        match self {
            Model::Sf12 { ft_bias, .. } | Model::V9 { ft_bias, .. } => {
                let w = ft_bias.len();
                for p in 0..2 {
                    init_i16_to_i32(&mut acci[p * w..(p + 1) * w], ft_bias);
                }
            }
            Model::V64 { ft_bias, .. } => {
                let w = ft_bias.len();
                for p in 0..2 {
                    accf[p * w..(p + 1) * w].copy_from_slice(ft_bias);
                }
            }
        }
    }

    #[inline]
    pub fn eval(&self, floats: &[f32], ints: &[i32], stm: usize, piece_count: usize) -> i32 {
        match self {
            Model::Sf12 {
                h1_bias,
                h1,
                h2_bias,
                h2,
                out_bias,
                out,
                ..
            } => {
                let mut input = [0u8; 512];
                for p in 0..2 {
                    let s = (stm ^ p) * 256;
                    clamp_u8_127(&ints[s..s + 256], &mut input[p * 256..(p + 1) * 256]);
                }
                let mut layer = [0u8; 32];
                for o in (0..32).step_by(4) {
                    let sums = dot4_u8_i8(
                        &input,
                        &h1[o * 512..(o + 1) * 512],
                        &h1[(o + 1) * 512..(o + 2) * 512],
                        &h1[(o + 2) * 512..(o + 3) * 512],
                        &h1[(o + 3) * 512..(o + 4) * 512],
                    );
                    for k in 0..4 {
                        layer[o + k] = ((h1_bias[o + k] + sums[k]) >> 6).clamp(0, 127) as u8;
                    }
                }
                let mut value = *out_bias;
                for o in (0..32).step_by(4) {
                    let sums = dot4_u8_i8(
                        &layer,
                        &h2[o * 32..(o + 1) * 32],
                        &h2[(o + 1) * 32..(o + 2) * 32],
                        &h2[(o + 2) * 32..(o + 3) * 32],
                        &h2[(o + 3) * 32..(o + 4) * 32],
                    );
                    for k in 0..4 {
                        value +=
                            (out[o + k] as i32) * ((h2_bias[o + k] + sums[k]) >> 6).clamp(0, 127);
                    }
                }
                // SF12 integer-domain output, then PawnValueEg=208 centipawn scaling.
                let native = value / 16;
                ((native * 100) / 208).clamp(-28000, 28000)
            }
            Model::V64 {
                h1_bias,
                h1,
                h2_bias,
                h2,
                out_bias,
                out,
                scale,
                ..
            } => {
                let mut pooled = [0f32; 1024];
                for p in 0..2 {
                    let s = (stm ^ p) * 1024;
                    pool_clamp_mul(
                        &floats[s..s + 512],
                        &floats[s + 512..s + 1024],
                        &mut pooled[p * 512..(p + 1) * 512],
                    );
                }
                let mut z = [0f32; 128];
                for o in (0..64).step_by(4) {
                    let sums = dot4_f32(
                        &pooled,
                        &h1[o * 1024..(o + 1) * 1024],
                        &h1[(o + 1) * 1024..(o + 2) * 1024],
                        &h1[(o + 2) * 1024..(o + 3) * 1024],
                        &h1[(o + 3) * 1024..(o + 4) * 1024],
                    );
                    for k in 0..4 {
                        let c = (h1_bias[o + k] + sums[k]).clamp(0.0, 1.0);
                        z[o + k] = c;
                        z[o + k + 64] = c * c;
                    }
                }
                let mut value = *out_bias;
                for o in (0..32).step_by(4) {
                    let sums = dot4_f32(
                        &z,
                        &h2[o * 128..(o + 1) * 128],
                        &h2[(o + 1) * 128..(o + 2) * 128],
                        &h2[(o + 2) * 128..(o + 3) * 128],
                        &h2[(o + 3) * 128..(o + 4) * 128],
                    );
                    for k in 0..4 {
                        let c = (h2_bias[o + k] + sums[k]).clamp(0.0, 1.0);
                        value += out[o + k] * c * c;
                    }
                }
                ((value * scale) as i32).clamp(-28000, 28000)
            }
            Model::V9 {
                ft_bias,
                h1_bias,
                h1,
                h2_bias,
                h2,
                out_bias,
                out,
                scale,
                ..
            } => {
                // QA = 255 -> clamp(0, 255)^2 >> 9 maps to [0, 127] (255^2 / 512 = 127.002),
                // keeping all u8 activations <= 127 for AVX2 vpmaddubsw safety.
                let w = ft_bias.len();
                let w2 = w * 2;
                let mut act_buf = [0u8; 2048];
                let act = &mut act_buf[..w2];
                for p in 0..2 {
                    let s = (stm ^ p) * w;
                    v9_activate(&ints[s..s + w], &mut act[p * w..(p + 1) * w]);
                }

                let mut hidden = [0u8; 48];
                let (h1_slice, h2_slice) = hidden.split_at_mut(32);

                // Layer 1: QH1 = 64 -> >> 6 yields scale 127.
                for o in (0..32).step_by(4) {
                    let sums = dot4_u8_i8(
                        act,
                        &h1[o * w2..(o + 1) * w2],
                        &h1[(o + 1) * w2..(o + 2) * w2],
                        &h1[(o + 2) * w2..(o + 3) * w2],
                        &h1[(o + 3) * w2..(o + 4) * w2],
                    );
                    for k in 0..4 {
                        let c = ((h1_bias[o + k] + sums[k]) >> 6).clamp(0, 127) as u32;
                        h1_slice[o + k] = ((c * c) / 127) as u8;
                    }
                }

                // Layer 2: QH2 = 32 -> >> 5 yields scale 127.
                for o in (0..16).step_by(4) {
                    let sums = dot4_u8_i8(
                        h1_slice,
                        &h2[o * 32..(o + 1) * 32],
                        &h2[(o + 1) * 32..(o + 2) * 32],
                        &h2[(o + 2) * 32..(o + 3) * 32],
                        &h2[(o + 3) * 32..(o + 4) * 32],
                    );
                    for k in 0..4 {
                        let c = ((h2_bias[o + k] + sums[k]) >> 5).clamp(0, 127) as u32;
                        h2_slice[o + k] = ((c * c) / 127) as u8;
                    }
                }

                let bucket = ((piece_count.saturating_sub(1)) / 4).min(7);
                let out_row = &out[bucket * 48..(bucket + 1) * 48];
                let value = out_bias[bucket] + dot_u8_i8(&hidden, out_row);

                // Pure integer rescaling: header scale = wdl_scale / q_out; hidden scale = 127.
                let s_fixed = (scale * 1024.0).round() as i64;
                (((value as i64 * s_fixed) / (127 * 1024)) as i32).clamp(-28000, 28000)
            }
        }
    }
}
