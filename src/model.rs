//! V9/V10 NNUE loading and evaluation.
use crate::simd::{
    dot48_u8_i8, init_i16, v10_fc2_screlu, v10_pairwise_fc1_screlu,
    v9_activate_fc1_screlu, v9_fc2_screlu,
};
use std::fs;
use std::path::Path;

const EMBEDDED_V9_NET: &[u8] = include_bytes!("../models/guitarfish_v9.gfnet");

pub enum Model {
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
    V10 {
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
        let bytes = &self.buf[self.pos..end];
        self.pos = end;
        Ok(bytes)
    }

    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.bytes(4)?.try_into().unwrap()))
    }

    fn f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_le_bytes(self.bytes(4)?.try_into().unwrap()))
    }

    fn i16vec(&mut self, len: usize) -> Result<Vec<i16>, String> {
        Ok(self
            .bytes(len.checked_mul(2).ok_or("Weight array overflow")?)?
            .chunks_exact(2)
            .map(|bytes| i16::from_le_bytes(bytes.try_into().unwrap()))
            .collect())
    }

    fn i32vec(&mut self, len: usize) -> Result<Vec<i32>, String> {
        Ok(self
            .bytes(len.checked_mul(4).ok_or("Weight array overflow")?)?
            .chunks_exact(4)
            .map(|bytes| i32::from_le_bytes(bytes.try_into().unwrap()))
            .collect())
    }

    fn i8vec(&mut self, len: usize) -> Result<Vec<i8>, String> {
        Ok(self.bytes(len)?.iter().map(|&byte| byte as i8).collect())
    }
}

impl Model {
    pub fn pack_v9_h1(h1: &[i8], width: usize) -> Vec<i8> {
        let width2 = width * 2;
        let chunks = width2 / 4;
        let mut transposed = vec![0i8; 32 * width2];
        for output in 0..32 {
            for chunk in 0..chunks {
                for lane in 0..4 {
                    transposed[chunk * 128 + output * 4 + lane] =
                        h1[output * width2 + chunk * 4 + lane];
                }
            }
        }
        transposed
    }

    /// Packs 8 material stacks of `[16][width]` -> `[8][width / 4][16][4]`.
    pub fn pack_v10_h1(h1: &[i8], width: usize) -> Vec<i8> {
        let chunks = width / 4;
        let stack_len = 16 * width;
        let mut transposed = vec![0i8; 8 * stack_len];
        for bucket in 0..8 {
            let src = &h1[bucket * stack_len..(bucket + 1) * stack_len];
            let dst = &mut transposed[bucket * stack_len..(bucket + 1) * stack_len];
            for output in 0..16 {
                for chunk in 0..chunks {
                    for lane in 0..4 {
                        dst[chunk * 64 + output * 4 + lane] =
                            src[output * width + chunk * 4 + lane];
                    }
                }
            }
        }
        transposed
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        if let Some(value) = path.to_str() {
            let trimmed = value.trim();
            if trimmed.is_empty()
                || trimmed.eq_ignore_ascii_case("default")
                || trimmed.eq_ignore_ascii_case("embedded")
                || trimmed == "<empty>"
            {
                return Self::from_bytes(EMBEDDED_V9_NET);
            }
            let clean = Path::new(trimmed);
            if !clean.is_file() {
                return Err(format!("EvalFile not found: {}", clean.display()));
            }
            let data = fs::read(clean).map_err(|error| format!("{}: {error}", clean.display()))?;
            return Self::from_bytes(&data);
        }
        if !path.is_file() {
            return Err(format!("EvalFile not found: {}", path.display()));
        }
        let data = fs::read(path).map_err(|error| format!("{}: {error}", path.display()))?;
        Self::from_bytes(&data)
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        if data.len() > 68_000_000 {
            return Err("Network exceeds 68 MB limit".into());
        }
        let mut reader = Reader { buf: data, pos: 0 };
        if reader.bytes(8)? != b"GFNETV01" {
            return Err("Bad .gfnet magic".into());
        }
        let kind = reader.u32()?;
        let features = reader.u32()? as usize;
        let width = reader.u32()? as usize;
        let scale = reader.f32()?;
        if !(0.1..=10000.0).contains(&scale) {
            return Err("Invalid score scale".into());
        }

        match kind {
            3 => {
                if features != 12288 || !(64..=1024).contains(&width) || width % 32 != 0 {
                    return Err(format!(
                        "Unsupported V9 model features={features} width={width}"
                    ));
                }
                let ft_bias = reader.i16vec(width)?;
                let ft = reader.i16vec(12288 * width)?;
                let h1_bias = reader.i32vec(32)?;
                let h1_raw = reader.i8vec(32 * (2 * width))?;
                let h1 = Self::pack_v9_h1(&h1_raw, width);
                let h2_bias = reader.i32vec(16)?;
                let h2 = reader.i8vec(16 * 32)?;
                let out_bias = reader.i32vec(8)?;
                let out = reader.i8vec(8 * 48)?;
                if reader.pos != data.len() {
                    return Err("Unexpected trailing bytes".into());
                }
                Ok(Model::V9 {
                    ft_bias,
                    ft,
                    h1_bias,
                    h1,
                    h2_bias,
                    h2,
                    out_bias,
                    out,
                    scale,
                })
            }
            4 => {
                if features != 12288 || !(64..=1024).contains(&width) || width % 64 != 0 {
                    return Err(format!(
                        "Unsupported V10 model features={features} width={width}"
                    ));
                }
                let ft_bias = reader.i16vec(width)?;
                let ft = reader.i16vec(12288 * width)?;
                let h1_bias = reader.i32vec(8 * 16)?;
                let h1_raw = reader.i8vec(8 * 16 * width)?;
                let h1 = Self::pack_v10_h1(&h1_raw, width);
                let h2_bias = reader.i32vec(8 * 32)?;
                let h2 = reader.i8vec(8 * 32 * 16)?;
                let out_bias = reader.i32vec(8)?;
                let out = reader.i8vec(8 * 48)?;
                if reader.pos != data.len() {
                    return Err("Unexpected trailing bytes".into());
                }
                Ok(Model::V10 {
                    ft_bias,
                    ft,
                    h1_bias,
                    h1,
                    h2_bias,
                    h2,
                    out_bias,
                    out,
                    scale,
                })
            }
            _ => Err(format!(
                "Unsupported model kind={kind} features={features} width={width}; only V9/V10 are supported"
            )),
        }
    }

    pub fn width(&self) -> usize {
        match self {
            Model::V9 { ft_bias, .. } | Model::V10 { ft_bias, .. } => ft_bias.len(),
        }
    }

    pub fn name(&self) -> &'static str {
        match self {
            Model::V9 { .. } => "Guitarfish V9-EVO Int",
            Model::V10 { .. } => "Guitarfish V10 Pairwise Int",
        }
    }

    #[inline]
    pub fn row_i16(&self, idx: usize) -> &[i16] {
        match self {
            Model::V9 { ft, ft_bias, .. } | Model::V10 { ft, ft_bias, .. } => {
                let width = ft_bias.len();
                &ft[idx * width..(idx + 1) * width]
            }
        }
    }

    pub fn initialize(&self, acc: &mut [i16]) {
        match self {
            Model::V9 { ft_bias, .. } | Model::V10 { ft_bias, .. } => init_i16(acc, ft_bias),
        }
    }

    #[inline]
    pub fn eval(&self, ints: &[i16], stm: usize, piece_count: usize) -> i32 {
        let bucket = ((piece_count.saturating_sub(1)) / 4).min(7);
        match self {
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
                let width = ft_bias.len();
                let width2 = width * 2;
                let (ints0, ints1) = if stm == 0 {
                    (&ints[..width], &ints[width..width2])
                } else {
                    (&ints[width..width2], &ints[..width])
                };

                let mut hidden = [0u8; 48];
                let (h1_out, h2_out) = hidden.split_at_mut(32);
                v9_activate_fc1_screlu(ints0, ints1, h1, h1_bias, h1_out);
                v9_fc2_screlu(h1_out, h2, h2_bias, h2_out);

                let output_row = &out[bucket * 48..(bucket + 1) * 48];
                let value = out_bias[bucket] + dot48_u8_i8(&hidden, output_row);
                let fixed_scale = (scale * 1024.0).round() as i64;
                (((value as i64 * fixed_scale) / (127 * 1024)) as i32).clamp(-28000, 28000)
            }
            Model::V10 {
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
                let width = ft_bias.len();
                let width2 = width * 2;
                let (ints0, ints1) = if stm == 0 {
                    (&ints[..width], &ints[width..width2])
                } else {
                    (&ints[width..width2], &ints[..width])
                };

                let mut hidden = [0u8; 48];
                let (h1_out, h2_out) = hidden.split_at_mut(16);
                let h1_off = bucket * 16 * width;
                let h2_off = bucket * 32 * 16;
                v10_pairwise_fc1_screlu(
                    ints0,
                    ints1,
                    &h1[h1_off..h1_off + 16 * width],
                    &h1_bias[bucket * 16..(bucket + 1) * 16],
                    h1_out,
                );
                v10_fc2_screlu(
                    h1_out,
                    &h2[h2_off..h2_off + 32 * 16],
                    &h2_bias[bucket * 32..(bucket + 1) * 32],
                    h2_out,
                );

                let output_row = &out[bucket * 48..(bucket + 1) * 48];
                let value = out_bias[bucket] + dot48_u8_i8(&hidden, output_row);
                let fixed_scale = (scale * 1024.0).round() as i64;
                (((value as i64 * fixed_scale) / (127 * 1024)) as i32).clamp(-28000, 28000)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_unsupported_gfnet_kinds() {
        for kind in [1u32, 2] {
            let mut header = b"GFNETV01".to_vec();
            header.extend_from_slice(&kind.to_le_bytes());
            header.extend_from_slice(&(if kind == 1 { 41024u32 } else { 7106 }).to_le_bytes());
            header.extend_from_slice(&(if kind == 1 { 256u32 } else { 1024 }).to_le_bytes());
            header.extend_from_slice(&1.0f32.to_le_bytes());

            let error = match Model::from_bytes(&header) {
                Err(error) => error,
                Ok(_) => panic!("Unsupported model was accepted"),
            };
            assert!(error.contains("only V9/V10 are supported"));
        }
    }

    #[test]
    fn roundtrips_v10_format() {
        let width = 768usize;
        let mut data = b"GFNETV01".to_vec();
        data.extend_from_slice(&4u32.to_le_bytes());
        data.extend_from_slice(&12288u32.to_le_bytes());
        data.extend_from_slice(&(width as u32).to_le_bytes());
        data.extend_from_slice(&(400.0f32 / 64.0).to_le_bytes());
        data.extend_from_slice(&vec![0u8; width * 2]); // ft_bias
        data.extend_from_slice(&vec![0u8; 12288 * width * 2]); // ft
        data.extend_from_slice(&vec![0u8; 8 * 16 * 4]); // h1_bias
        data.extend_from_slice(&vec![0u8; 8 * 16 * width]); // h1
        data.extend_from_slice(&vec![0u8; 8 * 32 * 4]); // h2_bias
        data.extend_from_slice(&vec![0u8; 8 * 32 * 16]); // h2
        data.extend_from_slice(&vec![0u8; 8 * 4]); // out_bias
        data.extend_from_slice(&vec![0u8; 8 * 48]); // out

        let model = Model::from_bytes(&data).expect("V10 must load");
        assert_eq!(model.width(), width);
        assert_eq!(model.eval(&vec![0i16; width * 2], 0, 32), 0);
    }
}
