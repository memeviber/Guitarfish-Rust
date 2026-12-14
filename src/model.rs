//! V9 NNUE loading and evaluation.
use crate::simd::{dot4_u8_i8, dot_u8_i8, fc1_v9_screlu, init_i16, v9_activate_i16};
use std::fs;
use std::path::Path;

const EMBEDDED_V9_NET: &[u8] = include_bytes!("..\\models\\guitarfish_v9.gfnet");

#[repr(align(32))]
struct AlignedAct([u8; 2048]);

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
        if kind != 3 || features != 12288 || !(64..=1024).contains(&width) || width % 32 != 0 {
            return Err(format!(
                "Unsupported model kind={kind} features={features} width={width}; only V9 is supported"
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
        if !(0.1..=10000.0).contains(&scale) {
            return Err("Invalid score scale".into());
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

    pub fn width(&self) -> usize {
        match self {
            Model::V9 { ft_bias, .. } => ft_bias.len(),
        }
    }

    pub fn name(&self) -> &'static str {
        "Guitarfish V9-EVO Int"
    }

    #[inline]
    pub fn row_i16(&self, idx: usize) -> &[i16] {
        match self {
            Model::V9 { ft, ft_bias, .. } => {
                let width = ft_bias.len();
                &ft[idx * width..(idx + 1) * width]
            }
        }
    }

    pub fn initialize(&self, acc: &mut [i16]) {
        match self {
            Model::V9 { ft_bias, .. } => init_i16(acc, ft_bias),
        }
    }

    #[inline]
    pub fn eval(&self, ints: &[i16], stm: usize, piece_count: usize) -> i32 {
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
                let mut act_buf = AlignedAct([0u8; 2048]);
                let act = &mut act_buf.0[..width2];
                for perspective in 0..2 {
                    let offset = (stm ^ perspective) * width;
                    v9_activate_i16(
                        &ints[offset..offset + width],
                        &mut act[perspective * width..(perspective + 1) * width],
                    );
                }

                let mut hidden = [0u8; 48];
                let (h1_out, h2_out) = hidden.split_at_mut(32);
                fc1_v9_screlu(act, h1, h1_bias, h1_out);

                for output in (0..16).step_by(4) {
                    let sums = dot4_u8_i8(
                        h1_out,
                        &h2[output * 32..(output + 1) * 32],
                        &h2[(output + 1) * 32..(output + 2) * 32],
                        &h2[(output + 2) * 32..(output + 3) * 32],
                        &h2[(output + 3) * 32..(output + 4) * 32],
                    );
                    for lane in 0..4 {
                        let value =
                            ((h2_bias[output + lane] + sums[lane]) >> 5).clamp(0, 127) as u32;
                        h2_out[output + lane] = ((value * value) / 127) as u8;
                    }
                }

                let bucket = ((piece_count.saturating_sub(1)) / 4).min(7);
                let output_row = &out[bucket * 48..(bucket + 1) * 48];
                let value = out_bias[bucket] + dot_u8_i8(&hidden, output_row);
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
    fn rejects_non_v9_gfnet_kinds() {
        for kind in [1u32, 2] {
            let mut header = b"GFNETV01".to_vec();
            header.extend_from_slice(&kind.to_le_bytes());
            header.extend_from_slice(&(if kind == 1 { 41024u32 } else { 7106 }).to_le_bytes());
            header.extend_from_slice(&(if kind == 1 { 256u32 } else { 1024 }).to_le_bytes());
            header.extend_from_slice(&1.0f32.to_le_bytes());

            let error = match Model::from_bytes(&header) {
                Err(error) => error,
                Ok(_) => panic!("Non-V9 model was accepted"),
            };
            assert!(error.contains("only V9 is supported"));
        }
    }
}
