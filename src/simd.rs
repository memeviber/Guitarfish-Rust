//! Native kernels selected at compile time. Portable builds use scalar code;
//! x86-64-v3 builds (AVX2, optionally FMA) use SIMD. No runtime dispatch.

/// Evaluates `$fast` on x86-64 + AVX2 builds and `$slow` everywhere else.
macro_rules! avx2 {
    ($fast:expr, $slow:expr) => {{
        #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
        {
            return unsafe { $fast };
        }
        #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
        {
            $slow
        }
    }};
}

#[allow(dead_code)]
const FC1_MAX_CHUNKS: usize = 512;

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
mod avx {
    use super::FC1_MAX_CHUNKS;
    use std::arch::x86_64::*;

    #[inline(always)]
    pub unsafe fn ld<T>(p: *const T) -> __m256i {
        _mm256_loadu_si256(p.cast())
    }

    /// AVX2 stand-in for VNNI `vpdpbusd`. Exact for u8 inputs <= 127: a pair sum
    /// cannot saturate i16 (worst case 2 * 127 * -128 = -32512).
    #[inline(always)]
    pub unsafe fn dpbusd(acc: __m256i, a: __m256i, b: __m256i) -> __m256i {
        _mm256_add_epi32(
            acc,
            _mm256_madd_epi16(_mm256_maddubs_epi16(a, b), _mm256_set1_epi16(1)),
        )
    }

    #[inline(always)]
    unsafe fn fma(a: __m256, b: __m256, c: __m256) -> __m256 {
        #[cfg(target_feature = "fma")]
        {
            _mm256_fmadd_ps(a, b, c)
        }
        #[cfg(not(target_feature = "fma"))]
        {
            _mm256_add_ps(_mm256_mul_ps(a, b), c)
        }
    }

    #[inline]
    pub unsafe fn dot4_f32(a: &[f32], w: [&[f32]; 4]) -> [f32; 4] {
        let n = w.iter().fold(a.len(), |m, s| m.min(s.len()));
        let (ap, p) = (a.as_ptr(), w.map(|s| s.as_ptr()));
        // acc[0..4]: elements i..i+8, acc[4..8]: elements i+8..i+16
        let mut acc = [_mm256_setzero_ps(); 8];
        let mut i = 0;
        while i + 16 <= n {
            let (x, y) = (_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(ap.add(i + 8)));
            for j in 0..4 {
                acc[j] = fma(x, _mm256_loadu_ps(p[j].add(i)), acc[j]);
                acc[j + 4] = fma(y, _mm256_loadu_ps(p[j].add(i + 8)), acc[j + 4]);
            }
            i += 16;
        }
        if i + 8 <= n {
            let x = _mm256_loadu_ps(ap.add(i));
            for j in 0..4 {
                acc[j] = fma(x, _mm256_loadu_ps(p[j].add(i)), acc[j]);
            }
            i += 8;
        }
        let s = |j: usize| _mm256_add_ps(acc[j], acc[j + 4]);
        let t = _mm256_hadd_ps(_mm256_hadd_ps(s(0), s(1)), _mm256_hadd_ps(s(2), s(3)));
        let r = _mm_add_ps(_mm256_castps256_ps128(t), _mm256_extractf128_ps(t, 1));
        let mut out = [0f32; 4];
        _mm_storeu_ps(out.as_mut_ptr(), r);
        for k in i..n {
            let x = *ap.add(k);
            for j in 0..4 {
                out[j] += x * *p[j].add(k);
            }
        }
        out
    }

    #[inline]
    pub unsafe fn dot_u8_i8(a: &[u8], b: &[i8]) -> i32 {
        let n = a.len().min(b.len());
        let (ap, bp) = (a.as_ptr(), b.as_ptr());
        let mut acc = [_mm256_setzero_si256(); 4];
        let mut i = 0;
        while i + 128 <= n {
            for j in 0..4 {
                acc[j] = dpbusd(acc[j], ld(ap.add(i + 32 * j)), ld(bp.add(i + 32 * j)));
            }
            i += 128;
        }
        while i + 32 <= n {
            acc[0] = dpbusd(acc[0], ld(ap.add(i)), ld(bp.add(i)));
            i += 32;
        }
        let s = _mm256_add_epi32(
            _mm256_add_epi32(acc[0], acc[1]),
            _mm256_add_epi32(acc[2], acc[3]),
        );
        let mut s = _mm_add_epi32(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
        if i + 16 <= n {
            let p = _mm_maddubs_epi16(
                _mm_loadu_si128(ap.add(i).cast()),
                _mm_loadu_si128(bp.add(i).cast()),
            );
            s = _mm_add_epi32(s, _mm_madd_epi16(p, _mm_set1_epi16(1)));
            i += 16;
        }
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4e));
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xb1));
        let mut sum = _mm_cvtsi128_si32(s);
        for k in i..n {
            sum += *ap.add(k) as i32 * *bp.add(k) as i32;
        }
        sum
    }

    #[inline]
    pub unsafe fn dot4_u8_i8(a: &[u8], w: [&[i8]; 4]) -> [i32; 4] {
        let n = w.iter().fold(a.len(), |m, s| m.min(s.len()));
        let (ap, p) = (a.as_ptr(), w.map(|s| s.as_ptr()));
        let mut acc = [_mm256_setzero_si256(); 4];
        let mut i = 0;
        while i + 32 <= n {
            let x = ld(ap.add(i));
            for j in 0..4 {
                acc[j] = dpbusd(acc[j], x, ld(p[j].add(i)));
            }
            i += 32;
        }
        let t = _mm256_hadd_epi32(
            _mm256_hadd_epi32(acc[0], acc[1]),
            _mm256_hadd_epi32(acc[2], acc[3]),
        );
        let r = _mm_add_epi32(_mm256_castsi256_si128(t), _mm256_extracti128_si256(t, 1));
        let mut out = [0i32; 4];
        _mm_storeu_si128(out.as_mut_ptr().cast(), r);
        for k in i..n {
            let x = *ap.add(k) as i32;
            for j in 0..4 {
                out[j] += x * *p[j].add(k) as i32;
            }
        }
        out
    }

    /// For each set bit j of an 8-bit mask: the list of set-bit indices, packed to the front.
    static NNZ_LUT: [[u16; 8]; 256] = {
        let mut t = [[0u16; 8]; 256];
        let mut m = 0;
        while m < 256 {
            let (mut k, mut j) = (0, 0);
            while j < 8 {
                if (m >> j) & 1 == 1 {
                    t[m][k] = j as u16;
                    k += 1;
                }
                j += 1;
            }
            m += 1;
        }
        t
    };

    /// 16 x i16 (already >> 6) -> clamp 0..127 -> c*c/127 (still i16, 0..=127).
    #[inline(always)]
    unsafe fn screlu_i16(s: __m256i) -> __m256i {
        let c = _mm256_min_epi16(
            _mm256_max_epi16(s, _mm256_setzero_si256()),
            _mm256_set1_epi16(127),
        );
        let t = _mm256_add_epi16(_mm256_mullo_epi16(c, c), _mm256_set1_epi16(1));
        _mm256_srli_epi16(_mm256_add_epi16(t, _mm256_srli_epi16(t, 7)), 7)
    }

    #[inline]
    pub unsafe fn fc1_v9_screlu(act: &[u8], h1_t: &[i8], bias: &[i32], out: &mut [u8]) {
        let n_chunks = act.len() / 4;
        let mut buf = core::mem::MaybeUninit::<[u16; FC1_MAX_CHUNKS + 8]>::uninit();
        let nnz = buf.as_mut_ptr().cast::<u16>();
        let mut len = 0usize;
        let act32 = act.as_ptr().cast::<u32>();
        let zero = _mm256_setzero_si256();

        // Collect indices of non-zero 4-byte chunks.
        let mut c = 0;
        while c + 8 <= n_chunks {
            let z = _mm256_cmpeq_epi32(_mm256_loadu_si256(act32.add(c).cast()), zero);
            let mask = (!_mm256_movemask_ps(_mm256_castsi256_ps(z)) & 0xFF) as usize;
            let idx = _mm_add_epi16(
                _mm_loadu_si128(NNZ_LUT[mask].as_ptr().cast()),
                _mm_set1_epi16(c as i16),
            );
            _mm_storeu_si128(nnz.add(len).cast(), idx);
            len += mask.count_ones() as usize;
            c += 8;
        }
        for k in c..n_chunks {
            if act32.add(k).read_unaligned() != 0 {
                *nnz.add(len) = k as u16;
                len += 1;
            }
        }

        let bp = bias.as_ptr();
        let mut acc = [ld(bp), ld(bp.add(8)), ld(bp.add(16)), ld(bp.add(24))];
        let hp = h1_t.as_ptr();
        for &i in std::slice::from_raw_parts(nnz, len) {
            let i = i as usize;
            let v = _mm256_set1_epi32(act32.add(i).read_unaligned() as i32);
            let w = hp.add(i * 128);
            for j in 0..4 {
                acc[j] = dpbusd(acc[j], v, ld(w.add(32 * j)));
            }
        }

        let sh = |i: usize| _mm256_srai_epi32(acc[i], 6);
        let s01 = _mm256_packs_epi32(sh(0), sh(1));
        let s23 = _mm256_packs_epi32(sh(2), sh(3));
        let packed = _mm256_packus_epi16(screlu_i16(s01), screlu_i16(s23));
        let fix = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        _mm256_storeu_si256(
            out.as_mut_ptr().cast(),
            _mm256_permutevar8x32_epi32(packed, fix),
        );
    }

    #[inline(always)]
    pub unsafe fn v9_act(v: __m256i) -> __m256i {
        let c = _mm256_min_epi16(
            _mm256_max_epi16(v, _mm256_setzero_si256()),
            _mm256_set1_epi16(255),
        );
        _mm256_srli_epi16(_mm256_mullo_epi16(c, c), 9)
    }

    #[inline(always)]
    pub unsafe fn clamp127_v(v: __m256i) -> __m256i {
        _mm256_min_epi16(
            _mm256_max_epi16(v, _mm256_setzero_si256()),
            _mm256_set1_epi16(127),
        )
    }

    /// Maps i16 -> u8 with `f` (vector) / `tail` (scalar remainder).
    #[inline(always)]
    pub unsafe fn i16_to_u8(
        src: &[i16],
        dst: &mut [u8],
        f: impl Fn(__m256i) -> __m256i,
        tail: impl Fn(i16) -> u8,
    ) {
        let n = src.len().min(dst.len());
        let (sp, dp) = (src.as_ptr(), dst.as_mut_ptr());
        let mut i = 0;
        while i + 32 <= n {
            let a = f(_mm256_loadu_si256(sp.add(i).cast()));
            let b = f(_mm256_loadu_si256(sp.add(i + 16).cast()));
            let packed = _mm256_packus_epi16(a, b);
            _mm256_storeu_si256(dp.add(i).cast(), _mm256_permute4x64_epi64(packed, 0xD8));
            i += 32;
        }
        for k in i..n {
            *dp.add(k) = tail(*sp.add(k));
        }
    }

    #[inline]
    pub unsafe fn pool_clamp_mul(a: &[f32], b: &[f32], dst: &mut [f32]) {
        let n = a.len().min(b.len()).min(dst.len());
        let (ap, bp, dp) = (a.as_ptr(), b.as_ptr(), dst.as_mut_ptr());
        let (zero, one) = (_mm256_setzero_ps(), _mm256_set1_ps(1.0));
        let c = |p: *const f32| _mm256_min_ps(one, _mm256_max_ps(zero, _mm256_loadu_ps(p)));
        let mut i = 0;
        while i + 8 <= n {
            _mm256_storeu_ps(dp.add(i), _mm256_mul_ps(c(ap.add(i)), c(bp.add(i))));
            i += 8;
        }
        for k in i..n {
            *dp.add(k) = (*ap.add(k)).clamp(0.0, 1.0) * (*bp.add(k)).clamp(0.0, 1.0);
        }
    }
}

// ---------------------------------------------------------------- dot products

#[inline]
pub fn dot4_f32(a: &[f32], w0: &[f32], w1: &[f32], w2: &[f32], w3: &[f32]) -> [f32; 4] {
    for w in [w0, w1, w2, w3] {
        debug_assert_eq!(a.len(), w.len());
    }
    avx2!(avx::dot4_f32(a, [w0, w1, w2, w3]), {
        let d = |w: &[f32]| a.iter().zip(w).map(|(&x, &y)| x * y).sum::<f32>();
        [d(w0), d(w1), d(w2), d(w3)]
    })
}

/// Input activations are clipped to 0..127, so the i16 pair sums cannot
/// saturate and the result is exact integer math.
#[inline]
pub fn dot_u8_i8(a: &[u8], b: &[i8]) -> i32 {
    debug_assert_eq!(a.len(), b.len());
    debug_assert!(a.iter().all(|&v| v <= 127));
    avx2!(
        avx::dot_u8_i8(a, b),
        a.iter()
            .zip(b)
            .map(|(&x, &y)| x as i32 * y as i32)
            .sum::<i32>()
    )
}

#[inline]
pub fn dot4_u8_i8(a: &[u8], w0: &[i8], w1: &[i8], w2: &[i8], w3: &[i8]) -> [i32; 4] {
    for w in [w0, w1, w2, w3] {
        debug_assert_eq!(a.len(), w.len());
    }
    debug_assert!(a.iter().all(|&v| v <= 127));
    avx2!(
        avx::dot4_u8_i8(a, [w0, w1, w2, w3]),
        [
            dot_u8_i8(a, w0),
            dot_u8_i8(a, w1),
            dot_u8_i8(a, w2),
            dot_u8_i8(a, w3)
        ]
    )
}

// ------------------------------------------------------------------- FC1 + SCReLU

fn fc1_v9_screlu_scalar(act: &[u8], h1_t: &[i8], bias: &[i32], out: &mut [u8]) {
    let mut sums: [i32; 32] = bias[..32].try_into().unwrap();
    for (c, a) in act.chunks_exact(4).enumerate() {
        if a.iter().all(|&x| x == 0) {
            continue;
        }
        let w = &h1_t[c * 128..(c + 1) * 128];
        for (s, wo) in sums.iter_mut().zip(w.chunks_exact(4)) {
            *s += a
                .iter()
                .zip(wo)
                .map(|(&x, &y)| x as i32 * y as i32)
                .sum::<i32>();
        }
    }
    for (o, s) in out.iter_mut().zip(sums) {
        let c = (s >> 6).clamp(0, 127) as u32;
        *o = ((c * c) / 127) as u8;
    }
}

/// Sparse transposed FC1 + SCReLU for V9 (`h1_t` shape `[act.len() / 4][32][4]`).
#[inline]
pub fn fc1_v9_screlu(act: &[u8], h1_t: &[i8], bias: &[i32], out: &mut [u8]) {
    assert_eq!(act.len() % 4, 0);
    assert!(h1_t.len() >= act.len() * 32);
    assert!(bias.len() >= 32);
    assert!(out.len() >= 32);
    debug_assert!(act.iter().all(|&v| v <= 127));
    avx2!(
        if act.len() / 4 <= FC1_MAX_CHUNKS {
            avx::fc1_v9_screlu(act, h1_t, bias, out)
        } else {
            fc1_v9_screlu_scalar(act, h1_t, bias, out)
        },
        fc1_v9_screlu_scalar(act, h1_t, bias, out)
    )
}

// ---------------------------------------------------------- i16 -> u8 activations

#[inline(always)]
fn act9(s: i16) -> u8 {
    let x = (s as i32).clamp(0, 255) as u32;
    ((x * x) >> 9) as u8
}

#[inline(always)]
fn clamp127(s: i16) -> u8 {
    (s as i32).clamp(0, 127) as u8
}

#[inline]
pub fn v9_activate_i16(src: &[i16], dst: &mut [u8]) {
    debug_assert_eq!(src.len(), dst.len());
    avx2!(avx::i16_to_u8(src, dst, |v| avx::v9_act(v), act9), {
        for (d, &s) in dst.iter_mut().zip(src) {
            *d = act9(s);
        }
    })
}

#[inline]
pub fn clamp_u8_127_i16(src: &[i16], dst: &mut [u8]) {
    debug_assert_eq!(src.len(), dst.len());
    avx2!(
        avx::i16_to_u8(src, dst, |v| avx::clamp127_v(v), clamp127),
        {
            for (d, &s) in dst.iter_mut().zip(src) {
                *d = clamp127(s);
            }
        }
    )
}

#[inline]
pub fn pool_clamp_mul(a: &[f32], b: &[f32], dst: &mut [f32]) {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), dst.len());
    avx2!(avx::pool_clamp_mul(a, b, dst), {
        for ((d, &x), &y) in dst.iter_mut().zip(a).zip(b) {
            *d = x.clamp(0.0, 1.0) * y.clamp(0.0, 1.0);
        }
    })
}

// ------------------------------------------------- accumulator add/sub (autovectorized)
// Plain elementwise loops: LLVM emits the same vpaddw/vpsubw/vaddps with AVX2 enabled.

#[inline]
pub fn init_i16(dst: &mut [i16], src: &[i16]) {
    dst.copy_from_slice(src);
}

#[inline]
pub fn add_i16(acc: &mut [i16], row: &[i16]) {
    debug_assert_eq!(acc.len(), row.len());
    for (a, &w) in acc.iter_mut().zip(row) {
        *a = a.wrapping_add(w);
    }
}

#[inline]
pub fn sub_i16(acc: &mut [i16], row: &[i16]) {
    debug_assert_eq!(acc.len(), row.len());
    for (a, &w) in acc.iter_mut().zip(row) {
        *a = a.wrapping_sub(w);
    }
}

#[inline]
pub fn sub_add_i16(acc: &mut [i16], sub: &[i16], add: &[i16]) {
    debug_assert_eq!(acc.len(), sub.len());
    debug_assert_eq!(acc.len(), add.len());
    for ((a, &s), &r) in acc.iter_mut().zip(sub).zip(add) {
        *a = a.wrapping_add(r).wrapping_sub(s);
    }
}

#[inline]
pub fn sub2_add_i16(acc: &mut [i16], sub1: &[i16], sub2: &[i16], add: &[i16]) {
    let n = acc.len();
    let (s1, s2, r) = (&sub1[..n], &sub2[..n], &add[..n]);
    for i in 0..n {
        acc[i] = acc[i]
            .wrapping_add(r[i])
            .wrapping_sub(s1[i])
            .wrapping_sub(s2[i]);
    }
}

#[inline]
pub fn add4_i16(acc: &mut [i16], r0: &[i16], r1: &[i16], r2: &[i16], r3: &[i16]) {
    let n = acc.len();
    let (r0, r1, r2, r3) = (&r0[..n], &r1[..n], &r2[..n], &r3[..n]);
    for i in 0..n {
        acc[i] = acc[i]
            .wrapping_add(r0[i])
            .wrapping_add(r1[i])
            .wrapping_add(r2[i])
            .wrapping_add(r3[i]);
    }
}

#[inline]
pub fn add_f32(acc: &mut [f32], row: &[f32]) {
    debug_assert_eq!(acc.len(), row.len());
    for (a, &w) in acc.iter_mut().zip(row) {
        *a += w;
    }
}

#[inline]
pub fn sub_f32(acc: &mut [f32], row: &[f32]) {
    debug_assert_eq!(acc.len(), row.len());
    for (a, &w) in acc.iter_mut().zip(row) {
        *a -= w;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ref_dot(a: &[u8], b: &[i8]) -> i32 {
        a.iter().zip(b).map(|(&x, &y)| x as i32 * y as i32).sum()
    }

    #[test]
    fn int_dot_all_lengths() {
        for n in 0..=300usize {
            let a: Vec<u8> = (0..n).map(|i| ((i * 31 + 5) % 128) as u8).collect();
            let w: Vec<Vec<i8>> = (0..4usize)
                .map(|r| {
                    (0..n)
                        .map(|c| (((c * (r + 3) * 17 + r) % 256) as i32 - 128) as i8)
                        .collect()
                })
                .collect();
            let d4 = dot4_u8_i8(&a, &w[0], &w[1], &w[2], &w[3]);
            for r in 0..4 {
                assert_eq!(dot_u8_i8(&a, &w[r]), ref_dot(&a, &w[r]), "n={n} r={r}");
                assert_eq!(d4[r], ref_dot(&a, &w[r]), "n={n} r={r}");
            }
        }
        let (a, b) = (vec![127u8; 1000], vec![-128i8; 1000]);
        assert_eq!(dot_u8_i8(&a, &b), ref_dot(&a, &b));
        assert_eq!(dot4_u8_i8(&a, &b, &b, &b, &b), [ref_dot(&a, &b); 4]);
    }

    #[test]
    fn float_dot4_tolerance() {
        for n in [0usize, 1, 7, 8, 15, 16, 17, 31, 64, 100, 1027] {
            let a: Vec<f32> = (0..n).map(|i| (i as f32 * 0.07).sin()).collect();
            let w: Vec<Vec<f32>> = (0..4usize)
                .map(|r| {
                    (0..n)
                        .map(|i| (i as f32 * 0.03 * (r + 1) as f32).cos())
                        .collect()
                })
                .collect();
            let got = dot4_f32(&a, &w[0], &w[1], &w[2], &w[3]);
            for r in 0..4 {
                let e: f64 = a
                    .iter()
                    .zip(&w[r])
                    .map(|(&x, &y)| x as f64 * y as f64)
                    .sum();
                assert!((got[r] as f64 - e).abs() < 1e-3, "n={n} r={r}");
            }
        }
    }

    fn transpose_h1(h1: &[i8], w2: usize) -> Vec<i8> {
        let mut t = vec![0i8; 32 * w2];
        for o in 0..32 {
            for c in 0..w2 / 4 {
                for k in 0..4 {
                    t[c * 128 + o * 4 + k] = h1[o * w2 + c * 4 + k];
                }
            }
        }
        t
    }

    #[test]
    fn fc1_matches_scalar_patterns() {
        for n_chunks in [
            0usize, 1, 3, 7, 8, 9, 13, 16, 17, 64, 100, 511, 512, 513, 600,
        ] {
            let w2 = n_chunks * 4;
            let h1: Vec<i8> = (0..32 * w2)
                .map(|i| (((i * 13) % 255) as i32 - 127) as i8)
                .collect();
            let h1_t = transpose_h1(&h1, w2);
            let bias: Vec<i32> = (0..32usize)
                .map(|i| ((i * 7919) % 20001) as i32 - 10000)
                .collect();
            for step in [0usize, 1, 2, 3, 5, 17] {
                let act: Vec<u8> = (0..w2)
                    .map(|i| {
                        if step != 0 && i % step == 0 {
                            ((i * 19 + 7) % 127 + 1) as u8
                        } else {
                            0
                        }
                    })
                    .collect();
                let (mut got, mut want) = ([0u8; 32], [0u8; 32]);
                fc1_v9_screlu(&act, &h1_t, &bias, &mut got);
                fc1_v9_screlu_scalar(&act, &h1_t, &bias, &mut want);
                assert_eq!(got, want, "n_chunks={n_chunks} step={step}");
                // dense reference
                for o in 0..32 {
                    let s = bias[o] + ref_dot(&act, &h1[o * w2..(o + 1) * w2]);
                    let c = (s >> 6).clamp(0, 127) as u32;
                    assert_eq!(got[o], ((c * c) / 127) as u8);
                }
            }
        }
    }

    #[test]
    fn fc1_screlu_epilogue_all_values() {
        let (act, h1_t) = (vec![0u8; 8], vec![0i8; 8 * 32]);
        let check = |bias: Vec<i32>| {
            let mut got = [0u8; 32];
            fc1_v9_screlu(&act, &h1_t, &bias, &mut got);
            for o in 0..32 {
                let c = (bias[o] >> 6).clamp(0, 127) as u32;
                assert_eq!(got[o], ((c * c) / 127) as u8, "bias={}", bias[o]);
            }
        };
        for base in -300i32..=300 {
            check((0..32).map(|o| (base + o) * 64 + (o * 5) % 64).collect());
        }
        for extreme in [i32::MAX, i32::MIN, 1 << 30, -(1 << 30)] {
            check(vec![extreme; 32]);
        }
    }

    #[test]
    fn activations_match_scalar() {
        for len in [0usize, 7, 31, 32, 33, 64, 99, 768] {
            let src: Vec<i16> = (0..len)
                .map(|i| ((i as i32 * 37) % 600 - 300) as i16)
                .collect();
            let (mut v9, mut c127) = (vec![0u8; len], vec![0u8; len]);
            v9_activate_i16(&src, &mut v9);
            clamp_u8_127_i16(&src, &mut c127);
            for (i, &s) in src.iter().enumerate() {
                let x = (s as i32).clamp(0, 255) as u32;
                assert_eq!(v9[i], ((x * x) >> 9) as u8);
                assert_eq!(c127[i], (s as i32).clamp(0, 127) as u8);
            }
        }
    }

    #[test]
    fn pool_clamp_mul_matches_scalar() {
        for n in [0usize, 1, 7, 8, 9, 15, 16, 17, 31, 33, 100] {
            let a: Vec<f32> = (0..n).map(|i| (i as f32 - 10.0) * 0.13).collect();
            let b: Vec<f32> = (0..n).map(|i| (i as f32 * 0.21) - 1.5).collect();
            let mut got = vec![0f32; n];
            pool_clamp_mul(&a, &b, &mut got);
            for i in 0..n {
                assert_eq!(got[i], a[i].clamp(0.0, 1.0) * b[i].clamp(0.0, 1.0));
            }
        }
    }

    #[test]
    fn accumulator_ops() {
        let mut acc = vec![100i16; 73];
        let r: Vec<Vec<i16>> = (0..4i16)
            .map(|k| {
                (0..73i16)
                    .map(|i| i.wrapping_mul(2 * k + 1) - 30 * (k + 1))
                    .collect()
            })
            .collect();
        let mut want = acc.clone();
        add4_i16(&mut acc, &r[0], &r[1], &r[2], &r[3]);
        sub2_add_i16(&mut acc, &r[0], &r[1], &r[2]);
        sub_add_i16(&mut acc, &r[3], &r[0]);
        sub_i16(&mut acc, &r[1]);
        for i in 0..73 {
            want[i] = want[i]
                .wrapping_add(r[0][i])
                .wrapping_add(r[1][i])
                .wrapping_add(r[2][i])
                .wrapping_add(r[3][i])
                .wrapping_add(r[2][i])
                .wrapping_sub(r[0][i])
                .wrapping_sub(r[1][i])
                .wrapping_add(r[0][i])
                .wrapping_sub(r[3][i])
                .wrapping_sub(r[1][i]);
        }
        assert_eq!(acc, want);
    }
}
