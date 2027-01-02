//! Native kernels selected at compile time. Portable builds use scalar code;
//! x86-64-v3 builds (AVX2, optionally FMA) use SIMD. No runtime dispatch.
#[allow(unused_imports)]
use std::mem::MaybeUninit;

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
    use std::mem::MaybeUninit;

    #[repr(align(32))]
    #[allow(dead_code)]
    struct AlignedAct([MaybeUninit<u8>; FC1_MAX_CHUNKS * 4]);

    #[inline(always)]
    pub unsafe fn ld<T>(p: *const T) -> __m256i {
        _mm256_loadu_si256(p.cast())
    }

    /// AVX2 stand-in for VNNI `vpdpbusd`. Exact for u8 inputs <= 127: a pair sum
    /// cannot saturate i16 (worst case 2 * 127 * -128 = -32512).
    #[allow(dead_code)]
    #[inline(always)]
    pub unsafe fn dpbusd(acc: __m256i, a: __m256i, b: __m256i) -> __m256i {
        _mm256_add_epi32(
            acc,
            _mm256_madd_epi16(_mm256_maddubs_epi16(a, b), _mm256_set1_epi16(1)),
        )
    }

    #[allow(dead_code)]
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

    #[allow(dead_code)]
    #[inline]
    pub unsafe fn dot4_u8_i8(a: &[u8], w: [&[i8]; 4]) -> [i32; 4] {
        let n = w.iter().fold(a.len(), |m, s| m.min(s.len()));
        let (ap, p) = (a.as_ptr(), w.map(|s| s.as_ptr()));
        let mut i = 0;
        let mut r = if n >= 32 {
            let mut acc = [_mm256_setzero_si256(); 4];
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
            _mm_add_epi32(_mm256_castsi256_si128(t), _mm256_extracti128_si256(t, 1))
        } else {
            _mm_setzero_si128()
        };
        if i + 16 <= n {
            let x = _mm_loadu_si128(ap.add(i).cast());
            let one = _mm_set1_epi16(1);
            let q0 = _mm_madd_epi16(
                _mm_maddubs_epi16(x, _mm_loadu_si128(p[0].add(i).cast())),
                one,
            );
            let q1 = _mm_madd_epi16(
                _mm_maddubs_epi16(x, _mm_loadu_si128(p[1].add(i).cast())),
                one,
            );
            let q2 = _mm_madd_epi16(
                _mm_maddubs_epi16(x, _mm_loadu_si128(p[2].add(i).cast())),
                one,
            );
            let q3 = _mm_madd_epi16(
                _mm_maddubs_epi16(x, _mm_loadu_si128(p[3].add(i).cast())),
                one,
            );
            r = _mm_add_epi32(
                r,
                _mm_hadd_epi32(_mm_hadd_epi32(q0, q1), _mm_hadd_epi32(q2, q3)),
            );
            i += 16;
        }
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

    #[inline]
    pub unsafe fn dot48_u8_i8(a: &[u8], b: &[i8]) -> i32 {
        let (ap, bp) = (a.as_ptr(), b.as_ptr());
        let ones = _mm256_set1_epi16(1);
        let v256 = _mm256_madd_epi16(_mm256_maddubs_epi16(ld(ap), ld(bp)), ones);
        let mut s = _mm_add_epi32(
            _mm256_castsi256_si128(v256),
            _mm256_extracti128_si256(v256, 1),
        );
        let p = _mm_maddubs_epi16(
            _mm_loadu_si128(ap.add(32).cast()),
            _mm_loadu_si128(bp.add(32).cast()),
        );
        s = _mm_add_epi32(s, _mm_madd_epi16(p, _mm256_castsi256_si128(ones)));
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4e));
        s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xb1));
        _mm_cvtsi128_si32(s)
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

    /// 16 x i16 (already shifted) -> clamp 0..127 -> c*c/127 (still i16, 0..=127).
    #[inline(always)]
    unsafe fn screlu_i16(s: __m256i) -> __m256i {
        let c = _mm256_min_epi16(
            _mm256_max_epi16(s, _mm256_setzero_si256()),
            _mm256_set1_epi16(127),
        );
        let t = _mm256_add_epi16(_mm256_mullo_epi16(c, c), _mm256_set1_epi16(1));
        _mm256_srli_epi16(_mm256_add_epi16(t, _mm256_srli_epi16(t, 7)), 7)
    }

    #[inline(always)]
    unsafe fn fc1_from_nnz(
        act32: *const u32,
        nnz: *const u16,
        len: usize,
        h1_t: &[i8],
        bias: &[i32],
        out: &mut [u8],
    ) {
        let bp = bias.as_ptr();
        let mut acc = [ld(bp), ld(bp.add(8)), ld(bp.add(16)), ld(bp.add(24))];
        let hp = h1_t.as_ptr();
        let ones = _mm256_set1_epi16(1);
        for &i in std::slice::from_raw_parts(nnz, len) {
            let i = i as usize;
            let v = _mm256_set1_epi32(act32.add(i).read_unaligned() as i32);
            let w = hp.add(i * 128);
            acc[0] = _mm256_add_epi32(
                acc[0],
                _mm256_madd_epi16(_mm256_maddubs_epi16(v, ld(w)), ones),
            );
            acc[1] = _mm256_add_epi32(
                acc[1],
                _mm256_madd_epi16(_mm256_maddubs_epi16(v, ld(w.add(32))), ones),
            );
            acc[2] = _mm256_add_epi32(
                acc[2],
                _mm256_madd_epi16(_mm256_maddubs_epi16(v, ld(w.add(64))), ones),
            );
            acc[3] = _mm256_add_epi32(
                acc[3],
                _mm256_madd_epi16(_mm256_maddubs_epi16(v, ld(w.add(96))), ones),
            );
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

    #[inline]
    pub unsafe fn v9_activate_fc1_screlu(
        ints0: &[i16],
        ints1: &[i16],
        h1_t: &[i8],
        bias: &[i32],
        out: &mut [u8],
    ) {
        let mut act_buf = MaybeUninit::<AlignedAct>::uninit();
        let act_ptr = act_buf.as_mut_ptr().cast::<u8>();
        let act32 = act_ptr.cast::<u32>();
        let mut nnz_buf = MaybeUninit::<[u16; FC1_MAX_CHUNKS + 8]>::uninit();
        let nnz = nnz_buf.as_mut_ptr().cast::<u16>();
        let mut len = 0usize;
        let zero = _mm256_setzero_si256();
        let max_v = _mm256_set1_epi16(255);
        let mut dst_chunk = 0usize;

        for src in [ints0, ints1] {
            let sp = src.as_ptr();
            let n = src.len();
            let mut i = 0usize;
            while i + 32 <= n {
                let a_raw = _mm256_loadu_si256(sp.add(i).cast());
                let b_raw = _mm256_loadu_si256(sp.add(i + 16).cast());
                let ac = _mm256_min_epi16(_mm256_max_epi16(a_raw, zero), max_v);
                let bc = _mm256_min_epi16(_mm256_max_epi16(b_raw, zero), max_v);
                let a = _mm256_srli_epi16(_mm256_mullo_epi16(ac, ac), 9);
                let b = _mm256_srli_epi16(_mm256_mullo_epi16(bc, bc), 9);
                let packed = _mm256_permute4x64_epi64(_mm256_packus_epi16(a, b), 0xD8);
                _mm256_store_si256(act_ptr.add(dst_chunk * 4).cast(), packed);

                let z = _mm256_cmpeq_epi32(packed, zero);
                let mask = (!_mm256_movemask_ps(_mm256_castsi256_ps(z)) & 0xFF) as usize;
                let idx = _mm_add_epi16(
                    _mm_loadu_si128(NNZ_LUT[mask].as_ptr().cast()),
                    _mm_set1_epi16(dst_chunk as i16),
                );
                _mm_storeu_si128(nnz.add(len).cast(), idx);
                len += mask.count_ones() as usize;

                i += 32;
                dst_chunk += 8;
            }
        }

        let bp = bias.as_ptr();
        let mut acc = [ld(bp), ld(bp.add(8)), ld(bp.add(16)), ld(bp.add(24))];
        let hp = h1_t.as_ptr();
        let ones = _mm256_set1_epi16(1);
        for &i in std::slice::from_raw_parts(nnz, len) {
            let i = i as usize;
            // Safety: `act_buf` is 32-byte aligned and `i < dst_chunk`.
            let v = _mm256_set1_epi32(*act32.add(i) as i32);
            let w = hp.add(i * 128);
            acc[0] = _mm256_add_epi32(
                acc[0],
                _mm256_madd_epi16(_mm256_maddubs_epi16(v, ld(w)), ones),
            );
            acc[1] = _mm256_add_epi32(
                acc[1],
                _mm256_madd_epi16(_mm256_maddubs_epi16(v, ld(w.add(32))), ones),
            );
            acc[2] = _mm256_add_epi32(
                acc[2],
                _mm256_madd_epi16(_mm256_maddubs_epi16(v, ld(w.add(64))), ones),
            );
            acc[3] = _mm256_add_epi32(
                acc[3],
                _mm256_madd_epi16(_mm256_maddubs_epi16(v, ld(w.add(96))), ones),
            );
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

    #[inline]
    pub unsafe fn v9_fc2_screlu(h1_out: &[u8], h2: &[i8], bias: &[i32], out: &mut [u8]) {
        let x = ld(h1_out.as_ptr());
        let hp = h2.as_ptr();
        let bp = bias.as_ptr();
        let ones = _mm256_set1_epi16(1);
        let dp = |row: usize| -> __m256i {
            _mm256_madd_epi16(_mm256_maddubs_epi16(x, ld(hp.add(row * 32))), ones)
        };
        let hsum4 = |r0: __m256i, r1: __m256i, r2: __m256i, r3: __m256i| -> __m128i {
            let t = _mm256_hadd_epi32(_mm256_hadd_epi32(r0, r1), _mm256_hadd_epi32(r2, r3));
            _mm_add_epi32(_mm256_castsi256_si128(t), _mm256_extracti128_si256(t, 1))
        };
        let s0 = _mm_add_epi32(
            _mm_loadu_si128(bp.cast()),
            hsum4(dp(0), dp(1), dp(2), dp(3)),
        );
        let s1 = _mm_add_epi32(
            _mm_loadu_si128(bp.add(4).cast()),
            hsum4(dp(4), dp(5), dp(6), dp(7)),
        );
        let s2 = _mm_add_epi32(
            _mm_loadu_si128(bp.add(8).cast()),
            hsum4(dp(8), dp(9), dp(10), dp(11)),
        );
        let s3 = _mm_add_epi32(
            _mm_loadu_si128(bp.add(12).cast()),
            hsum4(dp(12), dp(13), dp(14), dp(15)),
        );
        let p01 = _mm_packs_epi32(_mm_srai_epi32(s0, 5), _mm_srai_epi32(s1, 5));
        let p23 = _mm_packs_epi32(_mm_srai_epi32(s2, 5), _mm_srai_epi32(s3, 5));
        let p = _mm256_inserti128_si256(_mm256_castsi128_si256(p01), p23, 1);
        let a = screlu_i16(p);
        let bytes = _mm_packus_epi16(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1));
        _mm_storeu_si128(out.as_mut_ptr().cast(), bytes);
    }

    #[inline]
    pub unsafe fn v10_pairwise_fc1_screlu(
        ints0: &[i16],
        ints1: &[i16],
        h1_t: &[i8],
        bias: &[i32],
        out: &mut [u8],
    ) {
        let half = ints0.len() / 2;
        let mut act_buf = MaybeUninit::<AlignedAct>::uninit();
        let act_ptr = act_buf.as_mut_ptr().cast::<u8>();
        let act32 = act_ptr.cast::<u32>();
        let mut nnz_buf = MaybeUninit::<[u16; FC1_MAX_CHUNKS + 8]>::uninit();
        let nnz = nnz_buf.as_mut_ptr().cast::<u16>();
        let mut len = 0usize;
        let zero = _mm256_setzero_si256();
        let max_v = _mm256_set1_epi16(255);
        let mut dst_chunk = 0usize;

        for src in [ints0, ints1] {
            let sp = src.as_ptr();
            let mut i = 0usize;
            while i + 32 <= half {
                let a0 = _mm256_min_epi16(
                    _mm256_max_epi16(_mm256_loadu_si256(sp.add(i).cast()), zero),
                    max_v,
                );
                let b0 = _mm256_min_epi16(
                    _mm256_max_epi16(_mm256_loadu_si256(sp.add(i + half).cast()), zero),
                    max_v,
                );
                let a1 = _mm256_min_epi16(
                    _mm256_max_epi16(_mm256_loadu_si256(sp.add(i + 16).cast()), zero),
                    max_v,
                );
                let b1 = _mm256_min_epi16(
                    _mm256_max_epi16(_mm256_loadu_si256(sp.add(i + half + 16).cast()), zero),
                    max_v,
                );
                let p0 = _mm256_srli_epi16(_mm256_mullo_epi16(a0, b0), 9);
                let p1 = _mm256_srli_epi16(_mm256_mullo_epi16(a1, b1), 9);
                let packed = _mm256_permute4x64_epi64(_mm256_packus_epi16(p0, p1), 0xD8);
                _mm256_store_si256(act_ptr.add(dst_chunk * 4).cast(), packed);

                let z = _mm256_cmpeq_epi32(packed, zero);
                let mask = (!_mm256_movemask_ps(_mm256_castsi256_ps(z)) & 0xFF) as usize;
                let idx = _mm_add_epi16(
                    _mm_loadu_si128(NNZ_LUT[mask].as_ptr().cast()),
                    _mm_set1_epi16(dst_chunk as i16),
                );
                _mm_storeu_si128(nnz.add(len).cast(), idx);
                len += mask.count_ones() as usize;

                i += 32;
                dst_chunk += 8;
            }
        }

        let bp = bias.as_ptr();
        let mut acc = [ld(bp), ld(bp.add(8))];
        let hp = h1_t.as_ptr();
        for &i in std::slice::from_raw_parts(nnz, len) {
            let i = i as usize;
            let v = _mm256_set1_epi32(*act32.add(i) as i32);
            let w = hp.add(i * 64);
            acc[0] = dpbusd(acc[0], v, ld(w));
            acc[1] = dpbusd(acc[1], v, ld(w.add(32)));
        }

        let s01 = _mm256_packs_epi32(
            _mm256_srai_epi32(acc[0], 6),
            _mm256_srai_epi32(acc[1], 6),
        );
        let a01 = screlu_i16(s01);
        let bytes = _mm_packus_epi16(
            _mm256_castsi256_si128(a01),
            _mm256_extracti128_si256(a01, 1),
        );
        _mm_storeu_si128(out.as_mut_ptr().cast(), _mm_shuffle_epi32(bytes, 0xD8));
    }

    #[inline]
    pub unsafe fn v10_fc2_screlu(h1_out: &[u8], h2: &[i8], bias: &[i32], out: &mut [u8]) {
        let x = _mm256_broadcastsi128_si256(_mm_loadu_si128(h1_out.as_ptr().cast()));
        let hp = h2.as_ptr();
        let bp = bias.as_ptr();
        let ones = _mm256_set1_epi16(1);
        let fix = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        let pair = |row: usize| -> __m256i {
            _mm256_madd_epi16(_mm256_maddubs_epi16(x, ld(hp.add(row * 16))), ones)
        };
        let hsum8 = |k: usize| -> __m256i {
            let a = _mm256_hadd_epi32(pair(k), pair(k + 2));
            let b = _mm256_hadd_epi32(pair(k + 4), pair(k + 6));
            _mm256_permutevar8x32_epi32(_mm256_hadd_epi32(a, b), fix)
        };
        let s0 = _mm256_srai_epi32(_mm256_add_epi32(ld(bp), hsum8(0)), 5);
        let s1 = _mm256_srai_epi32(_mm256_add_epi32(ld(bp.add(8)), hsum8(8)), 5);
        let s2 = _mm256_srai_epi32(_mm256_add_epi32(ld(bp.add(16)), hsum8(16)), 5);
        let s3 = _mm256_srai_epi32(_mm256_add_epi32(ld(bp.add(24)), hsum8(24)), 5);
        let p01 = _mm256_packs_epi32(s0, s1);
        let p23 = _mm256_packs_epi32(s2, s3);
        let packed = _mm256_packus_epi16(screlu_i16(p01), screlu_i16(p23));
        _mm256_storeu_si256(
            out.as_mut_ptr().cast(),
            _mm256_permutevar8x32_epi32(packed, fix),
        );
    }

    #[allow(dead_code)]
    #[inline]
    pub unsafe fn fc1_v9_screlu(act: &[u8], h1_t: &[i8], bias: &[i32], out: &mut [u8]) {
        let n_chunks = act.len() / 4;
        let mut buf = MaybeUninit::<[u16; FC1_MAX_CHUNKS + 8]>::uninit();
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

        fc1_from_nnz(act32, nnz, len, h1_t, bias, out);
    }

    #[allow(dead_code)]
    #[inline(always)]
    pub unsafe fn v9_act(v: __m256i) -> __m256i {
        let c = _mm256_min_epi16(
            _mm256_max_epi16(v, _mm256_setzero_si256()),
            _mm256_set1_epi16(255),
        );
        _mm256_srli_epi16(_mm256_mullo_epi16(c, c), 9)
    }

    /// Maps i16 -> u8 with `f` (vector) / `tail` (scalar remainder).
    #[allow(dead_code)]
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
}

// dot products

/// Input activations are clipped to 0..127, so the i16 pair sums cannot
/// saturate and the result is exact integer math.
#[allow(dead_code)]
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

#[allow(dead_code)]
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

#[inline]
pub fn dot48_u8_i8(a: &[u8], b: &[i8]) -> i32 {
    assert!(a.len() >= 48);
    assert!(b.len() >= 48);
    debug_assert!(a[..48].iter().all(|&v| v <= 127));
    avx2!(
        avx::dot48_u8_i8(a, b),
        a[..48]
            .iter()
            .zip(&b[..48])
            .map(|(&x, &y)| x as i32 * y as i32)
            .sum::<i32>()
    )
}

// FC1 + SCReLU

#[allow(dead_code)]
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

#[allow(dead_code)]
fn v9_activate_fc1_screlu_scalar(
    ints0: &[i16],
    ints1: &[i16],
    h1_t: &[i8],
    bias: &[i32],
    out: &mut [u8],
) {
    let w = ints0.len();
    let mut act = vec![0u8; w + ints1.len()];
    v9_activate_i16(ints0, &mut act[..w]);
    v9_activate_i16(ints1, &mut act[w..]);
    fc1_v9_screlu_scalar(&act, h1_t, bias, out);
}

/// Fused V9 activation + sparse transposed FC1 + SCReLU.
#[inline]
pub fn v9_activate_fc1_screlu(
    ints0: &[i16],
    ints1: &[i16],
    h1_t: &[i8],
    bias: &[i32],
    out: &mut [u8],
) {
    let total = ints0.len() + ints1.len();
    assert_eq!(total % 4, 0);
    assert!(h1_t.len() >= total * 32);
    assert!(bias.len() >= 32);
    assert!(out.len() >= 32);
    avx2!(
        if ints0.len() % 32 == 0 && ints1.len() % 32 == 0 && total / 4 <= FC1_MAX_CHUNKS {
            avx::v9_activate_fc1_screlu(ints0, ints1, h1_t, bias, out)
        } else {
            v9_activate_fc1_screlu_scalar(ints0, ints1, h1_t, bias, out)
        },
        v9_activate_fc1_screlu_scalar(ints0, ints1, h1_t, bias, out)
    )
}

#[inline]
pub fn v9_fc2_screlu(h1_out: &[u8], h2: &[i8], bias: &[i32], out: &mut [u8]) {
    assert!(h1_out.len() >= 32);
    assert!(h2.len() >= 16 * 32);
    assert!(bias.len() >= 16);
    assert!(out.len() >= 16);
    debug_assert!(h1_out[..32].iter().all(|&v| v <= 127));
    avx2!(avx::v9_fc2_screlu(h1_out, h2, bias, out), {
        for output in 0..16 {
            let row = &h2[output * 32..(output + 1) * 32];
            let sum = bias[output] + dot_u8_i8(&h1_out[..32], row);
            let value = (sum >> 5).clamp(0, 127) as u32;
            out[output] = ((value * value) / 127) as u8;
        }
    })
}

#[allow(dead_code)]
fn v10_pairwise_fc1_screlu_scalar(
    ints0: &[i16],
    ints1: &[i16],
    h1_t: &[i8],
    bias: &[i32],
    out: &mut [u8],
) {
    let width = ints0.len();
    let half = width / 2;
    let mut act = vec![0u8; width];
    for (dst, src) in [(0, ints0), (half, ints1)] {
        for i in 0..half {
            let a = (src[i] as i32).clamp(0, 255) as u32;
            let b = (src[i + half] as i32).clamp(0, 255) as u32;
            act[dst + i] = ((a * b) >> 9) as u8;
        }
    }
    let mut sums: [i32; 16] = bias[..16].try_into().unwrap();
    for (c, a) in act.chunks_exact(4).enumerate() {
        if a.iter().all(|&x| x == 0) {
            continue;
        }
        let w = &h1_t[c * 64..(c + 1) * 64];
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

/// Fused V10 pairwise activation + sparse transposed FC1 (width -> 16) + SCReLU.
#[inline]
pub fn v10_pairwise_fc1_screlu(
    ints0: &[i16],
    ints1: &[i16],
    h1_t: &[i8],
    bias: &[i32],
    out: &mut [u8],
) {
    let width = ints0.len();
    assert_eq!(width, ints1.len());
    assert_eq!(width % 4, 0);
    assert!(h1_t.len() >= width * 16);
    assert!(bias.len() >= 16);
    assert!(out.len() >= 16);
    avx2!(
        if width % 64 == 0 && width / 4 <= FC1_MAX_CHUNKS {
            avx::v10_pairwise_fc1_screlu(ints0, ints1, h1_t, bias, out)
        } else {
            v10_pairwise_fc1_screlu_scalar(ints0, ints1, h1_t, bias, out)
        },
        v10_pairwise_fc1_screlu_scalar(ints0, ints1, h1_t, bias, out)
    )
}

#[inline]
pub fn v10_fc2_screlu(h1_out: &[u8], h2: &[i8], bias: &[i32], out: &mut [u8]) {
    assert!(h1_out.len() >= 16);
    assert!(h2.len() >= 32 * 16);
    assert!(bias.len() >= 32);
    assert!(out.len() >= 32);
    debug_assert!(h1_out[..16].iter().all(|&v| v <= 127));
    avx2!(avx::v10_fc2_screlu(h1_out, h2, bias, out), {
        for output in 0..32 {
            let row = &h2[output * 16..(output + 1) * 16];
            let sum = bias[output] + dot_u8_i8(&h1_out[..16], row);
            let value = (sum >> 5).clamp(0, 127) as u32;
            out[output] = ((value * value) / 127) as u8;
        }
    })
}

/// Sparse transposed FC1 + SCReLU for V9 (`h1_t` shape `[act.len() / 4][32][4]`).
#[allow(dead_code)]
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

// i16 -> u8 activations

#[allow(dead_code)]
#[inline(always)]
fn act9(s: i16) -> u8 {
    let x = (s as i32).clamp(0, 255) as u32;
    ((x * x) >> 9) as u8
}

#[allow(dead_code)]
#[inline]
pub fn v9_activate_i16(src: &[i16], dst: &mut [u8]) {
    debug_assert_eq!(src.len(), dst.len());
    avx2!(avx::i16_to_u8(src, dst, |v| avx::v9_act(v), act9), {
        for (d, &s) in dst.iter_mut().zip(src) {
            *d = act9(s);
        }
    })
}

// accumulator add/sub (autovectorized)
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
pub fn sub_add_copy_i16(dst: &mut [i16], src: &[i16], sub: &[i16], add: &[i16]) {
    let n = dst.len();
    let (src, sub, add) = (&src[..n], &sub[..n], &add[..n]);
    for i in 0..n {
        dst[i] = src[i].wrapping_add(add[i]).wrapping_sub(sub[i]);
    }
}

#[inline]
pub fn sub2_add_copy_i16(dst: &mut [i16], src: &[i16], sub1: &[i16], sub2: &[i16], add: &[i16]) {
    let n = dst.len();
    let (src, s1, s2, add) = (&src[..n], &sub1[..n], &sub2[..n], &add[..n]);
    for i in 0..n {
        dst[i] = src[i]
            .wrapping_add(add[i])
            .wrapping_sub(s1[i])
            .wrapping_sub(s2[i]);
    }
}

#[inline]
pub fn sub2_add2_i16(acc: &mut [i16], sub1: &[i16], sub2: &[i16], add1: &[i16], add2: &[i16]) {
    let n = acc.len();
    let (s1, s2, a1, a2) = (&sub1[..n], &sub2[..n], &add1[..n], &add2[..n]);
    for i in 0..n {
        acc[i] = acc[i]
            .wrapping_add(a1[i])
            .wrapping_add(a2[i])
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
pub fn sub4_i16(acc: &mut [i16], r0: &[i16], r1: &[i16], r2: &[i16], r3: &[i16]) {
    let n = acc.len();
    let (r0, r1, r2, r3) = (&r0[..n], &r1[..n], &r2[..n], &r3[..n]);
    for i in 0..n {
        acc[i] = acc[i]
            .wrapping_sub(r0[i])
            .wrapping_sub(r1[i])
            .wrapping_sub(r2[i])
            .wrapping_sub(r3[i]);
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
        assert_eq!(dot48_u8_i8(&a[..48], &b[..48]), ref_dot(&a[..48], &b[..48]));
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
    fn fused_fc1_and_fc2_match_reference() {
        for width in [64usize, 128, 512, 1024] {
            let w2 = width * 2;
            let ints0: Vec<i16> = (0..width)
                .map(|i| ((i as i32 * 53) % 700 - 350) as i16)
                .collect();
            let ints1: Vec<i16> = (0..width)
                .map(|i| ((i as i32 * 97 + 11) % 700 - 350) as i16)
                .collect();
            let h1: Vec<i8> = (0..32 * w2)
                .map(|i| (((i * 17 + 3) % 255) as i32 - 127) as i8)
                .collect();
            let h1_t = transpose_h1(&h1, w2);
            let bias: Vec<i32> = (0..32usize)
                .map(|i| ((i * 7919) % 20001) as i32 - 10000)
                .collect();
            let mut act = vec![0u8; w2];
            v9_activate_i16(&ints0, &mut act[..width]);
            v9_activate_i16(&ints1, &mut act[width..]);
            let (mut got, mut want) = ([0u8; 32], [0u8; 32]);
            v9_activate_fc1_screlu(&ints0, &ints1, &h1_t, &bias, &mut got);
            fc1_v9_screlu(&act, &h1_t, &bias, &mut want);
            assert_eq!(got, want, "width={width}");
        }
        let h1_out: Vec<u8> = (0..32).map(|i| ((i * 29 + 5) % 128) as u8).collect();
        let h2: Vec<i8> = (0..16 * 32)
            .map(|i| (((i * 31 + 7) % 256) as i32 - 128) as i8)
            .collect();
        let h2_bias: Vec<i32> = (0..16).map(|i| i * 333 - 2500).collect();
        let mut got = [0u8; 16];
        v9_fc2_screlu(&h1_out, &h2, &h2_bias, &mut got);
        for o in 0..16 {
            let s = h2_bias[o] + ref_dot(&h1_out, &h2[o * 32..(o + 1) * 32]);
            let v = (s >> 5).clamp(0, 127) as u32;
            assert_eq!(got[o], ((v * v) / 127) as u8, "o={o}");
        }
        for extreme in [i32::MIN, i32::MAX] {
            let mut ext_out = [0u8; 16];
            v9_fc2_screlu(&[0u8; 32], &[0i8; 512], &[extreme; 16], &mut ext_out);
            let v = (extreme >> 5).clamp(0, 127) as u32;
            assert_eq!(ext_out, [((v * v) / 127) as u8; 16]);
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
            let mut v9 = vec![0u8; len];
            v9_activate_i16(&src, &mut v9);
            for (i, &s) in src.iter().enumerate() {
                let x = (s as i32).clamp(0, 255) as u32;
                assert_eq!(v9[i], ((x * x) >> 9) as u8);
            }
        }
    }

    #[test]
    fn v10_pairwise_fc1_and_fc2_match_scalar() {
        for width in [64usize, 128, 512, 768, 1024] {
            let ints0: Vec<i16> = (0..width)
                .map(|i| ((i as i32 * 53) % 700 - 350) as i16)
                .collect();
            let ints1: Vec<i16> = (0..width)
                .map(|i| ((i as i32 * 97 + 11) % 700 - 350) as i16)
                .collect();
            let h1_t: Vec<i8> = (0..16 * width)
                .map(|i| (((i * 19 + 3) % 256) as i32 - 128) as i8)
                .collect();
            let bias: Vec<i32> = (0..16i32).map(|i| i * 7919 - 50000).collect();
            let (mut got, mut want) = ([0u8; 16], [0u8; 16]);
            v10_pairwise_fc1_screlu(&ints0, &ints1, &h1_t, &bias, &mut got);
            v10_pairwise_fc1_screlu_scalar(&ints0, &ints1, &h1_t, &bias, &mut want);
            assert_eq!(got, want, "width={width}");
        }
        let h1_out: Vec<u8> = (0..16).map(|i| ((i * 29 + 5) % 128) as u8).collect();
        let h2: Vec<i8> = (0..32 * 16)
            .map(|i| (((i * 31 + 7) % 256) as i32 - 128) as i8)
            .collect();
        let h2_bias: Vec<i32> = (0..32i32).map(|i| i * 333 - 5000).collect();
        let mut got = [0u8; 32];
        v10_fc2_screlu(&h1_out, &h2, &h2_bias, &mut got);
        for o in 0..32 {
            let s = h2_bias[o] + ref_dot(&h1_out, &h2[o * 16..(o + 1) * 16]);
            let v = (s >> 5).clamp(0, 127) as u32;
            assert_eq!(got[o], ((v * v) / 127) as u8, "o={o}");
        }
        for extreme in [i32::MIN, i32::MAX] {
            let mut ext_out = [0u8; 32];
            v10_fc2_screlu(&[0u8; 16], &[0i8; 512], &[extreme; 32], &mut ext_out);
            let v = (extreme >> 5).clamp(0, 127) as u32;
            assert_eq!(ext_out, [((v * v) / 127) as u8; 32]);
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
        let mut copy = vec![0i16; 73];
        sub_add_copy_i16(&mut copy, &acc, &r[0], &r[1]);
        let prev = copy.clone();
        sub2_add_copy_i16(&mut copy, &prev, &r[2], &r[3], &r[0]);
        for i in 0..73 {
            let e = acc[i]
                .wrapping_add(r[1][i])
                .wrapping_sub(r[0][i])
                .wrapping_add(r[0][i])
                .wrapping_sub(r[2][i])
                .wrapping_sub(r[3][i]);
            assert_eq!(copy[i], e);
        }
        add4_i16(&mut acc, &r[0], &r[1], &r[2], &r[3]);
        sub4_i16(&mut acc, &r[0], &r[1], &r[2], &r[3]);
        sub2_add2_i16(&mut acc, &r[0], &r[1], &r[2], &r[3]);
        sub2_add_i16(&mut acc, &r[0], &r[1], &r[2]);
        sub_add_i16(&mut acc, &r[3], &r[0]);
        sub_i16(&mut acc, &r[1]);
        for i in 0..73 {
            want[i] = want[i]
                .wrapping_add(r[2][i])
                .wrapping_add(r[3][i])
                .wrapping_sub(r[0][i])
                .wrapping_sub(r[1][i])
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
