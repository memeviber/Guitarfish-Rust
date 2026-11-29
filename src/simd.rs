//! Native kernels selected at compile time. Portable binaries use scalar code;
//! x86-64-v3 builds use AVX2/FMA. No unsafe dispatch on unsupported CPUs.
#[cfg(test)]
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    ))]
    {
        return unsafe { dot_avx(a, b) };
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    )))]
    {
        a.iter().zip(b).map(|(&x, &y)| x * y).sum()
    }
}
#[cfg(all(
    test,
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "fma"
))]
#[inline]
unsafe fn dot_avx(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len().min(b.len());
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut i = 0;
    let mut v0 = _mm256_setzero_ps();
    let mut v1 = v0;
    while i + 16 <= n {
        v0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), v0);
        v1 = _mm256_fmadd_ps(
            _mm256_loadu_ps(ap.add(i + 8)),
            _mm256_loadu_ps(bp.add(i + 8)),
            v1,
        );
        i += 16;
    }
    if i + 8 <= n {
        v0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), v0);
        i += 8;
    }
    let sum256 = _mm256_add_ps(v0, v1);
    let hi = _mm256_extractf128_ps(sum256, 1);
    let lo = _mm256_castps256_ps128(sum256);
    let sum128 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(sum128);
    let sums = _mm_add_ps(sum128, shuf);
    let sums = _mm_add_ss(sums, _mm_movehl_ps(sums, sums));
    let mut s = _mm_cvtss_f32(sums);
    while i < n {
        s += *ap.add(i) * *bp.add(i);
        i += 1;
    }
    s
}
#[inline]
pub fn dot4_f32(a: &[f32], w0: &[f32], w1: &[f32], w2: &[f32], w3: &[f32]) -> [f32; 4] {
    debug_assert_eq!(a.len(), w0.len());
    debug_assert_eq!(a.len(), w1.len());
    debug_assert_eq!(a.len(), w2.len());
    debug_assert_eq!(a.len(), w3.len());
    #[cfg(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    ))]
    {
        return unsafe { dot4_avx(a, w0, w1, w2, w3) };
    }
    #[cfg(not(all(
        target_arch = "x86_64",
        target_feature = "avx2",
        target_feature = "fma"
    )))]
    {
        let mut out = [0f32; 4];
        for i in 0..a.len() {
            let x = a[i];
            out[0] += x * w0[i];
            out[1] += x * w1[i];
            out[2] += x * w2[i];
            out[3] += x * w3[i];
        }
        out
    }
}
#[cfg(all(
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "fma"
))]
#[inline]
unsafe fn dot4_avx(a: &[f32], w0: &[f32], w1: &[f32], w2: &[f32], w3: &[f32]) -> [f32; 4] {
    use std::arch::x86_64::*;
    let n = a
        .len()
        .min(w0.len())
        .min(w1.len())
        .min(w2.len())
        .min(w3.len());
    let ap = a.as_ptr();
    let p0 = w0.as_ptr();
    let p1 = w1.as_ptr();
    let p2 = w2.as_ptr();
    let p3 = w3.as_ptr();
    let mut i = 0;
    let mut v0 = _mm256_setzero_ps();
    let mut v1 = v0;
    let mut v2 = v0;
    let mut v3 = v0;
    while i + 8 <= n {
        let x = _mm256_loadu_ps(ap.add(i));
        v0 = _mm256_fmadd_ps(x, _mm256_loadu_ps(p0.add(i)), v0);
        v1 = _mm256_fmadd_ps(x, _mm256_loadu_ps(p1.add(i)), v1);
        v2 = _mm256_fmadd_ps(x, _mm256_loadu_ps(p2.add(i)), v2);
        v3 = _mm256_fmadd_ps(x, _mm256_loadu_ps(p3.add(i)), v3);
        i += 8;
    }
    let t0 = _mm256_hadd_ps(v0, v1);
    let t1 = _mm256_hadd_ps(v2, v3);
    let t2 = _mm256_hadd_ps(t0, t1);
    let sum128 = _mm_add_ps(_mm256_castps256_ps128(t2), _mm256_extractf128_ps(t2, 1));
    let mut out = [0f32; 4];
    _mm_storeu_ps(out.as_mut_ptr(), sum128);
    while i < n {
        let x = *ap.add(i);
        out[0] += x * *p0.add(i);
        out[1] += x * *p1.add(i);
        out[2] += x * *p2.add(i);
        out[3] += x * *p3.add(i);
        i += 1;
    }
    out
}
/// Input activations are clipped to 0..127. Pair sums cannot saturate i16
/// (worst negative 2 * 127 * -128 = -32512), hence this is exact integer math.
#[inline]
pub fn dot_u8_i8(a: &[u8], b: &[i8]) -> i32 {
    debug_assert_eq!(a.len(), b.len());
    debug_assert!(a.iter().all(|&v| v <= 127));
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        return unsafe { dot_int_avx(a, b) };
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    {
        a.iter().zip(b).map(|(&x, &y)| x as i32 * y as i32).sum()
    }
}
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline]
unsafe fn dot_int_avx(a: &[u8], b: &[i8]) -> i32 {
    use std::arch::x86_64::*;
    let n = a.len().min(b.len());
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut i = 0;
    let mut acc0 = _mm256_setzero_si256();
    let mut acc1 = acc0;
    let ones = _mm256_set1_epi16(1);
    while i + 64 <= n {
        let p0 = _mm256_maddubs_epi16(
            _mm256_loadu_si256(ap.add(i).cast()),
            _mm256_loadu_si256(bp.add(i).cast()),
        );
        let p1 = _mm256_maddubs_epi16(
            _mm256_loadu_si256(ap.add(i + 32).cast()),
            _mm256_loadu_si256(bp.add(i + 32).cast()),
        );
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(p0, ones));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(p1, ones));
        i += 64;
    }
    if i + 32 <= n {
        let p = _mm256_maddubs_epi16(
            _mm256_loadu_si256(ap.add(i).cast()),
            _mm256_loadu_si256(bp.add(i).cast()),
        );
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(p, ones));
        i += 32;
    }
    let sum256 = _mm256_add_epi32(acc0, acc1);
    let hi = _mm256_extracti128_si256(sum256, 1);
    let lo = _mm256_castsi256_si128(sum256);
    let mut sum128 = _mm_add_epi32(lo, hi);
    if i + 16 <= n {
        let p16 = _mm_maddubs_epi16(
            _mm_loadu_si128(ap.add(i).cast()),
            _mm_loadu_si128(bp.add(i).cast()),
        );
        let ones128 = _mm256_castsi256_si128(ones);
        sum128 = _mm_add_epi32(sum128, _mm_madd_epi16(p16, ones128));
        i += 16;
    }
    let sum64 = _mm_add_epi32(sum128, _mm_shuffle_epi32(sum128, 0x4e));
    let sum32 = _mm_add_epi32(sum64, _mm_shuffle_epi32(sum64, 0xb1));
    let mut sum = _mm_cvtsi128_si32(sum32);
    while i < n {
        sum += *ap.add(i) as i32 * *bp.add(i) as i32;
        i += 1;
    }
    sum
}
#[inline]
pub fn dot4_u8_i8(a: &[u8], w0: &[i8], w1: &[i8], w2: &[i8], w3: &[i8]) -> [i32; 4] {
    debug_assert_eq!(a.len(), w0.len());
    debug_assert_eq!(a.len(), w1.len());
    debug_assert_eq!(a.len(), w2.len());
    debug_assert_eq!(a.len(), w3.len());
    debug_assert!(a.iter().all(|&v| v <= 127));
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        return unsafe { dot4_int_avx(a, w0, w1, w2, w3) };
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    {
        let mut out = [0i32; 4];
        for i in 0..a.len() {
            let x = a[i] as i32;
            out[0] += x * w0[i] as i32;
            out[1] += x * w1[i] as i32;
            out[2] += x * w2[i] as i32;
            out[3] += x * w3[i] as i32;
        }
        out
    }
}
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline]
unsafe fn dot4_int_avx(a: &[u8], w0: &[i8], w1: &[i8], w2: &[i8], w3: &[i8]) -> [i32; 4] {
    use std::arch::x86_64::*;
    let n = a
        .len()
        .min(w0.len())
        .min(w1.len())
        .min(w2.len())
        .min(w3.len());
    let ap = a.as_ptr();
    let p0 = w0.as_ptr();
    let p1 = w1.as_ptr();
    let p2 = w2.as_ptr();
    let p3 = w3.as_ptr();
    let mut i = 0;
    let mut acc0 = _mm256_setzero_si256();
    let mut acc1 = acc0;
    let mut acc2 = acc0;
    let mut acc3 = acc0;
    let ones = _mm256_set1_epi16(1);
    while i + 32 <= n {
        let x = _mm256_loadu_si256(ap.add(i).cast());
        let m0 = _mm256_maddubs_epi16(x, _mm256_loadu_si256(p0.add(i).cast()));
        let m1 = _mm256_maddubs_epi16(x, _mm256_loadu_si256(p1.add(i).cast()));
        let m2 = _mm256_maddubs_epi16(x, _mm256_loadu_si256(p2.add(i).cast()));
        let m3 = _mm256_maddubs_epi16(x, _mm256_loadu_si256(p3.add(i).cast()));
        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(m0, ones));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(m1, ones));
        acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(m2, ones));
        acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(m3, ones));
        i += 32;
    }
    let t0 = _mm256_hadd_epi32(acc0, acc1);
    let t1 = _mm256_hadd_epi32(acc2, acc3);
    let t2 = _mm256_hadd_epi32(t0, t1);
    let sum128 = _mm_add_epi32(_mm256_castsi256_si128(t2), _mm256_extracti128_si256(t2, 1));
    let mut out = [0i32; 4];
    _mm_storeu_si128(out.as_mut_ptr().cast(), sum128);
    while i < n {
        let x = *ap.add(i) as i32;
        out[0] += x * *p0.add(i) as i32;
        out[1] += x * *p1.add(i) as i32;
        out[2] += x * *p2.add(i) as i32;
        out[3] += x * *p3.add(i) as i32;
        i += 1;
    }
    out
}
#[inline]
pub fn v9_activate(src: &[i32], dst: &mut [u8]) {
    debug_assert_eq!(src.len(), dst.len());
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        v9_activate_avx(src, dst);
        return;
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    {
        for (d, &s) in dst.iter_mut().zip(src) {
            let x = s.clamp(0, 255) as u32;
            *d = ((x * x) >> 9) as u8;
        }
    }
}
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline]
unsafe fn v9_activate_avx(src: &[i32], dst: &mut [u8]) {
    use std::arch::x86_64::*;
    let n = src.len().min(dst.len());
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut i = 0;
    let max255 = _mm256_set1_epi16(255);
    let perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    while i + 32 <= n {
        let p01 = _mm256_packus_epi32(
            _mm256_loadu_si256(sp.add(i).cast()),
            _mm256_loadu_si256(sp.add(i + 8).cast()),
        );
        let p23 = _mm256_packus_epi32(
            _mm256_loadu_si256(sp.add(i + 16).cast()),
            _mm256_loadu_si256(sp.add(i + 24).cast()),
        );
        let c01 = _mm256_min_epu16(p01, max255);
        let c23 = _mm256_min_epu16(p23, max255);
        let s01 = _mm256_srli_epi16(_mm256_mullo_epi16(c01, c01), 9);
        let s23 = _mm256_srli_epi16(_mm256_mullo_epi16(c23, c23), 9);
        let packed = _mm256_packus_epi16(s01, s23);
        _mm256_storeu_si256(dp.add(i).cast(), _mm256_permutevar8x32_epi32(packed, perm));
        i += 32;
    }
    while i < n {
        let x = (*sp.add(i)).clamp(0, 255) as u32;
        *dp.add(i) = ((x * x) >> 9) as u8;
        i += 1;
    }
}
#[inline]
pub fn clamp_u8_127(src: &[i32], dst: &mut [u8]) {
    debug_assert_eq!(src.len(), dst.len());
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        clamp_u8_127_avx(src, dst);
        return;
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    {
        for (d, &s) in dst.iter_mut().zip(src) {
            *d = s.clamp(0, 127) as u8;
        }
    }
}
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline]
unsafe fn clamp_u8_127_avx(src: &[i32], dst: &mut [u8]) {
    use std::arch::x86_64::*;
    let n = src.len().min(dst.len());
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let mut i = 0;
    let max127 = _mm256_set1_epi16(127);
    let perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    while i + 32 <= n {
        let p01 = _mm256_min_epu16(
            _mm256_packus_epi32(
                _mm256_loadu_si256(sp.add(i).cast()),
                _mm256_loadu_si256(sp.add(i + 8).cast()),
            ),
            max127,
        );
        let p23 = _mm256_min_epu16(
            _mm256_packus_epi32(
                _mm256_loadu_si256(sp.add(i + 16).cast()),
                _mm256_loadu_si256(sp.add(i + 24).cast()),
            ),
            max127,
        );
        let packed = _mm256_packus_epi16(p01, p23);
        _mm256_storeu_si256(dp.add(i).cast(), _mm256_permutevar8x32_epi32(packed, perm));
        i += 32;
    }
    while i < n {
        *dp.add(i) = (*sp.add(i)).clamp(0, 127) as u8;
        i += 1;
    }
}
#[inline]
pub fn pool_clamp_mul(a: &[f32], b: &[f32], dst: &mut [f32]) {
    debug_assert_eq!(a.len(), b.len());
    debug_assert_eq!(a.len(), dst.len());
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        pool_clamp_mul_avx(a, b, dst);
        return;
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    {
        for i in 0..a.len().min(b.len()).min(dst.len()) {
            dst[i] = a[i].clamp(0.0, 1.0) * b[i].clamp(0.0, 1.0);
        }
    }
}
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline]
unsafe fn pool_clamp_mul_avx(a: &[f32], b: &[f32], dst: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = a.len().min(b.len()).min(dst.len());
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let dp = dst.as_mut_ptr();
    let zero = _mm256_setzero_ps();
    let one = _mm256_set1_ps(1.0);
    let mut i = 0;
    while i + 8 <= n {
        let va = _mm256_min_ps(one, _mm256_max_ps(zero, _mm256_loadu_ps(ap.add(i))));
        let vb = _mm256_min_ps(one, _mm256_max_ps(zero, _mm256_loadu_ps(bp.add(i))));
        _mm256_storeu_ps(dp.add(i), _mm256_mul_ps(va, vb));
        i += 8;
    }
    while i < n {
        *dp.add(i) = (*ap.add(i)).clamp(0.0, 1.0) * (*bp.add(i)).clamp(0.0, 1.0);
        i += 1;
    }
}
#[inline]
pub fn init_i16_to_i32(dst: &mut [i32], src: &[i16]) {
    debug_assert_eq!(dst.len(), src.len());
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        init_i16_to_i32_avx(dst, src);
        return;
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    {
        for (d, &s) in dst.iter_mut().zip(src) {
            *d = s as i32;
        }
    }
}
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline]
unsafe fn init_i16_to_i32_avx(dst: &mut [i32], src: &[i16]) {
    use std::arch::x86_64::*;
    let n = dst.len().min(src.len());
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    let mut i = 0;
    while i + 16 <= n {
        let v0 = _mm256_cvtepi16_epi32(_mm_loadu_si128(sp.add(i).cast()));
        let v1 = _mm256_cvtepi16_epi32(_mm_loadu_si128(sp.add(i + 8).cast()));
        _mm256_storeu_si256(dp.add(i).cast(), v0);
        _mm256_storeu_si256(dp.add(i + 8).cast(), v1);
        i += 16;
    }
    while i < n {
        *dp.add(i) = *sp.add(i) as i32;
        i += 1;
    }
}
#[inline]
pub fn add_i16_to_i32(acc: &mut [i32], row: &[i16]) {
    debug_assert_eq!(acc.len(), row.len());
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        add_i16_to_i32_avx(acc, row);
        return;
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    {
        for (a, &w) in acc.iter_mut().zip(row) {
            *a += w as i32;
        }
    }
}
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline]
unsafe fn add_i16_to_i32_avx(acc: &mut [i32], row: &[i16]) {
    use std::arch::x86_64::*;
    let n = acc.len().min(row.len());
    let ap = acc.as_mut_ptr();
    let rp = row.as_ptr();
    let mut i = 0;
    while i + 16 <= n {
        let w0 = _mm256_cvtepi16_epi32(_mm_loadu_si128(rp.add(i).cast()));
        let w1 = _mm256_cvtepi16_epi32(_mm_loadu_si128(rp.add(i + 8).cast()));
        let a0 = _mm256_loadu_si256(ap.add(i).cast());
        let a1 = _mm256_loadu_si256(ap.add(i + 8).cast());
        _mm256_storeu_si256(ap.add(i).cast(), _mm256_add_epi32(a0, w0));
        _mm256_storeu_si256(ap.add(i + 8).cast(), _mm256_add_epi32(a1, w1));
        i += 16;
    }
    while i < n {
        *ap.add(i) += *rp.add(i) as i32;
        i += 1;
    }
}
#[inline]
pub fn sub_i16_to_i32(acc: &mut [i32], row: &[i16]) {
    debug_assert_eq!(acc.len(), row.len());
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        sub_i16_to_i32_avx(acc, row);
        return;
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    {
        for (a, &w) in acc.iter_mut().zip(row) {
            *a -= w as i32;
        }
    }
}
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline]
unsafe fn sub_i16_to_i32_avx(acc: &mut [i32], row: &[i16]) {
    use std::arch::x86_64::*;
    let n = acc.len().min(row.len());
    let ap = acc.as_mut_ptr();
    let rp = row.as_ptr();
    let mut i = 0;
    while i + 16 <= n {
        let w0 = _mm256_cvtepi16_epi32(_mm_loadu_si128(rp.add(i).cast()));
        let w1 = _mm256_cvtepi16_epi32(_mm_loadu_si128(rp.add(i + 8).cast()));
        let a0 = _mm256_loadu_si256(ap.add(i).cast());
        let a1 = _mm256_loadu_si256(ap.add(i + 8).cast());
        _mm256_storeu_si256(ap.add(i).cast(), _mm256_sub_epi32(a0, w0));
        _mm256_storeu_si256(ap.add(i + 8).cast(), _mm256_sub_epi32(a1, w1));
        i += 16;
    }
    while i < n {
        *ap.add(i) -= *rp.add(i) as i32;
        i += 1;
    }
}
#[inline]
pub fn sub_add_i16_to_i32(acc: &mut [i32], sub: &[i16], add: &[i16]) {
    debug_assert_eq!(acc.len(), sub.len());
    debug_assert_eq!(acc.len(), add.len());
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        sub_add_i16_to_i32_avx(acc, sub, add);
        return;
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    {
        for i in 0..acc.len().min(sub.len()).min(add.len()) {
            acc[i] += add[i] as i32 - sub[i] as i32;
        }
    }
}
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline]
unsafe fn sub_add_i16_to_i32_avx(acc: &mut [i32], sub: &[i16], add: &[i16]) {
    use std::arch::x86_64::*;
    let n = acc.len().min(sub.len()).min(add.len());
    let ap = acc.as_mut_ptr();
    let sp = sub.as_ptr();
    let rp = add.as_ptr();
    let mut i = 0;
    while i + 16 <= n {
        let a0 = _mm256_loadu_si256(ap.add(i).cast());
        let a1 = _mm256_loadu_si256(ap.add(i + 8).cast());
        let s0 = _mm256_cvtepi16_epi32(_mm_loadu_si128(sp.add(i).cast()));
        let s1 = _mm256_cvtepi16_epi32(_mm_loadu_si128(sp.add(i + 8).cast()));
        let r0 = _mm256_cvtepi16_epi32(_mm_loadu_si128(rp.add(i).cast()));
        let r1 = _mm256_cvtepi16_epi32(_mm_loadu_si128(rp.add(i + 8).cast()));
        _mm256_storeu_si256(
            ap.add(i).cast(),
            _mm256_sub_epi32(_mm256_add_epi32(a0, r0), s0),
        );
        _mm256_storeu_si256(
            ap.add(i + 8).cast(),
            _mm256_sub_epi32(_mm256_add_epi32(a1, r1), s1),
        );
        i += 16;
    }
    while i < n {
        *ap.add(i) += *rp.add(i) as i32 - *sp.add(i) as i32;
        i += 1;
    }
}
#[inline]
pub fn sub2_add_i16_to_i32(acc: &mut [i32], sub1: &[i16], sub2: &[i16], add: &[i16]) {
    debug_assert_eq!(acc.len(), sub1.len());
    debug_assert_eq!(acc.len(), sub2.len());
    debug_assert_eq!(acc.len(), add.len());
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        sub2_add_i16_to_i32_avx(acc, sub1, sub2, add);
        return;
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    {
        for i in 0..acc.len().min(sub1.len()).min(sub2.len()).min(add.len()) {
            acc[i] += add[i] as i32 - sub1[i] as i32 - sub2[i] as i32;
        }
    }
}
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline]
unsafe fn sub2_add_i16_to_i32_avx(acc: &mut [i32], sub1: &[i16], sub2: &[i16], add: &[i16]) {
    use std::arch::x86_64::*;
    let n = acc.len().min(sub1.len()).min(sub2.len()).min(add.len());
    let ap = acc.as_mut_ptr();
    let s1p = sub1.as_ptr();
    let s2p = sub2.as_ptr();
    let rp = add.as_ptr();
    let mut i = 0;
    while i + 16 <= n {
        let a0 = _mm256_loadu_si256(ap.add(i).cast());
        let a1 = _mm256_loadu_si256(ap.add(i + 8).cast());
        let r0 = _mm256_cvtepi16_epi32(_mm_loadu_si128(rp.add(i).cast()));
        let r1 = _mm256_cvtepi16_epi32(_mm_loadu_si128(rp.add(i + 8).cast()));
        let u0 = _mm256_cvtepi16_epi32(_mm_loadu_si128(s1p.add(i).cast()));
        let u1 = _mm256_cvtepi16_epi32(_mm_loadu_si128(s1p.add(i + 8).cast()));
        let v0 = _mm256_cvtepi16_epi32(_mm_loadu_si128(s2p.add(i).cast()));
        let v1 = _mm256_cvtepi16_epi32(_mm_loadu_si128(s2p.add(i + 8).cast()));
        let d0 = _mm256_sub_epi32(_mm256_add_epi32(a0, r0), _mm256_add_epi32(u0, v0));
        let d1 = _mm256_sub_epi32(_mm256_add_epi32(a1, r1), _mm256_add_epi32(u1, v1));
        _mm256_storeu_si256(ap.add(i).cast(), d0);
        _mm256_storeu_si256(ap.add(i + 8).cast(), d1);
        i += 16;
    }
    while i < n {
        *ap.add(i) += *rp.add(i) as i32 - *s1p.add(i) as i32 - *s2p.add(i) as i32;
        i += 1;
    }
}
#[inline]
pub fn add4_i16_to_i32(acc: &mut [i32], r0: &[i16], r1: &[i16], r2: &[i16], r3: &[i16]) {
    debug_assert_eq!(acc.len(), r0.len());
    debug_assert_eq!(acc.len(), r1.len());
    debug_assert_eq!(acc.len(), r2.len());
    debug_assert_eq!(acc.len(), r3.len());
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        add4_i16_to_i32_avx(acc, r0, r1, r2, r3);
        return;
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    {
        for i in 0..acc
            .len()
            .min(r0.len())
            .min(r1.len())
            .min(r2.len())
            .min(r3.len())
        {
            acc[i] += r0[i] as i32 + r1[i] as i32 + r2[i] as i32 + r3[i] as i32;
        }
    }
}
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline]
unsafe fn add4_i16_to_i32_avx(acc: &mut [i32], r0: &[i16], r1: &[i16], r2: &[i16], r3: &[i16]) {
    use std::arch::x86_64::*;
    let n = acc
        .len()
        .min(r0.len())
        .min(r1.len())
        .min(r2.len())
        .min(r3.len());
    let ap = acc.as_mut_ptr();
    let p0 = r0.as_ptr();
    let p1 = r1.as_ptr();
    let p2 = r2.as_ptr();
    let p3 = r3.as_ptr();
    let mut i = 0;
    while i + 16 <= n {
        let a0 = _mm256_loadu_si256(ap.add(i).cast());
        let a1 = _mm256_loadu_si256(ap.add(i + 8).cast());
        let s01_lo = _mm256_add_epi32(
            _mm256_cvtepi16_epi32(_mm_loadu_si128(p0.add(i).cast())),
            _mm256_cvtepi16_epi32(_mm_loadu_si128(p1.add(i).cast())),
        );
        let s23_lo = _mm256_add_epi32(
            _mm256_cvtepi16_epi32(_mm_loadu_si128(p2.add(i).cast())),
            _mm256_cvtepi16_epi32(_mm_loadu_si128(p3.add(i).cast())),
        );
        let s01_hi = _mm256_add_epi32(
            _mm256_cvtepi16_epi32(_mm_loadu_si128(p0.add(i + 8).cast())),
            _mm256_cvtepi16_epi32(_mm_loadu_si128(p1.add(i + 8).cast())),
        );
        let s23_hi = _mm256_add_epi32(
            _mm256_cvtepi16_epi32(_mm_loadu_si128(p2.add(i + 8).cast())),
            _mm256_cvtepi16_epi32(_mm_loadu_si128(p3.add(i + 8).cast())),
        );
        _mm256_storeu_si256(
            ap.add(i).cast(),
            _mm256_add_epi32(a0, _mm256_add_epi32(s01_lo, s23_lo)),
        );
        _mm256_storeu_si256(
            ap.add(i + 8).cast(),
            _mm256_add_epi32(a1, _mm256_add_epi32(s01_hi, s23_hi)),
        );
        i += 16;
    }
    while i < n {
        *ap.add(i) += *p0.add(i) as i32 + *p1.add(i) as i32 + *p2.add(i) as i32 + *p3.add(i) as i32;
        i += 1;
    }
}
#[inline]
pub fn add_f32(acc: &mut [f32], row: &[f32]) {
    debug_assert_eq!(acc.len(), row.len());
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        add_f32_avx(acc, row);
        return;
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    {
        for (a, &w) in acc.iter_mut().zip(row) {
            *a += w;
        }
    }
}
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline]
unsafe fn add_f32_avx(acc: &mut [f32], row: &[f32]) {
    use std::arch::x86_64::*;
    let n = acc.len().min(row.len());
    let ap = acc.as_mut_ptr();
    let rp = row.as_ptr();
    let mut i = 0;
    while i + 16 <= n {
        let a0 = _mm256_loadu_ps(ap.add(i));
        let a1 = _mm256_loadu_ps(ap.add(i + 8));
        _mm256_storeu_ps(ap.add(i), _mm256_add_ps(a0, _mm256_loadu_ps(rp.add(i))));
        _mm256_storeu_ps(
            ap.add(i + 8),
            _mm256_add_ps(a1, _mm256_loadu_ps(rp.add(i + 8))),
        );
        i += 16;
    }
    while i < n {
        *ap.add(i) += *rp.add(i);
        i += 1;
    }
}
#[inline]
pub fn sub_f32(acc: &mut [f32], row: &[f32]) {
    debug_assert_eq!(acc.len(), row.len());
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    unsafe {
        sub_f32_avx(acc, row);
        return;
    }
    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx2")))]
    {
        for (a, &w) in acc.iter_mut().zip(row) {
            *a -= w;
        }
    }
}
#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
#[inline]
unsafe fn sub_f32_avx(acc: &mut [f32], row: &[f32]) {
    use std::arch::x86_64::*;
    let n = acc.len().min(row.len());
    let ap = acc.as_mut_ptr();
    let rp = row.as_ptr();
    let mut i = 0;
    while i + 16 <= n {
        let a0 = _mm256_loadu_ps(ap.add(i));
        let a1 = _mm256_loadu_ps(ap.add(i + 8));
        _mm256_storeu_ps(ap.add(i), _mm256_sub_ps(a0, _mm256_loadu_ps(rp.add(i))));
        _mm256_storeu_ps(
            ap.add(i + 8),
            _mm256_sub_ps(a1, _mm256_loadu_ps(rp.add(i + 8))),
        );
        i += 16;
    }
    while i < n {
        *ap.add(i) -= *rp.add(i);
        i += 1;
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn int_dot_exact() {
        let a: Vec<u8> = (0..519).map(|i| (i % 128) as u8).collect();
        let b: Vec<i8> = (0..519).map(|i| (i % 256 - 128) as i8).collect();
        assert_eq!(
            dot_u8_i8(&a, &b),
            a.iter()
                .zip(&b)
                .map(|(&x, &y)| x as i32 * y as i32)
                .sum::<i32>()
        );
    }
    #[test]
    fn float_dot_tolerance() {
        let a: Vec<f32> = (0..1027).map(|i| (i as f32 * 0.07).sin()).collect();
        let b: Vec<f32> = (0..1027).map(|i| (i as f32 * 0.03).cos()).collect();
        let r = a
            .iter()
            .zip(&b)
            .map(|(&x, &y)| x as f64 * y as f64)
            .sum::<f64>();
        assert!((dot_f32(&a, &b) as f64 - r).abs() < 0.001);
    }
    #[test]
    fn simd_kernels_match_scalar() {
        for len in [0usize, 7, 8, 15, 16, 24, 31, 32, 48, 63, 64, 99, 128] {
            let src_i32: Vec<i32> = (0..len).map(|i| (i as i32 * 37) - 300).collect();
            let mut got_v9 = vec![0u8; len];
            v9_activate(&src_i32, &mut got_v9);
            for (i, &s) in src_i32.iter().enumerate() {
                let x = s.clamp(0, 255) as u32;
                assert_eq!(got_v9[i], ((x * x) >> 9) as u8);
            }

            let mut got_127 = vec![0u8; len];
            clamp_u8_127(&src_i32, &mut got_127);
            for (i, &s) in src_i32.iter().enumerate() {
                assert_eq!(got_127[i], s.clamp(0, 127) as u8);
            }

            let w: Vec<[i8; 128]> = (0..4)
                .map(|r| {
                    let mut row = [0i8; 128];
                    for c in 0..len {
                        row[c] = ((c * (r + 3) * 17) % 256 - 128) as i8;
                    }
                    row
                })
                .collect();
            let d4 = dot4_u8_i8(
                &got_v9,
                &w[0][..len],
                &w[1][..len],
                &w[2][..len],
                &w[3][..len],
            );
            for r in 0..4 {
                assert_eq!(d4[r], dot_u8_i8(&got_v9, &w[r][..len]));
            }
        }
        let mut acc = vec![100i32; 73];
        let mut expected = acc.clone();
        let r0: Vec<i16> = (0..73).map(|i| i as i16 - 30).collect();
        let r1: Vec<i16> = (0..73).map(|i| (i as i16 * 3) - 80).collect();
        let r2: Vec<i16> = (0..73).map(|i| 40 - i as i16).collect();
        let r3: Vec<i16> = (0..73).map(|i| (i as i16 * 5) - 100).collect();
        add4_i16_to_i32(&mut acc, &r0, &r1, &r2, &r3);
        sub2_add_i16_to_i32(&mut acc, &r0, &r1, &r2);
        sub_add_i16_to_i32(&mut acc, &r3, &r0);
        for i in 0..73 {
            expected[i] += r0[i] as i32 + r1[i] as i32 + r2[i] as i32 + r3[i] as i32;
            expected[i] += r2[i] as i32 - r0[i] as i32 - r1[i] as i32;
            expected[i] += r0[i] as i32 - r3[i] as i32;
        }
        assert_eq!(acc, expected);
    }
}
