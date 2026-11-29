//! Native kernels selected at compile time. Portable binaries use scalar code;
//! x86-64-v3 builds use AVX2/FMA. No unsafe dispatch on unsupported CPUs.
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
    target_arch = "x86_64",
    target_feature = "avx2",
    target_feature = "fma"
))]
#[inline]
unsafe fn dot_avx(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = a.len().min(b.len());
    let mut i = 0;
    let mut v0 = _mm256_setzero_ps();
    let mut v1 = v0;
    while i + 16 <= n {
        v0 = _mm256_fmadd_ps(
            _mm256_loadu_ps(a.as_ptr().add(i)),
            _mm256_loadu_ps(b.as_ptr().add(i)),
            v0,
        );
        v1 = _mm256_fmadd_ps(
            _mm256_loadu_ps(a.as_ptr().add(i + 8)),
            _mm256_loadu_ps(b.as_ptr().add(i + 8)),
            v1,
        );
        i += 16;
    }
    let mut lanes = [0f32; 8];
    _mm256_storeu_ps(lanes.as_mut_ptr(), _mm256_add_ps(v0, v1));
    let mut s = lanes.iter().sum::<f32>();
    while i < n {
        s += a[i] * b[i];
        i += 1;
    }
    s
}
/// Input activations are clipped to 0..127. Pair sums cannot saturate i16
/// (worst negative 2 * 127 * -128 = -32512), hence this is exact integer math.
#[inline]
pub fn dot_u8_i8(a: &[u8], b: &[i8]) -> i32 {
    debug_assert_eq!(a.len(), b.len());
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
    let mut i = 0;
    let mut acc = _mm256_setzero_si256();
    let ones = _mm256_set1_epi16(1);
    while i + 32 <= n {
        let x = _mm256_loadu_si256(a.as_ptr().add(i).cast());
        let y = _mm256_loadu_si256(b.as_ptr().add(i).cast());
        let p = _mm256_maddubs_epi16(x, y);
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p, ones));
        i += 32;
    }
    let mut lanes = [0i32; 8];
    _mm256_storeu_si256(lanes.as_mut_ptr().cast(), acc);
    let mut sum = lanes.iter().sum::<i32>();
    while i < n {
        sum += a[i] as i32 * b[i] as i32;
        i += 1;
    }
    sum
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
}
