// AVX-512 IFMA52 dot product, adapted from the attached shift-revision/dot.hpp.
// Each accumulator handles at most 256 products (three 52-bit terms per push).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kernel {
    Scalar,
    Ifma,
}

impl Kernel {
    pub fn select(force_scalar: bool) -> Self {
        #[cfg(target_arch = "x86_64")]
        if !force_scalar
            && std::arch::is_x86_feature_detected!("avx512ifma")
            && std::arch::is_x86_feature_detected!("avx512dq")
        {
            return Self::Ifma;
        }
        Self::Scalar
    }

    pub fn row<const C: u64, const N: usize>(
        self,
        out: &mut [u64; N],
        input: &[u64],
        edges: &[(usize, u64)],
    ) {
        debug_assert!(N > 0 && N <= 48 && edges.len() <= 256);
        #[cfg(target_arch = "x86_64")]
        if self == Self::Ifma {
            // The slice bounds for each SIMD load are checked in the kernel.
            unsafe { x86::row::<C, N>(out, input, edges) };
            return;
        }
        for &(i, coef) in edges {
            for (o, &x) in out.iter_mut().zip(&input[i..i + N]) {
                *o = crate::field::add::<C>(*o, crate::field::mul::<C>(x, coef));
            }
        }
    }

    pub fn dot3<const C: u64>(self, x: &[[u64; 256]; 3], y: &[u64; 256]) -> crate::E {
        #[cfg(target_arch = "x86_64")]
        if self == Self::Ifma {
            return unsafe { x86::dot3::<C, 256>(x, y) };
        }
        crate::E(std::array::from_fn(|i| self.dot::<C>(&x[i], y)))
    }

    pub fn dot_planes<const C: u64>(
        self,
        x: &[[u64; 16]; 3],
        y: &[u64; 16],
        arity: usize,
    ) -> crate::E {
        #[cfg(target_arch = "x86_64")]
        if arity == 16 && self == Self::Ifma {
            return unsafe { x86::dot3::<C, 16>(x, y) };
        }
        crate::E(x.map(|plane| {
            plane[..arity].iter().zip(y).fold(0, |sum, (&a, &b)| {
                crate::field::add::<C>(sum, crate::field::mul::<C>(a, b))
            })
        }))
    }

    pub fn tail_value<const C: u64>(
        self,
        y: &[crate::E; 256],
        planes: &[[u64; 256]; 3],
        z: &[crate::E],
    ) -> crate::E {
        #[cfg(target_arch = "x86_64")]
        if self == Self::Ifma {
            return unsafe { x86::tail_value::<C>(planes, z) };
        }
        crate::scan::direct_eval::<C>(y, z)
    }

    pub fn dot<const C: u64>(self, x: &[u64; 256], y: &[u64; 256]) -> u64 {
        #[cfg(target_arch = "x86_64")]
        if self == Self::Ifma {
            return unsafe { x86::dot::<C>(x, y) };
        }
        x.iter().zip(y).fold(0, |sum, (&a, &b)| {
            crate::field::add::<C>(sum, crate::field::mul::<C>(a, b))
        })
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use crate::{
        E,
        field::{GOLD, add, modulus},
    };
    use std::arch::x86_64::*;
    type V = __m512i;

    #[target_feature(enable = "avx512f,avx512dq,avx512ifma")]
    fn plus<const C: u64>(a: V, b: V) -> V {
        let sum = _mm512_add_epi64(a, b);
        let p = _mm512_set1_epi64(modulus::<C>() as i64);
        let mask = _mm512_cmplt_epu64_mask(sum, a) | _mm512_cmpge_epu64_mask(sum, p);
        _mm512_mask_sub_epi64(sum, mask, sum, p)
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512ifma")]
    fn minus<const C: u64>(a: V, b: V) -> V {
        let d = _mm512_sub_epi64(a, b);
        _mm512_mask_add_epi64(
            d,
            _mm512_cmplt_epu64_mask(a, b),
            d,
            _mm512_set1_epi64(modulus::<C>() as i64),
        )
    }

    #[derive(Clone, Copy)]
    struct LongDot(V, V, V);

    impl LongDot {
        #[target_feature(enable = "avx512f,avx512dq,avx512ifma")]
        fn zero() -> Self {
            let z = _mm512_setzero_si512();
            Self(z, z, z)
        }

        #[target_feature(enable = "avx512f,avx512dq,avx512ifma")]
        fn push(&mut self, a: V, b: V, bh: V) {
            let ah = _mm512_srli_epi64::<52>(a);
            self.0 = _mm512_madd52lo_epu64(self.0, a, b);
            self.1 = _mm512_madd52hi_epu64(self.1, a, b);
            self.1 = _mm512_madd52lo_epu64(self.1, ah, b);
            self.1 = _mm512_madd52lo_epu64(self.1, a, bh);
            self.2 = _mm512_madd52hi_epu64(self.2, ah, b);
            self.2 = _mm512_madd52hi_epu64(self.2, a, bh);
            self.2 = _mm512_madd52lo_epu64(self.2, ah, bh);
        }

        #[target_feature(enable = "avx512f,avx512dq,avx512ifma")]
        fn finish<const C: u64>(self) -> V {
            let mask = _mm512_set1_epi64((1i64 << 52) - 1);
            let b = _mm512_add_epi64(self.1, _mm512_srli_epi64::<52>(self.0));
            let c = _mm512_add_epi64(self.2, _mm512_srli_epi64::<52>(b));
            let lo = _mm512_or_si512(_mm512_and_si512(self.0, mask), _mm512_slli_epi64::<52>(b));
            let hi = _mm512_or_si512(
                _mm512_srli_epi64::<12>(_mm512_and_si512(b, mask)),
                _mm512_slli_epi64::<40>(c),
            );
            let top = _mm512_srli_epi64::<24>(c);
            let p = _mm512_set1_epi64(modulus::<C>() as i64);
            let lo = _mm512_mask_sub_epi64(lo, _mm512_cmpge_epu64_mask(lo, p), lo, p);
            if C == GOLD {
                let h = _mm512_srli_epi64::<32>(hi);
                let l = _mm512_mul_epu32(hi, _mm512_set1_epi64(GOLD as i64));
                minus::<C>(
                    plus::<C>(minus::<C>(lo, h), l),
                    _mm512_slli_epi64::<32>(top),
                )
            } else {
                let k = _mm512_set1_epi64(C as i64);
                let f = _mm512_mullo_epi64(hi, k);
                let carry = _mm512_srli_epi64::<32>(_mm512_add_epi64(
                    _mm512_mul_epu32(_mm512_srli_epi64::<32>(hi), k),
                    _mm512_srli_epi64::<32>(_mm512_mul_epu32(hi, k)),
                ));
                let f = _mm512_mask_sub_epi64(f, _mm512_cmpge_epu64_mask(f, p), f, p);
                plus::<C>(
                    plus::<C>(plus::<C>(lo, f), _mm512_mul_epu32(carry, k)),
                    _mm512_mul_epu32(top, _mm512_set1_epi64((C * C) as i64)),
                )
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512ifma")]
    pub fn row<const C: u64, const N: usize>(
        out: &mut [u64; N],
        input: &[u64],
        edges: &[(usize, u64)],
    ) {
        let mut dots = [LongDot::zero(); 6];
        let full = N / 8;
        let lanes = ((1u16 << (N % 8)) - 1) as u8;
        for &(i, coef) in edges {
            let row = &input[i..i + N];
            let b = _mm512_set1_epi64(coef as i64);
            let bh = _mm512_srli_epi64::<52>(b);
            for (d, chunk) in dots[..full].iter_mut().zip(row.chunks_exact(8)) {
                d.push(unsafe { _mm512_loadu_si512(chunk.as_ptr().cast()) }, b, bh);
            }
            if lanes != 0 {
                let tail = &row[full * 8..];
                let v = unsafe { _mm512_maskz_loadu_epi64(lanes, tail.as_ptr().cast()) };
                dots[full].push(v, b, bh);
            }
        }
        for (d, o) in dots[..full].iter().zip(out.chunks_exact_mut(8)) {
            unsafe { _mm512_storeu_si512(o.as_mut_ptr().cast(), d.finish::<C>()) };
        }
        if lanes != 0 {
            let tail = &mut out[full * 8..];
            unsafe {
                _mm512_mask_storeu_epi64(tail.as_mut_ptr().cast(), lanes, dots[full].finish::<C>())
            };
        }
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512ifma")]
    fn horizontal<const C: u64>(v: V) -> u64 {
        let mut lanes = [0u64; 8];
        unsafe { _mm512_storeu_si512(lanes.as_mut_ptr().cast(), v) };
        lanes.into_iter().fold(0, add::<C>)
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512ifma")]
    pub fn dot<const C: u64>(x: &[u64; 256], y: &[u64; 256]) -> u64 {
        let mut d = LongDot::zero();
        for i in (0..256).step_by(8) {
            let a = unsafe { _mm512_loadu_si512(x.as_ptr().add(i).cast()) };
            let b = unsafe { _mm512_loadu_si512(y.as_ptr().add(i).cast()) };
            d.push(a, b, _mm512_srli_epi64::<52>(b));
        }
        horizontal::<C>(d.finish::<C>())
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512ifma")]
    pub fn dot3<const C: u64, const N: usize>(x: &[[u64; N]; 3], y: &[u64; N]) -> E {
        let mut dots = [LongDot::zero(); 3];
        for i in (0..N).step_by(8) {
            let b = unsafe { _mm512_loadu_si512(y.as_ptr().add(i).cast()) };
            let bh = _mm512_srli_epi64::<52>(b);
            for (d, lane) in dots.iter_mut().zip(x) {
                let a = unsafe { _mm512_loadu_si512(lane.as_ptr().add(i).cast()) };
                d.push(a, b, bh);
            }
        }
        E(dots.map(|d| horizontal::<C>(d.finish::<C>())))
    }
    #[target_feature(enable = "avx512f,avx512dq,avx512ifma")]
    fn mul<const C: u64>(a: V, b: V) -> V {
        let mut d = LongDot::zero();
        d.push(a, b, _mm512_srli_epi64::<52>(b));
        d.finish::<C>()
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512ifma")]
    fn product<const C: u64>(a: [V; 3], b: [V; 3]) -> [V; 3] {
        let c0 = mul::<C>(a[0], b[0]);
        let c1 = plus::<C>(mul::<C>(a[0], b[1]), mul::<C>(a[1], b[0]));
        let c2 = plus::<C>(
            plus::<C>(mul::<C>(a[0], b[2]), mul::<C>(a[1], b[1])),
            mul::<C>(a[2], b[0]),
        );
        let c3 = plus::<C>(mul::<C>(a[1], b[2]), mul::<C>(a[2], b[1]));
        let c4 = mul::<C>(a[2], b[2]);
        if C == GOLD {
            let seven = |a| {
                let twice = plus::<C>(a, a);
                plus::<C>(plus::<C>(plus::<C>(twice, twice), twice), a)
            };
            [plus::<C>(c0, seven(c3)), plus::<C>(c1, seven(c4)), c2]
        } else {
            [
                plus::<C>(c0, c3),
                plus::<C>(plus::<C>(c1, c3), c4),
                plus::<C>(c2, c4),
            ]
        }
    }

    #[target_feature(enable = "avx512f,avx512dq,avx512ifma")]
    pub fn tail_value<const C: u64>(planes: &[[u64; 256]; 3], z: &[E]) -> E {
        let mut work = *planes;
        let mut n = 128;
        for a in &z[..5] {
            let a = a.0.map(|a| _mm512_set1_epi64(a as i64));
            for j in (0..n).step_by(8) {
                let l = work
                    .each_ref()
                    .map(|v| unsafe { _mm512_loadu_si512(v.as_ptr().add(j).cast()) });
                let r = work
                    .each_ref()
                    .map(|v| unsafe { _mm512_loadu_si512(v.as_ptr().add(j + n).cast()) });
                let d = product::<C>(std::array::from_fn(|i| minus::<C>(r[i], l[i])), a);
                for i in 0..3 {
                    unsafe {
                        _mm512_storeu_si512(
                            work[i].as_mut_ptr().add(j).cast(),
                            plus::<C>(d[i], l[i]),
                        )
                    };
                }
            }
            n /= 2;
        }
        let mut small: [E; 8] = std::array::from_fn(|i| E(std::array::from_fn(|c| work[c][i])));
        for &a in &z[5..] {
            for i in 0..n {
                small[i] = small[i].at::<C>(small[i + n], a);
            }
            n /= 2;
        }
        small[0]
    }
}
