//! Independent, unkeyed, single-chunk BLAKE3 messages, one message per lane.
//! The Merkle leaf and node prefixes are part of each message.
use crate::merkle::Digest;

pub fn available() -> bool {
    #[cfg(target_arch = "x86_64")]
    return std::arch::is_x86_feature_detected!("avx512f");
    #[cfg(not(target_arch = "x86_64"))]
    false
}

pub const LANES: usize = 16;
pub const MIN_BATCH: usize = 4;

pub fn hash<const N: usize>(messages: &[[u8; N]], out: &mut [Digest], simd: bool) {
    assert_eq!(messages.len(), out.len());
    for (m, o) in messages.chunks(LANES).zip(out.chunks_mut(LANES)) {
        #[cfg(target_arch = "x86_64")]
        if simd && m.len() >= MIN_BATCH {
            // Callers select SIMD only after the runtime feature check.
            unsafe { x86::batch(m, o) };
            continue;
        }
        for (input, dst) in m.iter().zip(o) {
            *dst = *blake3::hash(input).as_bytes();
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::arch::x86_64::*;

    type V = __m512i;
    const IV: [u32; 8] = [
        0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A, 0x510E527F, 0x9B05688C, 0x1F83D9AB,
        0x5BE0CD19,
    ];

    #[target_feature(enable = "avx512f")]
    #[inline]
    fn g(s: &mut [V; 16], a: usize, b: usize, c: usize, d: usize, x: V, y: V) {
        s[a] = _mm512_add_epi32(_mm512_add_epi32(s[a], s[b]), x);
        s[d] = _mm512_ror_epi32::<16>(_mm512_xor_si512(s[d], s[a]));
        s[c] = _mm512_add_epi32(s[c], s[d]);
        s[b] = _mm512_ror_epi32::<12>(_mm512_xor_si512(s[b], s[c]));
        s[a] = _mm512_add_epi32(_mm512_add_epi32(s[a], s[b]), y);
        s[d] = _mm512_ror_epi32::<8>(_mm512_xor_si512(s[d], s[a]));
        s[c] = _mm512_add_epi32(s[c], s[d]);
        s[b] = _mm512_ror_epi32::<7>(_mm512_xor_si512(s[b], s[c]));
    }

    #[target_feature(enable = "avx512f")]
    #[inline]
    fn compress(cv: [V; 8], m: [V; 16], bytes: usize, flags: i32) -> [V; 8] {
        let iv = IV.map(|x| _mm512_set1_epi32(x as i32));
        let z = _mm512_setzero_si512();
        let mut s = [
            cv[0],
            cv[1],
            cv[2],
            cv[3],
            cv[4],
            cv[5],
            cv[6],
            cv[7],
            iv[0],
            iv[1],
            iv[2],
            iv[3],
            z,
            z,
            _mm512_set1_epi32(bytes as i32),
            _mm512_set1_epi32(flags),
        ];
        macro_rules! round {
            ($a:literal,$b:literal,$c:literal,$d:literal,$e:literal,$f:literal,$g:literal,$h:literal,
             $i:literal,$j:literal,$k:literal,$l:literal,$n:literal,$o:literal,$p:literal,$q:literal) => {{
                g(&mut s, 0, 4, 8, 12, m[$a], m[$b]);
                g(&mut s, 1, 5, 9, 13, m[$c], m[$d]);
                g(&mut s, 2, 6, 10, 14, m[$e], m[$f]);
                g(&mut s, 3, 7, 11, 15, m[$g], m[$h]);
                g(&mut s, 0, 5, 10, 15, m[$i], m[$j]);
                g(&mut s, 1, 6, 11, 12, m[$k], m[$l]);
                g(&mut s, 2, 7, 8, 13, m[$n], m[$o]);
                g(&mut s, 3, 4, 9, 14, m[$p], m[$q]);
            }};
        }
        round!(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        round!(2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8);
        round!(3, 4, 10, 12, 13, 2, 7, 14, 6, 5, 9, 0, 11, 15, 8, 1);
        round!(10, 7, 12, 9, 14, 3, 13, 15, 4, 0, 11, 2, 5, 8, 1, 6);
        round!(12, 13, 9, 11, 15, 10, 14, 8, 7, 2, 5, 3, 0, 1, 6, 4);
        round!(9, 14, 11, 5, 8, 12, 15, 1, 13, 3, 0, 10, 2, 6, 4, 7);
        round!(11, 15, 5, 0, 1, 9, 8, 6, 14, 10, 2, 12, 3, 4, 7, 13);
        std::array::from_fn(|j| _mm512_xor_si512(s[j], s[j + 8]))
    }

    #[target_feature(enable = "avx512f")]
    pub(super) fn batch<const N: usize>(m: &[[u8; N]], out: &mut [[u8; 32]]) {
        assert!(N > 0 && N <= 1024 && N.is_multiple_of(4));
        let offsets: [i32; 16] = std::array::from_fn(|i| (i * N) as i32);
        let scatter: [i32; 16] = std::array::from_fn(|i| (i * 32) as i32);
        let mask = ((1u32 << m.len()) - 1) as u16;
        let offsets = unsafe { _mm512_loadu_si512(offsets.as_ptr().cast()) };
        let scatter = unsafe { _mm512_loadu_si512(scatter.as_ptr().cast()) };
        let mut cv = IV.map(|x| _mm512_set1_epi32(x as i32));
        let zero = _mm512_setzero_si512();
        for offset in (0..N).step_by(64) {
            let len = (N - offset).min(64);
            let words = std::array::from_fn(|j| {
                if j * 4 >= len {
                    return zero;
                }
                // Only active lanes and whole, in-bounds words are read.
                let ptr = unsafe { m.as_ptr().cast::<u8>().add(offset + j * 4) };
                if mask == u16::MAX {
                    unsafe { _mm512_i32gather_epi32::<1>(offsets, ptr.cast()) }
                } else {
                    unsafe { _mm512_mask_i32gather_epi32::<1>(zero, mask, offsets, ptr.cast()) }
                }
            });
            // CHUNK_START=1. The last compression emits the root XOF block
            // at counter zero, with CHUNK_END|ROOT=10 and the exact byte count.
            let flags = i32::from(offset == 0) | if offset + len == N { 10 } else { 0 };
            cv = compress(cv, words, len, flags);
        }
        for (j, v) in cv.into_iter().enumerate() {
            let ptr = unsafe { out.as_mut_ptr().cast::<u8>().add(j * 4) };
            unsafe { _mm512_mask_i32scatter_epi32::<1>(ptr.cast(), mask, scatter, v) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn matches_blake3<const N: usize>() {
        for count in [1, 3, 4, 7, 8, 15, 16, 17, 34] {
            let m: Vec<[u8; N]> = (0..count)
                .map(|i| {
                    let mut row = [0; N];
                    blake3::Hasher::new()
                        .update(&[i as u8])
                        .finalize_xof()
                        .fill(&mut row);
                    row
                })
                .collect();
            let mut out = vec![[0; 32]; count];
            hash(&m, &mut out, available());
            assert_eq!(
                out,
                m.iter()
                    .map(|m| *blake3::hash(m).as_bytes())
                    .collect::<Vec<_>>()
            );
        }
    }
    #[test]
    fn independent_messages() {
        matches_blake3::<84>();
        matches_blake3::<116>();
        matches_blake3::<148>();
        matches_blake3::<404>();
    }
}
