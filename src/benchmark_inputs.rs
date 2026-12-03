// Reproducible nonzero benchmark inputs. Benchmark RNG is separate from Setup.
pub fn message(j: usize, seed: u64, p: u64) -> u64 {
    let mut x = (j as u64 + seed.rotate_left(17)).wrapping_add(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    1 + ((x ^ (x >> 31)) % (p - 1))
}

pub fn point(bits: u8, seed: u64, p: u64) -> Vec<[u64; 3]> {
    let mut h = blake3::Hasher::new();
    h.update(b"HyperShift/sample-point/v1")
        .update(&seed.to_le_bytes());
    h.update(&p.to_le_bytes()).update(&[bits]);
    let mut reader = h.finalize_xof();
    let mut coefficient = || loop {
        let mut word = [0; 8];
        reader.fill(&mut word);
        let x = u64::from_le_bytes(word);
        if x < p {
            break x;
        }
    };
    (0..bits)
        .map(|_| std::array::from_fn(|_| coefficient()))
        .collect()
}
