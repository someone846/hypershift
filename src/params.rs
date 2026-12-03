use crate::{Result, field::*};
use blake3::Hasher;

pub const ID: &[u8; 17] = b"HyperShift/PCS/v1";
pub const SEED: [u8; 32] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    26, 27, 28, 29, 30, 31,
];

pub fn prefix<const C: u64>(tag: u8) -> [u8; 19] {
    let mut out = [0; 19];
    out[..17].copy_from_slice(ID);
    out[17..].copy_from_slice(&[if C == P64 { 1 } else { 2 }, tag]);
    out
}

pub fn hash_domain<const C: u64>(tag: u8) -> Hasher {
    let mut h = Hasher::new();
    h.update(&prefix::<C>(tag));
    h
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Profile {
    pub bits: u8,
    pub pow: u8,
}

impl Profile {
    pub fn rounds(self) -> usize {
        (self.bits as usize - 8).div_ceil(4)
    }
    pub fn folds_through(self, layer: usize) -> usize {
        (4 * (layer + 1)).min(self.bits as usize - 8)
    }
    pub fn fold_range(self, layer: usize) -> std::ops::Range<usize> {
        4 * layer..self.folds_through(layer)
    }
    pub fn arity(self, layer: usize) -> usize {
        1 << self.fold_range(layer).len()
    }
    pub fn leaf_words(self, layer: usize) -> usize {
        self.arity(layer) * if layer == 0 { 1 } else { 3 }
    }
    pub fn native(self, layer: usize) -> usize {
        1 << (self.bits as usize + 1 - self.folds_through(layer))
    }
    pub fn factor(self, layer: usize) -> usize {
        [1, 16, 128, 512, 1024][layer]
    }
    pub fn degree(self, layer: usize) -> usize {
        [0, 12, 12, 16, 16][layer]
    }
    pub fn leaves(self, layer: usize) -> usize {
        self.native(layer) * self.factor(layer)
    }
    pub fn queries(self, layer: usize) -> usize {
        let first = if self.bits == 26 { 184 } else { 180 };
        [first, 39, 25, 19, 17][layer]
    }
}

pub type Edges = [(usize, u64); 16];
pub struct Params<const C: u64> {
    pub(crate) profile: Profile,
    pub(crate) seed: [u8; 32],
    pub(crate) r: Vec<[u64; 256]>,
    pub(crate) rt: Vec<[u64; 256]>,
    pub(crate) h: [[u64; 16]; 16],
    hinv: [[u64; 16]; 16],
    hinv4: [[u64; 16]; 16],
}

impl<const C: u64> Params<C> {
    pub fn setup(profile: Profile, seed: [u8; 32]) -> Result<Self> {
        if ![P64, GOLD].contains(&C)
            || !(12..=28).contains(&profile.bits)
            || !profile.bits.is_multiple_of(2)
            || profile.pow > 24
        {
            return Err("unsupported profile");
        }
        if !irreducible::<C>() {
            return Err("reducible extension modulus");
        }
        let h = std::array::from_fn(|a| {
            std::array::from_fn(|b| pow::<C>((a + b + 1) as u64, modulus::<C>() - 2))
        });
        let hinv = Self::invert(h, 16)?;
        let hinv4 = if profile.bits % 4 == 2 {
            Self::invert(h, 4)?
        } else {
            hinv
        };
        let r: Vec<[u64; 256]> = (0..256)
            .map(|j| {
                let mut xof = Self::derive(&seed, 1, 0, j);
                std::array::from_fn(|_| sample::<C>(&mut xof, false))
            })
            .collect();
        let rt = (0..256).map(|a| std::array::from_fn(|j| r[j][a])).collect();
        Ok(Self {
            profile,
            seed,
            r,
            rt,
            h,
            hinv,
            hinv4,
        })
    }

    fn invert(h: [[u64; 16]; 16], n: usize) -> Result<[[u64; 16]; 16]> {
        let mut matrix = h;
        let mut inverse = std::array::from_fn(|a| std::array::from_fn(|b| u64::from(a == b)));
        for k in 0..n {
            let pivot = (k..n)
                .find(|&j| matrix[j][k] != 0)
                .ok_or("singular Cauchy matrix")?;
            matrix.swap(k, pivot);
            inverse.swap(k, pivot);
            let inv = pow::<C>(matrix[k][k], modulus::<C>() - 2);
            for j in 0..n {
                matrix[k][j] = mul::<C>(matrix[k][j], inv);
                inverse[k][j] = mul::<C>(inverse[k][j], inv);
            }
            for i in (0..n).filter(|&i| i != k) {
                let factor = matrix[i][k];
                for j in 0..n {
                    matrix[i][j] = sub::<C>(matrix[i][j], mul::<C>(matrix[k][j], factor));
                    inverse[i][j] = sub::<C>(inverse[i][j], mul::<C>(inverse[k][j], factor));
                }
            }
        }
        Ok(inverse)
    }

    pub(crate) fn inverse_mixing(&self, arity: usize) -> &[[u64; 16]; 16] {
        if arity == 4 { &self.hinv4 } else { &self.hinv }
    }

    pub fn profile(&self) -> Profile {
        self.profile
    }

    fn derive(seed: &[u8; 32], tag: u8, layer: usize, row: usize) -> Xof {
        let mut bytes = [0; 60];
        bytes[..19].copy_from_slice(&prefix::<C>(tag));
        bytes[19..51].copy_from_slice(seed);
        bytes[51] = layer as u8;
        bytes[52..].copy_from_slice(&(row as u64).to_le_bytes());
        let mut h = Hasher::new();
        h.update(&bytes);
        Xof::new(h.finalize_xof())
    }

    pub(crate) fn diagonals(&self, layer: usize, row: usize) -> [u64; 16] {
        let mut xof = Self::derive(&self.seed, 2, layer, row);
        std::array::from_fn(|a| {
            if a == 0 {
                1
            } else {
                sample::<C>(&mut xof, true)
            }
        })
    }

    pub(crate) fn edges(&self, layer: usize, parity_row: usize) -> Edges {
        let mut xof = Self::derive(&self.seed, 3, layer, parity_row);
        let mask = self.profile.native(layer) - 1;
        let mut edges = [(0, 0); 16];
        for edge in &mut edges[..self.profile.degree(layer)] {
            *edge = (xof.word() as usize & mask, sample::<C>(&mut xof, false));
        }
        edges
    }
}
