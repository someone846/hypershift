use crate::{
    E, Params,
    field::{Xof, extension},
    params::{hash_domain, prefix},
};
use blake3::Hasher;

pub const ROOT: u8 = 16;
pub const BIND_POINTS: u8 = 17;
pub const BIND_ANSWERS: u8 = 18;
pub const STATEMENT: u8 = 19;
pub const INITIAL_BATCH: u8 = 20;
pub const FOLD_POINTS: u8 = 21;
pub const FOLD_ANSWERS: u8 = 22;
pub const FOLD_CHALLENGE: u8 = 23;
pub const FOLD_BATCH: u8 = 24;
pub const TAIL: u8 = 25;
pub const NONCE: u8 = 26;
pub const QUERIES: u8 = 27;
pub const QUERY_BATCH: u8 = 28;

pub struct Transcript<const C: u64>(Hasher);

impl<const C: u64> Transcript<C> {
    pub fn new(pp: &Params<C>) -> Self {
        let mut h = hash_domain::<C>(6);
        h.update(&[pp.profile.bits, pp.profile.pow]);
        h.update(&pp.seed);
        Self(h)
    }

    fn header(tag: u8, i: usize, n: usize) -> [u8; 10] {
        let mut head = [0; 10];
        head[..2].copy_from_slice(&[tag, i as u8]);
        head[2..].copy_from_slice(&(n as u64).to_le_bytes());
        head
    }

    pub fn bytes(&mut self, tag: u8, i: usize, data: &[u8]) {
        self.0
            .update(&Self::header(tag, i, data.len()))
            .update(data);
    }

    pub fn elems(&mut self, tag: u8, i: usize, data: &[E]) {
        self.0.update(&Self::header(tag, i, data.len() * 24));
        for block in data.chunks(16) {
            let mut bytes = [0; 384];
            for (j, e) in block.iter().enumerate() {
                for (k, x) in e.0.iter().enumerate() {
                    bytes[24 * j + 8 * k..24 * j + 8 * k + 8].copy_from_slice(&x.to_le_bytes());
                }
            }
            self.0.update(&bytes[..24 * block.len()]);
        }
    }

    // Absorb a challenge request marker. Its response is determined by the
    // entire prefix, and subsequent prefixes retain the marker.
    fn challenge(&mut self, tag: u8, i: usize, count: usize) -> Xof {
        self.bytes(tag, i, &(count as u64).to_le_bytes());
        Xof::new(self.0.finalize_xof())
    }

    pub fn draw(&mut self, tag: u8, i: usize, count: usize) -> Vec<E> {
        let mut xof = self.challenge(tag, i, count);
        (0..count).map(|_| extension::<C>(&mut xof)).collect()
    }

    pub fn query(&mut self, i: usize, count: usize, n: usize) -> Vec<usize> {
        let mut xof = self.challenge(QUERIES, i, count);
        (0..count).map(|_| xof.word() as usize & (n - 1)).collect()
    }

    pub fn pow(&self, i: usize) -> Pow {
        let mut bytes = [0; 60];
        bytes[..19].copy_from_slice(&prefix::<C>(7));
        bytes[19] = i as u8;
        bytes[20..52].copy_from_slice(self.0.finalize().as_bytes());
        Pow(bytes)
    }
}

pub struct Pow([u8; 60]);

impl Pow {
    pub fn valid(&self, nonce: u64, bits: u8) -> bool {
        let mut bytes = self.0;
        bytes[52..].copy_from_slice(&nonce.to_le_bytes());
        let hash = blake3::hash(&bytes);
        u32::from_be_bytes(hash.as_bytes()[..4].try_into().unwrap()).leading_zeros() >= bits as u32
    }
    pub fn search(&self, bits: u8) -> u64 {
        (0..=u64::MAX)
            .find(|&k| self.valid(k, bits))
            .expect("nonce space exhausted")
    }
}
