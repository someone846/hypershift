use crate::{
    Commitment, E, Params, Profile, Result,
    field::modulus,
    merkle::{Digest, Paths, decode_leaf},
};
use std::{fs, io, path::Path};

pub struct Reader<'a>(pub &'a [u8]);

impl<'a> Reader<'a> {
    pub fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let (a, b) = self.0.split_at_checked(n).ok_or("truncated input")?;
        self.0 = b;
        Ok(a)
    }
    pub fn elem<const C: u64>(&mut self) -> Result<E> {
        let a = self.take(24)?;
        let v = E(std::array::from_fn(|i| {
            u64::from_le_bytes(a[8 * i..8 * i + 8].try_into().unwrap())
        }));
        if !v.canonical::<C>() {
            return Err("noncanonical extension element");
        }
        Ok(v)
    }
    pub fn elems<const C: u64, const N: usize>(&mut self) -> Result<[E; N]> {
        let mut es = [E::ZERO; N];
        for a in &mut es {
            *a = self.elem::<C>()?;
        }
        Ok(es)
    }
    pub fn digest(&mut self) -> Result<Digest> {
        Ok(self.take(32)?.try_into().unwrap())
    }
    pub fn nonce(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    pub fn paths<const C: u64>(
        &mut self,
        words: usize,
        unique: usize,
        count: usize,
    ) -> Result<Paths> {
        let width = words * 8;
        let leaves = (0..unique)
            .map(|_| decode_leaf::<C>(self.take(width)?))
            .collect::<Result<_>>()?;
        let nodes = (0..count).map(|_| self.digest()).collect::<Result<_>>()?;
        Ok(Paths { leaves, nodes })
    }
    pub fn finish(self) -> Result<()> {
        if self.0.is_empty() {
            Ok(())
        } else {
            Err("trailing bytes")
        }
    }
}

pub fn elems(out: &mut Vec<u8>, es: &[E]) {
    for e in es {
        for a in e.0 {
            out.extend(a.to_le_bytes());
        }
    }
}
pub fn paths(out: &mut Vec<u8>, width: usize, paths: &Paths) {
    for leaf in &paths.leaves {
        for &a in &leaf[..width] {
            out.extend(a.to_le_bytes());
        }
    }
    for node in &paths.nodes {
        out.extend(node);
    }
}

pub fn commitment(c: &Commitment) -> Vec<u8> {
    let mut out = c.root.to_vec();
    elems(&mut out, &c.binding);
    out
}
pub fn decode_commitment<const C: u64>(bytes: &[u8]) -> Result<Commitment> {
    let mut r = Reader(bytes);
    let c = Commitment {
        root: r.digest()?,
        binding: r.elems::<C, 2>()?,
    };
    r.finish()?;
    Ok(c)
}

pub struct Instance<const C: u64> {
    pub pp: Params<C>,
    pub commitment: Commitment,
    pub point: Vec<E>,
    pub value: E,
    pub proof: Vec<u8>,
}
pub fn write_instance<const C: u64>(
    path: &Path,
    pp: &Params<C>,
    c: &Commitment,
    point: &[E],
    value: E,
    proof: &[u8],
) -> io::Result<()> {
    let mut out = b"HSIFT001".to_vec();
    out.extend(modulus::<C>().to_le_bytes());
    out.extend([pp.profile.bits, pp.profile.pow]);
    out.extend(pp.seed);
    out.extend(commitment(c));
    elems(&mut out, point);
    elems(&mut out, &[value]);
    out.extend(proof);
    fs::write(path, out)
}
pub fn read_instance<const C: u64>(data: &[u8]) -> Result<Instance<C>> {
    let mut r = Reader(data);
    if r.take(8)? != b"HSIFT001" || r.nonce()? != modulus::<C>() {
        return Err("wrong container version or domain");
    }
    let profile = r.take(2)?;
    let seed = r.take(32)?.try_into().unwrap();
    let pp = Params::<C>::setup(
        Profile {
            bits: profile[0],
            pow: profile[1],
        },
        seed,
    )?;
    let commitment = decode_commitment::<C>(r.take(80)?)?;
    let point = (0..pp.profile.bits)
        .map(|_| r.elem::<C>())
        .collect::<Result<_>>()?;
    let value = r.elem::<C>()?;
    Ok(Instance {
        pp,
        commitment,
        point,
        value,
        proof: r.0.to_vec(),
    })
}
