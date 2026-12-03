use crate::{
    E,
    field::{eq_table, sub},
};
use rayon::prelude::*;

pub enum Message {
    Base(Vec<u64>),
    Ext(Vec<E>),
}

impl Message {
    pub fn get(&self, j: usize) -> E {
        match self {
            Self::Base(v) => E::base(v[j]),
            Self::Ext(v) => v[j],
        }
    }
    pub fn len(&self) -> usize {
        match self {
            Self::Base(v) => v.len(),
            Self::Ext(v) => v.len(),
        }
    }
    pub fn bytes(&self) -> usize {
        match self {
            Self::Base(v) => v.capacity() * 8,
            Self::Ext(v) => v.capacity() * 24,
        }
    }
    pub fn fold<const C: u64>(&self, alpha: E) -> Self {
        let n = self.len() / 2;
        let out = match self {
            Self::Base(v) => (0..n)
                .into_par_iter()
                .map(|j| E::base(v[j]).add::<C>(alpha.scale::<C>(sub::<C>(v[j + n], v[j]))))
                .collect(),
            Self::Ext(v) => (0..n)
                .into_par_iter()
                .map(|j| v[j].at::<C>(v[j + n], alpha))
                .collect(),
        };
        Self::Ext(out)
    }
}

pub struct Tensor {
    pub lo: Vec<E>,
    pub hi: Vec<E>,
}

impl Tensor {
    pub fn new<const C: u64>(z: &[E]) -> Self {
        let k = z.len() / 2;
        Self {
            lo: eq_table::<C>(&z[z.len() - k..]),
            hi: eq_table::<C>(&z[..z.len() - k]),
        }
    }

    pub fn eval<const C: u64>(&self, msg: &Message) -> E {
        let cols = self.lo.len();
        (0..self.hi.len())
            .into_par_iter()
            .map(|r| {
                let mut sum = E::ZERO;
                for (j, &w) in self.lo.iter().enumerate() {
                    let product = match msg {
                        Message::Base(v) => w.scale::<C>(v[r * cols + j]),
                        Message::Ext(v) => w.mul::<C>(v[r * cols + j]),
                    };
                    sum = sum.add::<C>(product);
                }
                sum.mul::<C>(self.hi[r])
            })
            .reduce(|| E::ZERO, E::add::<C>)
    }
}

// Add tensor-product equality weights in row/column order. Only O(sqrt(N))
// auxiliary weights per point are generated. The dense carried W is measured.
pub fn add_points<const C: u64>(w: &mut [E], points: &[Vec<E>], scales: &[E]) {
    let ts: Vec<_> = points
        .iter()
        .zip(scales)
        .map(|(z, &s)| {
            let mut t = Tensor::new::<C>(z);
            for a in &mut t.hi {
                *a = a.mul::<C>(s);
            }
            t
        })
        .collect();
    let cols = ts[0].lo.len();
    w.par_chunks_mut(cols).enumerate().for_each(|(r, w)| {
        for t in &ts {
            let s = t.hi[r];
            for (a, &b) in w.iter_mut().zip(&t.lo) {
                *a = a.add::<C>(s.mul::<C>(b));
            }
        }
    });
}

pub fn fold_weights<const C: u64>(w: &mut Vec<E>, alpha: E, scale: E) {
    let n = w.len() / 2;
    let (lo, hi) = w.split_at_mut(n);
    let a = E::ONE.sub::<C>(alpha).mul::<C>(scale);
    let b = alpha.mul::<C>(scale);
    lo.par_iter_mut().zip(hi.par_iter()).for_each(|(l, &r)| {
        *l = l.mul::<C>(a).add::<C>(r.mul::<C>(b));
    });
    w.truncate(n);
    // Avoid a long-lived large backing allocation across the shrinking rounds.
    w.shrink_to_fit();
}

#[derive(Clone, Copy)]
pub struct Scan {
    pub a: [E; 4],
    pub b: [E; 4],
    pub h0: E,
    pub h2: E,
}

impl Scan {
    fn zero() -> Self {
        Self {
            a: [E::ZERO; 4],
            b: [E::ZERO; 4],
            h0: E::ZERO,
            h2: E::ZERO,
        }
    }
    fn add<const C: u64>(self, rhs: Self) -> Self {
        Self {
            a: std::array::from_fn(|i| self.a[i].add::<C>(rhs.a[i])),
            b: std::array::from_fn(|i| self.b[i].add::<C>(rhs.b[i])),
            h0: self.h0.add::<C>(rhs.h0),
            h2: self.h2.add::<C>(rhs.h2),
        }
    }
}

pub fn scan<const C: u64>(msg: &Message, w: &[E], z: &[Vec<E>], fused: bool) -> Scan {
    let ts: Vec<_> = z.iter().map(|p| Tensor::new::<C>(p)).collect();
    let cols = ts[0].lo.len();
    let n = w.len() / 2;
    let rows = n / cols;
    let run = |fp_from: usize, fp_to: usize, polynomial: bool| {
        (0..rows)
            .into_par_iter()
            .map(|r| {
                let mut out = Scan::zero();
                for k in 0..cols {
                    let j = r * cols + k;
                    let a = msg.get(j);
                    let b = msg.get(j + n);
                    let base = matches!(msg, Message::Base(_));
                    for i in fp_from..fp_to {
                        let t = ts[i].lo[k];
                        let (l, h) = if base {
                            (t.scale::<C>(a.0[0]), t.scale::<C>(b.0[0]))
                        } else {
                            (t.mul::<C>(a), t.mul::<C>(b))
                        };
                        out.a[i] = out.a[i].add::<C>(l);
                        out.b[i] = out.b[i].add::<C>(h);
                    }
                    if polynomial {
                        let d = w[j + n].sub::<C>(w[j]);
                        let h0 = if base {
                            w[j].scale::<C>(a.0[0])
                        } else {
                            a.mul::<C>(w[j])
                        };
                        let h2 = if base {
                            d.scale::<C>(sub::<C>(b.0[0], a.0[0]))
                        } else {
                            b.sub::<C>(a).mul::<C>(d)
                        };
                        out.h0 = out.h0.add::<C>(h0);
                        out.h2 = out.h2.add::<C>(h2);
                    }
                }
                for i in fp_from..fp_to {
                    out.a[i] = out.a[i].mul::<C>(ts[i].hi[r]);
                    out.b[i] = out.b[i].mul::<C>(ts[i].hi[r]);
                }
                out
            })
            .reduce(Scan::zero, Scan::add::<C>)
    };
    if fused {
        run(0, 4, true)
    } else {
        (0..4).fold(run(0, 0, true), |s, i| s.add::<C>(run(i, i + 1, false)))
    }
}

pub fn direct_eval<const C: u64>(msg: &[E], z: &[E]) -> E {
    // High-bit-first multilinear evaluation. Length is always 256 for Verify.
    let mut scratch = [E::ZERO; 256];
    scratch[..msg.len()].copy_from_slice(msg);
    let mut n = msg.len() / 2;
    for &r in z {
        for j in 0..n {
            scratch[j] = scratch[j].at::<C>(scratch[j + n], r);
        }
        n /= 2;
    }
    scratch[0]
}
