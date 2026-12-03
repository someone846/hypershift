use crate::{E, Params, field::mul, pcs::VerifyClock, simd::Kernel};
use std::time::Duration;

/// Reusable coefficients of the deepest native mixing layer. The table is
/// tied to its immutable Setup instance, including its field and seed.
pub struct BottomTable<'a, const C: u64> {
    params: &'a Params<C>,
    columns: Vec<u64>,
    arity: usize,
    layer: usize,
}

impl<'a, const C: u64> BottomTable<'a, C> {
    pub fn new(params: &'a Params<C>) -> Self {
        let mut table = Self {
            params,
            columns: Vec::new(),
            arity: 0,
            layer: 0,
        };
        let rounds = params.profile.rounds();
        if rounds >= 2 {
            table.layer = rounds - 2;
            table.arity = params.profile.arity(rounds - 1);
            let a = table.arity;
            table.columns.reserve_exact(512 * a * a);
            for k in 0..512 {
                let d = params.diagonals(table.layer, k);
                for b in 0..a {
                    table
                        .columns
                        .extend((0..a).map(|j| mul::<C>(d[j], params.h[j][b])));
                }
            }
        }
        table
    }
    pub fn bytes(&self) -> usize {
        self.columns.len() * 8
    }
    pub(crate) fn matches(&self, params: &Params<C>) -> bool {
        std::ptr::eq(self.params, params)
    }
    fn column(&self, k: usize, b: usize) -> [u64; 16] {
        let start = (k * self.arity + b) * self.arity;
        let mut coeffs = [0; 16];
        coeffs[..self.arity].copy_from_slice(&self.columns[start..start + self.arity]);
        coeffs
    }
}

#[derive(Clone, Default, Debug)]
pub struct HistoryMetrics {
    pub direct: usize,
    pub requested: usize,
    pub unique: usize,
    pub parents: usize,
    pub columns_per_parent: [usize; 16],
    pub expand: Duration,
    pub grouping: Duration,
    pub derive: Duration,
    pub contraction: Duration,
    pub refill: Duration,
}

#[derive(Default)]
struct Layer {
    coords: Vec<u32>,
    values: Vec<E>,
    // Terms remain in original query order, including repeated queries
    // and repeated positions inside sparse rows.
    terms: Vec<(u32, u64)>,
    offsets: Vec<usize>,
}

pub fn grouped<const C: u64>(
    pp: &Params<C>,
    base: &[E; 512],
    betas: &[Vec<E>],
    queries: &[&[usize]],
    kernel: Kernel,
    table: Option<&BottomTable<'_, C>>,
    mut stats: Option<&mut [HistoryMetrics]>,
) -> Vec<Vec<E>> {
    let mut stages: Vec<Layer> = (0..queries.len()).map(|_| Layer::default()).collect();
    for (i, (layer, queries)) in stages.iter_mut().zip(queries).enumerate() {
        let t = VerifyClock::now();
        let n = pp.profile.native(i);
        let degree = pp.profile.degree(i);
        for &index in *queries {
            layer.offsets.push(layer.terms.len());
            if index < n {
                layer.terms.push((index as u32, 1));
            } else {
                let row = pp.edges(i, index - n);
                layer
                    .terms
                    .extend(row[..degree].iter().map(|&(j, c)| (j as u32, c)));
            }
        }
        layer.offsets.push(layer.terms.len());
        layer.coords.extend(layer.terms.iter().map(|&(j, _)| j));
        if let Some(s) = stats.as_deref_mut() {
            s[i].expand = t.elapsed();
            s[i].direct = layer.coords.len();
        }
    }

    let last = stages.len() - 1;
    for i in 0..stages.len() {
        let t = VerifyClock::now();
        let (before, after) = stages.split_at_mut(i + 1);
        let coords = &mut before[i].coords;
        let requested = coords.len();
        coords.sort_unstable();
        coords.dedup();
        if let Some(next) = after.first_mut() {
            let shift = pp.profile.arity(i + 1).trailing_zeros();
            for group in coords.chunk_by(|&u, &v| u >> shift == v >> shift) {
                next.coords.push(group[0] >> shift);
                if let Some(s) = stats.as_deref_mut() {
                    s[i].parents += 1;
                    s[i].columns_per_parent[group.len() - 1] += 1;
                }
            }
        }
        if let Some(s) = stats.as_deref_mut() {
            s[i].grouping = t.elapsed();
            s[i].requested = requested;
            s[i].unique = coords.len();
        }
    }

    stages[last].values = stages[last]
        .coords
        .iter()
        .map(|&j| base[j as usize])
        .collect();
    for i in (0..last).rev() {
        let (before, after) = stages.split_at_mut(i + 1);
        let child = &mut before[i];
        let parent = &after[0];
        let arity = pp.profile.arity(i + 1);
        let beta = &betas[i];
        let shift = arity.trailing_zeros();
        let t = VerifyClock::now();
        let table = table.filter(|t| t.layer == i);
        let planes: [[[u64; 16]; 3]; 16] = std::array::from_fn(|b| {
            let mut coeff = [[0; 16]; 3];
            for (a, &v) in beta.iter().enumerate() {
                let v = if table.is_some() {
                    v
                } else {
                    v.scale::<C>(pp.h[a][b])
                };
                for (plane, x) in coeff.iter_mut().zip(v.0) {
                    plane[a] = x;
                }
            }
            coeff
        });
        child.values.reserve_exact(child.coords.len());
        let mut parents = parent.coords.iter().zip(&parent.values);
        let mut derives = Duration::ZERO;
        for group in child.coords.chunk_by(|&u, &v| u >> shift == v >> shift) {
            let k = (group[0] >> shift) as usize;
            let (_, &parent_value) = parents.find(|&(&j, _)| j as usize == k).unwrap();
            let clock = if stats.is_some() {
                Some(VerifyClock::now())
            } else {
                None
            };
            let d = if table.is_none() {
                pp.diagonals(i, k)
            } else {
                [0; 16]
            };
            if let Some(clock) = clock {
                derives += clock.elapsed();
            }
            for &j in group {
                let b = j as usize & (arity - 1);
                let coeff = match table {
                    Some(t) => t.column(k, b),
                    None => d,
                };
                let f = kernel.dot_planes::<C>(&planes[b], &coeff, arity);
                child.values.push(f.mul::<C>(parent_value));
            }
        }
        if let Some(s) = stats.as_deref_mut() {
            s[i].derive = derives;
            s[i].contraction = t.elapsed().saturating_sub(derives);
        }
    }

    stages
        .into_iter()
        .enumerate()
        .map(|(i, stage)| {
            let t = VerifyClock::now();
            let rows = stage
                .offsets
                .windows(2)
                .map(|range| {
                    stage.terms[range[0]..range[1]]
                        .iter()
                        .fold(E::ZERO, |sum, &(j, c)| {
                            let value = stage.values[stage.coords.binary_search(&j).unwrap()];
                            sum.add::<C>(if c == 1 { value } else { value.scale::<C>(c) })
                        })
                })
                .collect();
            if let Some(s) = stats.as_deref_mut() {
                s[i].refill = t.elapsed();
            }
            rows
        })
        .collect()
}
