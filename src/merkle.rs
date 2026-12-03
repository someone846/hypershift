use crate::{
    Params, Profile, Result,
    code::{Word, leaves_batch},
    field::modulus,
    merkle_batch,
    params::prefix,
    pcs::VerifyClock,
    simd::Kernel,
};
use rayon::prelude::*;
use std::time::{Duration, Instant};

pub type Digest = [u8; 32];

#[derive(Default)]
pub struct PathMetrics {
    pub height: u8,
    pub hit: usize,
    pub unique: usize,
    pub rebuilt_leaves: usize,
    pub rebuilt_hashes: usize,
    pub auth_nodes: usize,
    pub upper_bytes: usize,
    pub native_bytes: usize,
    pub time: Duration,
}

pub struct Paths {
    pub leaves: Vec<[u64; 48]>,
    pub nodes: Vec<Digest>,
}

pub struct Tree {
    top: Vec<Digest>,
    height: u8,
}

struct MerkleHash {
    leaf: [u8; 20],
    node: [u8; 20],
}

impl MerkleHash {
    fn new<const C: u64>(i: usize) -> Self {
        let make = |tag| {
            let mut h = [i as u8; 20];
            h[..19].copy_from_slice(&prefix::<C>(tag));
            h
        };
        Self {
            leaf: make(4),
            node: make(5),
        }
    }
    fn leaf(&self, leaf: &[u64]) -> Digest {
        let mut bytes = [0; 404];
        bytes[..20].copy_from_slice(&self.leaf);
        for (a, b) in leaf.iter().zip(bytes[20..].chunks_exact_mut(8)) {
            b.copy_from_slice(&a.to_le_bytes());
        }
        *blake3::hash(&bytes[..20 + leaf.len() * 8]).as_bytes()
    }
    fn node(&self, a: &Digest, b: &Digest) -> Digest {
        let mut bytes = [0; 84];
        bytes[..20].copy_from_slice(&self.node);
        bytes[20..52].copy_from_slice(a);
        bytes[52..].copy_from_slice(b);
        *blake3::hash(&bytes).as_bytes()
    }
}

fn parents(hash: &MerkleHash, heap: &mut [Digest]) {
    for j in (1..heap.len() / 2).rev() {
        heap[j] = hash.node(&heap[2 * j], &heap[2 * j + 1]);
    }
}

fn subtree<const C: u64>(
    pp: &Params<C>,
    i: usize,
    word: &Word,
    start: usize,
    n: usize,
    kernel: Kernel,
    heap: &mut [Digest],
    mut leaf: impl FnMut(usize, &[u64]),
) {
    let hash = MerkleHash::new::<C>(i);
    leaves_batch(pp, i, word, start, n, kernel, |j, row| {
        heap[n + j - start] = hash.leaf(row);
        leaf(j, row);
    });
    parents(&hash, heap);
}

impl Tree {
    pub fn build<const C: u64>(
        pp: &Params<C>,
        i: usize,
        word: &Word,
        height: u8,
        kernel: Kernel,
    ) -> Self {
        let count = pp.profile.leaves(i);
        let height = height.min(count.ilog2() as u8);
        let n = 1 << height;
        let upper = count / n;
        let mut top = vec![[0; 32]; 2 * upper];
        top[upper..].par_iter_mut().enumerate().for_each_init(
            || vec![[0; 32]; 2 * n],
            |heap, (j, root)| {
                subtree(pp, i, word, j * n, n, kernel, heap, |_, _| {});
                *root = heap[1];
            },
        );
        parents(&MerkleHash::new::<C>(i), &mut top);
        Self { top, height }
    }

    pub fn root(&self) -> Digest {
        self.top[1]
    }
    pub fn state_bytes(&self) -> usize {
        self.top.capacity() * 32
    }

    pub fn open<const C: u64>(
        &self,
        pp: &Params<C>,
        i: usize,
        word: &Word,
        unique: &[usize],
        kernel: Kernel,
    ) -> (Paths, PathMetrics) {
        let start = Instant::now();
        let n = 1 << self.height;
        let count = pp.profile.leaves(i);
        let schedule = schedule(count, unique);
        // All missing nodes below the stored top tree belong to a queried subtree.
        let boundary = count / n * 2;
        let mut by_subtree: Vec<_> = schedule
            .iter()
            .copied()
            .enumerate()
            .take_while(|&(_, j)| j >= boundary)
            .map(|(offset, j)| {
                let shift = j.ilog2() + 1 - boundary.ilog2();
                let root = j >> shift;
                let local = (1 << shift) | (j & ((1 << shift) - 1));
                (root, offset, local)
            })
            .collect();
        by_subtree.sort_unstable_by_key(|x| x.0);
        let groups: Vec<_> = unique.chunk_by(|a, b| a / n == b / n).collect();
        let mut paths = Paths {
            leaves: Vec::with_capacity(unique.len()),
            nodes: vec![[0; 32]; schedule.len()],
        };
        let results: Vec<_> = groups
            .par_iter()
            .map_init(
                || vec![[0; 32]; 2 * n],
                |heap, positions| {
                    let root = count / n + positions[0] / n;
                    let mut rows = Vec::with_capacity(positions.len());
                    let mut left = *positions;
                    let start = positions[0] / n * n;
                    if n == 1 {
                        leaves_batch(pp, i, word, start, n, kernel, |_, row| {
                            let mut copy = [0; 48];
                            copy[..row.len()].copy_from_slice(row);
                            rows.push(copy);
                        });
                    } else {
                        subtree(pp, i, word, start, n, kernel, heap, |j, row| {
                            if left.first() == Some(&j) {
                                let mut copy = [0; 48];
                                copy[..row.len()].copy_from_slice(row);
                                rows.push(copy);
                                left = &left[1..];
                            }
                        });
                        debug_assert_eq!(heap[1], self.top[root]);
                    }
                    let from = by_subtree.partition_point(|e| e.0 < root);
                    let to = by_subtree.partition_point(|e| e.0 <= root);
                    let nodes: Vec<_> = by_subtree[from..to]
                        .iter()
                        .map(|&(_, offset, j)| (offset, heap[j]))
                        .collect();
                    (rows, nodes)
                },
            )
            .collect();
        for (rows, nodes) in results {
            paths.leaves.extend(rows);
            for (j, h) in nodes {
                paths.nodes[j] = h;
            }
        }
        for (k, &j) in schedule.iter().enumerate().skip(by_subtree.len()) {
            paths.nodes[k] = self.top[j];
        }
        let stats = PathMetrics {
            height: self.height,
            hit: groups.len(),
            unique: unique.len(),
            rebuilt_leaves: groups.len() * n,
            rebuilt_hashes: if n == 1 {
                0
            } else {
                groups.len() * (2 * n - 1)
            },
            auth_nodes: schedule.len(),
            upper_bytes: self.state_bytes(),
            native_bytes: word.bytes(),
            time: start.elapsed(),
        };
        (paths, stats)
    }
}

pub fn dedup(query: &[usize]) -> Vec<usize> {
    let mut unique = query.to_vec();
    unique.sort_unstable();
    unique.dedup();
    unique
}

// One bottom-up pass emits missing siblings in the same order as verification.
pub fn schedule(n: usize, unique: &[usize]) -> Vec<usize> {
    let mut layer: Vec<_> = unique.iter().map(|&j| n + j).collect();
    let mut next = Vec::with_capacity(layer.len());
    let mut siblings = Vec::new();
    while layer[0] > 1 {
        next.clear();
        let mut t = 0;
        while t < layer.len() {
            let j = layer[t];
            t += 1;
            if j % 2 == 0 && layer.get(t) == Some(&(j + 1)) {
                t += 1;
            } else {
                siblings.push(j ^ 1);
            }
            next.push(j / 2);
        }
        std::mem::swap(&mut layer, &mut next);
    }
    siblings
}

#[derive(Default, Debug)]
pub struct AuthMetrics {
    pub leaves: usize,
    pub siblings: usize,
    pub batches: Vec<usize>,
    pub hash_time: Duration,
    pub layout_time: Duration,
}

#[cfg(test)]
pub fn check<const C: u64>(
    profile: Profile,
    i: usize,
    unique: &[usize],
    paths: &Paths,
    root: &Digest,
) -> Result<()> {
    check_legacy::<C>(profile, i, unique, paths, root, None).map(|_| ())
}

pub fn check_legacy<const C: u64>(
    profile: Profile,
    i: usize,
    unique: &[usize],
    paths: &Paths,
    root: &Digest,
    mut metrics: Option<&mut AuthMetrics>,
) -> Result<Digest> {
    let h = MerkleHash::new::<C>(i);
    let width = profile.leaf_words(i);
    let n = profile.leaves(i);
    let t = VerifyClock::now();
    let mut layer: Vec<_> = unique
        .iter()
        .zip(&paths.leaves)
        .map(|(&j, row)| (n + j, h.leaf(&row[..width])))
        .collect();
    if let Some(m) = &mut metrics {
        m.hash_time += t.elapsed();
    }
    let mut next = Vec::with_capacity(layer.len());
    let mut siblings = paths.nodes.iter();
    while layer[0].0 > 1 {
        next.clear();
        let mut t = 0;
        let stage = VerifyClock::now();
        let mut hashing = Duration::ZERO;
        while t < layer.len() {
            let (j, ref d) = layer[t];
            t += 1;
            let (left, right) = if j % 2 == 0 && layer.get(t).is_some_and(|x| x.0 == j + 1) {
                let s = &layer[t].1;
                t += 1;
                (d, s)
            } else {
                let s = siblings.next().ok_or("missing sibling")?;
                if j % 2 == 0 { (d, s) } else { (s, d) }
            };
            let clock = if metrics.is_some() {
                Some(VerifyClock::now())
            } else {
                None
            };
            let digest = h.node(left, right);
            if let Some(clock) = clock {
                hashing += clock.elapsed();
            }
            next.push((j / 2, digest));
        }
        if let Some(m) = &mut metrics {
            m.hash_time += hashing;
            m.layout_time += stage.elapsed().saturating_sub(hashing);
            m.batches.push(next.len());
        }
        std::mem::swap(&mut layer, &mut next);
    }
    if siblings.next().is_some() || &layer[0].1 != root {
        return Err("Merkle authentication failed");
    }
    Ok(layer[0].1)
}

// A source is a slot in the previous level, or the bitwise complement of
// an index in the canonical sibling stream. Every pair is in (left,right) order.
pub struct BatchLayout {
    pairs: Vec<[i32; 2]>,
    widths: Vec<usize>,
    pub siblings: usize,
}

impl BatchLayout {
    pub fn new(n: usize, unique: &[usize]) -> Self {
        let mut layer: Vec<_> = unique.iter().map(|&j| n + j).collect();
        let mut next = Vec::with_capacity(layer.len());
        let mut pairs = Vec::new();
        let mut widths = Vec::new();
        let mut siblings = 0;
        while layer[0] > 1 {
            next.clear();
            let mut t = 0;
            while t < layer.len() {
                let j = layer[t];
                let child = t as i32;
                t += 1;
                let pair = if j % 2 == 0 && layer.get(t) == Some(&(j + 1)) {
                    t += 1;
                    [child, child + 1]
                } else {
                    let sibling = !siblings;
                    siblings += 1;
                    if j % 2 == 0 {
                        [child, sibling]
                    } else {
                        [sibling, child]
                    }
                };
                pairs.push(pair);
                next.push(j / 2);
            }
            widths.push(next.len());
            std::mem::swap(&mut layer, &mut next);
        }
        Self {
            pairs,
            widths,
            siblings: siblings as usize,
        }
    }
}

fn batch_leaves<const N: usize>(
    h: &MerkleHash,
    leaves: &[[u64; 48]],
    out: &mut [Digest],
    simd: bool,
    mut metrics: Option<&mut AuthMetrics>,
) {
    let mut messages = Vec::with_capacity(leaves.len());
    let clock = VerifyClock::now();
    for leaf in leaves {
        let mut bytes = [0; N];
        bytes[..20].copy_from_slice(&h.leaf);
        for (dst, &word) in bytes[20..].chunks_exact_mut(8).zip(leaf) {
            dst.copy_from_slice(&word.to_le_bytes());
        }
        messages.push(bytes);
    }
    if let Some(m) = &mut metrics {
        m.layout_time += clock.elapsed();
    }
    let clock = VerifyClock::now();
    merkle_batch::hash(&messages, out, simd);
    if let Some(m) = &mut metrics {
        m.hash_time += clock.elapsed();
    }
}

pub fn check_batch<const C: u64>(
    width: usize,
    i: usize,
    layout: &BatchLayout,
    paths: &Paths,
    root: &Digest,
    simd: bool,
    mut metrics: Option<&mut AuthMetrics>,
) -> Result<Digest> {
    let h = MerkleHash::new::<C>(i);
    let mut layer = vec![[0; 32]; paths.leaves.len()];
    let mut next = layer.clone();
    match width {
        12 => batch_leaves::<116>(&h, &paths.leaves, &mut layer, simd, metrics.as_deref_mut()),
        16 => batch_leaves::<148>(&h, &paths.leaves, &mut layer, simd, metrics.as_deref_mut()),
        48 => batch_leaves::<404>(&h, &paths.leaves, &mut layer, simd, metrics.as_deref_mut()),
        _ => return Err("invalid leaf width"),
    }
    let mut template = [0; 84];
    template[..20].copy_from_slice(&h.node);
    let mut messages = vec![template; layer.len()];
    let mut offset = 0;
    for &size in &layout.widths {
        let pairs = &layout.pairs[offset..offset + size];
        let t = VerifyClock::now();
        for (message, &[left, right]) in messages.iter_mut().zip(pairs) {
            let digest = |slot: i32| {
                if slot < 0 {
                    &paths.nodes[!slot as usize]
                } else {
                    &layer[slot as usize]
                }
            };
            message[20..52].copy_from_slice(digest(left));
            message[52..].copy_from_slice(digest(right));
        }
        if let Some(m) = &mut metrics {
            m.layout_time += t.elapsed();
        }
        let t = VerifyClock::now();
        merkle_batch::hash(&messages[..size], &mut next[..size], simd);
        if let Some(m) = &mut metrics {
            m.hash_time += t.elapsed();
        }
        std::mem::swap(&mut layer, &mut next);
        offset += size;
    }
    if &layer[0] != root || paths.nodes.len() != layout.siblings {
        return Err("Merkle authentication failed");
    }
    if let Some(m) = metrics {
        m.batches.clone_from(&layout.widths);
    }
    Ok(layer[0])
}

pub fn decode_leaf<const C: u64>(bytes: &[u8]) -> Result<[u64; 48]> {
    let mut out = [0; 48];
    for (a, b) in out.iter_mut().zip(bytes.chunks_exact(8)) {
        *a = u64::from_le_bytes(b.try_into().unwrap());
        if *a >= modulus::<C>() {
            return Err("noncanonical leaf element");
        }
    }
    Ok(out)
}
