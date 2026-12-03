use crate::{
    E, Params, Result,
    code::{self, Tail, Word},
    field::{eq_table, modulus},
    history::{self, BottomTable, HistoryMetrics},
    merkle::{self, Digest, PathMetrics, Paths, Tree},
    merkle_batch,
    scan::{self, Message, Scan, Tensor},
    simd::Kernel,
    transcript::*,
    wire::{self, Reader},
};
use rayon::prelude::*;
use std::time::{Duration, Instant};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Commitment {
    pub root: Digest,
    pub binding: [E; 2],
}

impl Commitment {
    pub fn to_bytes(&self) -> Vec<u8> {
        wire::commitment(self)
    }
    pub fn from_bytes<const C: u64>(bytes: &[u8]) -> Result<Self> {
        wire::decode_commitment::<C>(bytes)
    }
}

#[derive(Clone, Copy)]
pub struct Options {
    pub height: u8,
    pub fused: bool,
    pub scalar: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            height: 10,
            fused: true,
            scalar: false,
        }
    }
}

#[derive(Default)]
pub struct Metrics {
    pub encoding: Duration,
    pub initial_root: Duration,
    pub claim: Duration,
    pub binding: [Duration; 5],
    pub scans: [Duration; 20],
    pub folds: [Duration; 20],
    pub weight_updates: [Duration; 21],
    pub query_weights: [Duration; 4],
    pub scan_passes: usize,
    pub refresh: [Duration; 4],
    pub root: [Duration; 4],
    pub pow: [Duration; 5],
    pub attempts: [u64; 5],
    pub paths: Vec<PathMetrics>,
    pub commit_state_bytes: usize,
    pub dense_weight_bytes: usize,
    pub scan_peak_rss_kib: usize,
}

#[derive(Default)]
pub struct Verification {
    pub decode: Duration,
    pub fiats_shamir: Duration,
    pub proof_of_work: Duration,
    pub query_layout: Duration,
    pub merkle: Duration,
    pub scalar: Duration,
    pub bottom_encode: Duration,
    pub bottom_and_history: Duration,
    pub tail_inner_product: Duration,
    pub audit: Option<VerificationAudit>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, clap::ValueEnum)]
pub enum VerifyBackend {
    Baseline,
    A,
    B,
    Ab,
    AbTable,
}

impl VerifyBackend {
    pub fn default_for(_profile: crate::Profile) -> Self {
        Self::Ab
    }
    fn batch_merkle(self) -> bool {
        matches!(self, Self::A | Self::Ab | Self::AbTable)
    }
    fn grouped(self) -> bool {
        matches!(self, Self::B | Self::Ab | Self::AbTable)
    }
    pub fn uses_table(self) -> bool {
        self == Self::AbTable
    }
}

#[derive(Default, Debug)]
pub struct VerificationAudit {
    pub trees: Vec<TreeAudit>,
    pub history: Vec<HistoryMetrics>,
    pub queries: Vec<Vec<(usize, E)>>,
    pub history_sum: E,
    pub final_sum: E,
    pub claim: E,
}

#[derive(Debug)]
pub struct TreeAudit {
    pub root: Digest,
    pub unique: Vec<usize>,
    pub sibling_stream: Digest,
    pub metrics: merkle::AuthMetrics,
    pub simd: bool,
}

pub struct Prover {
    msg: Message,
    word: Word,
    tree: Tree,
    commitment: Commitment,
    opt: Options,
}

pub struct Opening {
    pub value: E,
    rounds: Vec<Round>,
}

struct Round {
    scans: Vec<Scan>,
    switch: Switch,
    nonce: u64,
    paths: Paths,
}

enum Switch {
    Next(Digest, [E; 2]),
    Last(Vec<E>),
}

impl Opening {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut bytes = Vec::new();
        for (i, r) in self.rounds.iter().enumerate() {
            let width = (1 << r.scans.len()) * if i == 0 { 1 } else { 3 };
            for s in &r.scans {
                wire::elems(&mut bytes, &scan_elements(*s));
            }
            match &r.switch {
                Switch::Next(root, answers) => {
                    bytes.extend(root);
                    wire::elems(&mut bytes, answers);
                }
                Switch::Last(y) => wire::elems(&mut bytes, y),
            }
            bytes.extend(r.nonce.to_le_bytes());
            wire::paths(&mut bytes, width, &r.paths);
        }
        bytes
    }
}

fn bind<const C: u64>(tr: &mut Transcript<C>, i: usize, root: &Digest, dim: usize) -> Vec<Vec<E>> {
    tr.bytes(ROOT, i, root);
    challenge_points(tr, BIND_POINTS, i, 2, dim)
}

fn challenge_points<const C: u64>(
    tr: &mut Transcript<C>,
    tag: u8,
    i: usize,
    m: usize,
    dim: usize,
) -> Vec<Vec<E>> {
    tr.draw(tag, i, m * dim)
        .chunks_exact(dim)
        .map(<[E]>::to_vec)
        .collect()
}

fn evaluations<const C: u64>(msg: &Message, z: &[Vec<E>]) -> [E; 2] {
    std::array::from_fn(|i| Tensor::new::<C>(&z[i]).eval::<C>(msg))
}

fn scan_elements(s: Scan) -> [E; 10] {
    [
        s.a[0], s.a[1], s.a[2], s.a[3], s.b[0], s.b[1], s.b[2], s.b[3], s.h0, s.h2,
    ]
}

fn combine<const C: u64>(w: &[E], f: &[E]) -> E {
    w.iter()
        .zip(f)
        .fold(E::ZERO, |s, (&a, &b)| s.add::<C>(a.mul::<C>(b)))
}

pub fn commit<const C: u64>(
    pp: &Params<C>,
    message: Vec<u64>,
    opt: Options,
    m: &mut Metrics,
) -> Result<(Commitment, Prover)> {
    if message.len() != 1 << pp.profile.bits || message.par_iter().any(|&x| x >= modulus::<C>()) {
        return Err("bad message");
    }
    if opt.height > 12 {
        return Err("subtree height must be at most 12");
    }
    let kernel = Kernel::select(opt.scalar);
    let t = Instant::now();
    let word = code::initial(pp, &message, kernel);
    m.encoding = t.elapsed();
    let t = Instant::now();
    let tree = Tree::build(pp, 0, &word, opt.height, kernel);
    let root = tree.root();
    m.initial_root = t.elapsed();
    let t = Instant::now();
    let msg = Message::Base(message);
    let mut tr = Transcript::new(pp);
    let z = bind(&mut tr, 0, &root, pp.profile.bits as usize);
    let binding = evaluations::<C>(&msg, &z);
    tr.elems(BIND_ANSWERS, 0, &binding);
    m.binding[0] = t.elapsed();
    m.commit_state_bytes = msg.bytes() + tree.state_bytes() + word.bytes();
    let commitment = Commitment { root, binding };
    Ok((
        commitment.clone(),
        Prover {
            msg,
            word,
            tree,
            commitment,
            opt,
        },
    ))
}

fn geometry<const C: u64>(
    pp: &Params<C>,
    tr: &mut Transcript<C>,
    i: usize,
    nonce: u64,
) -> (Vec<usize>, Vec<usize>) {
    tr.bytes(NONCE, i, &nonce.to_le_bytes());
    let query = tr.query(i, pp.profile.queries(i), pp.profile.leaves(i));
    let unique = merkle::dedup(&query);
    (query, unique)
}

fn queried_values<const C: u64>(
    paths: &Paths,
    width: usize,
    q: &[usize],
    unique: &[usize],
    beta: &[E],
) -> Vec<E> {
    let v: Vec<_> = paths
        .leaves
        .iter()
        .map(|r| code::fold_leaf::<C>(&r[..width], beta))
        .collect();
    q.iter()
        .map(|j| v[unique.binary_search(j).unwrap()])
        .collect()
}

fn advance<const C: u64>(mu: E, s: Scan, alpha: E, batch: &[E]) -> E {
    let h1 = mu.sub::<C>(s.h0.add::<C>(s.h0)).sub::<C>(s.h2);
    let at =
        s.h0.add::<C>(alpha.mul::<C>(h1.add::<C>(alpha.mul::<C>(s.h2))));
    let f = [
        at,
        s.a[0].at::<C>(s.b[0], alpha),
        s.a[1].at::<C>(s.b[1], alpha),
        s.a[2].at::<C>(s.b[2], alpha),
        s.a[3].at::<C>(s.b[3], alpha),
    ];
    combine::<C>(batch, &f)
}

pub fn peak_rss_kib() -> usize {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmHWM:"))?
                .split_whitespace()
                .nth(1)?
                .parse()
                .ok()
        })
        .unwrap_or(0)
}

pub fn open<const C: u64>(
    pp: &Params<C>,
    prover: Prover,
    point: &[E],
    m: &mut Metrics,
) -> Result<Opening> {
    if point.len() != pp.profile.bits as usize || point.iter().any(|p| !p.canonical::<C>()) {
        return Err("bad point");
    }
    let Prover {
        mut msg,
        mut word,
        mut tree,
        commitment,
        opt,
    } = prover;
    let kernel = Kernel::select(opt.scalar);
    let mut tr = Transcript::new(pp);
    let mut z = bind(&mut tr, 0, &commitment.root, point.len());
    tr.elems(BIND_ANSWERS, 0, &commitment.binding);
    let t = Instant::now();
    let value = Tensor::new::<C>(point).eval::<C>(&msg);
    m.claim = t.elapsed();
    z.push(point.to_vec());
    let mut statement = point.to_vec();
    statement.push(value);
    tr.elems(STATEMENT, 0, &statement);
    let batch = tr.draw(INITIAL_BATCH, 0, 3);
    let mut mu = combine::<C>(
        &batch,
        &[commitment.binding[0], commitment.binding[1], value],
    );
    let t = Instant::now();
    let mut w = vec![E::ZERO; msg.len()];
    scan::add_points::<C>(&mut w, &z, &batch);
    m.dense_weight_bytes = w.capacity() * 24;
    m.weight_updates[0] = t.elapsed();
    let mut rounds = Vec::new();
    for i in 0..pp.profile.rounds() {
        let mut scans = Vec::new();
        let mut alphas = Vec::new();
        for j in pp.profile.fold_range(i) {
            let fp = challenge_points(&mut tr, FOLD_POINTS, j, 4, point.len() - j - 1);
            let t = Instant::now();
            let s = scan::scan::<C>(&msg, &w, &fp, opt.fused);
            m.scans[j] = t.elapsed();
            m.scan_passes += if opt.fused { 1 } else { 5 };

            tr.elems(FOLD_ANSWERS, j, &scan_elements(s));
            let alpha = tr.draw(FOLD_CHALLENGE, j, 1)[0];
            let batch = tr.draw(FOLD_BATCH, j, 5);
            #[cfg(test)]
            if msg.len() <= 65536 {
                crate::tests::check_scan::<C>(&msg, &w, &fp, s, mu, alpha);
            }
            mu = advance::<C>(mu, s, alpha, &batch);
            let t = Instant::now();
            msg = msg.fold::<C>(alpha);
            m.folds[j] = t.elapsed();
            let t = Instant::now();
            scan::fold_weights::<C>(&mut w, alpha, batch[0]);
            scan::add_points::<C>(&mut w, &fp, &batch[1..]);
            m.weight_updates[j + 1] += t.elapsed();
            #[cfg(test)]
            if msg.len() <= 32768 {
                assert_eq!(
                    mu,
                    combine::<C>(&w, &(0..msg.len()).map(|j| msg.get(j)).collect::<Vec<_>>())
                );
            }
            scans.push(s);
            alphas.push(alpha);
        }

        let beta = eq_table::<C>(&alphas);
        let mut next = None;
        let mut switch_points = Vec::new();
        let switch = if i + 1 == pp.profile.rounds() {
            let y: Vec<_> = (0..msg.len()).map(|j| msg.get(j)).collect();
            tr.elems(TAIL, i, &y);
            Switch::Last(y)
        } else {
            let t = Instant::now();
            let word = code::refresh(pp, i + 1, &word, &beta);
            m.refresh[i] = t.elapsed();
            #[cfg(test)]
            if msg.len() <= 65536 {
                crate::tests::check_refresh(pp, i + 1, &msg, &word, kernel);
            }
            let t = Instant::now();
            let tree = Tree::build(pp, i + 1, &word, opt.height, kernel);
            m.root[i] = t.elapsed();
            let root = tree.root();
            let t = Instant::now();
            switch_points = bind(&mut tr, i + 1, &root, msg.len().ilog2() as usize);
            let answers = evaluations::<C>(&msg, &switch_points);
            tr.elems(BIND_ANSWERS, i + 1, &answers);
            m.binding[i + 1] = t.elapsed();
            next = Some((word, tree));
            Switch::Next(root, answers)
        };

        let t = Instant::now();
        let nonce = tr.pow(i).search(pp.profile.pow);
        m.pow[i] = t.elapsed();
        m.attempts[i] = nonce.saturating_add(1);
        let (q, unique) = geometry(pp, &mut tr, i, nonce);
        let (paths, pm) = tree.open(pp, i, &word, &unique, kernel);
        m.paths.push(pm);
        if let Switch::Next(_, answers) = &switch {
            let g = tr.draw(QUERY_BATCH, i, 3 + q.len());
            let got = queried_values::<C>(&paths, pp.profile.leaf_words(i), &q, &unique, &beta);
            let mut claims = vec![mu, answers[0], answers[1]];
            claims.extend(got);
            mu = combine::<C>(&g, &claims);
            let t = Instant::now();
            let rows = code::expand_queries(pp, i, &q, &g[3..]);
            let query_w = code::adjoint(pp, i, rows, kernel);
            w.par_iter_mut()
                .zip(query_w)
                .for_each(|(a, b)| *a = a.mul::<C>(g[0]).add::<C>(b));
            scan::add_points::<C>(&mut w, &switch_points, &g[1..3]);
            m.query_weights[i] = t.elapsed();
            #[cfg(test)]
            if msg.len() <= 65536 {
                assert_eq!(
                    mu,
                    combine::<C>(&w, &(0..msg.len()).map(|j| msg.get(j)).collect::<Vec<_>>())
                );
            }
        }
        rounds.push(Round {
            scans,
            switch,
            nonce,
            paths,
        });
        if let Some((new_word, new_tree)) = next {
            word = new_word;
            tree = new_tree;
        }
    }
    m.scan_peak_rss_kib = peak_rss_kib();
    debug_assert_eq!(w.len(), 256);
    debug_assert_eq!(
        mu,
        combine::<C>(&w, &(0..msg.len()).map(|j| msg.get(j)).collect::<Vec<_>>())
    );
    Ok(Opening { value, rounds })
}

struct PointTerm {
    point: Vec<E>,
    start: usize,
    weight: E,
}
struct QueryTerms {
    q: Vec<usize>,
    w: Option<Vec<E>>,
    values: Vec<E>,
}

fn scale_terms<const C: u64>(
    points: &mut [PointTerm],
    qs: &mut [QueryTerms],
    j: usize,
    alpha: Option<E>,
    batch: E,
) {
    for p in points {
        p.weight = p.weight.mul::<C>(batch);
        if let Some(x) = alpha {
            let z = p.point[j - p.start];
            let select = E::ONE.sub::<C>(z).at::<C>(z, x);
            p.weight = p.weight.mul::<C>(select);
        }
    }
    for q in qs {
        for w in q.w.as_mut().unwrap() {
            *w = w.mul::<C>(batch);
        }
    }
}

// With profiling disabled this type and all interval bookkeeping optimize out.
pub(crate) struct VerifyClock(#[cfg(feature = "verify-profile")] Instant);
impl VerifyClock {
    #[inline]
    pub(crate) fn now() -> Self {
        Self(
            #[cfg(feature = "verify-profile")]
            Instant::now(),
        )
    }
    #[inline]
    pub(crate) fn elapsed(self) -> Duration {
        #[cfg(feature = "verify-profile")]
        return self.0.elapsed();
        #[cfg(not(feature = "verify-profile"))]
        Duration::ZERO
    }
}

pub fn verify<const C: u64>(
    pp: &Params<C>,
    commitment: &Commitment,
    point: &[E],
    value: E,
    proof: &[u8],
) -> Result<Verification> {
    verify_with_backend(
        pp,
        commitment,
        point,
        value,
        proof,
        VerifyBackend::default_for(pp.profile),
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn verify_with_backend<const C: u64>(
    pp: &Params<C>,
    commitment: &Commitment,
    point: &[E],
    value: E,
    proof: &[u8],
    backend: VerifyBackend,
    table: Option<&BottomTable<'_, C>>,
) -> Result<Verification> {
    verify_inner(
        pp,
        commitment,
        point,
        value,
        proof,
        backend,
        table,
        false,
        Kernel::select(false),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn verify_audited<const C: u64>(
    pp: &Params<C>,
    commitment: &Commitment,
    point: &[E],
    value: E,
    proof: &[u8],
    backend: VerifyBackend,
    table: Option<&BottomTable<'_, C>>,
) -> Result<Verification> {
    verify_inner(
        pp,
        commitment,
        point,
        value,
        proof,
        backend,
        table,
        true,
        Kernel::select(false),
    )
}

#[cfg(test)]
pub(crate) fn verify_with_kernel<const C: u64>(
    pp: &Params<C>,
    commitment: &Commitment,
    point: &[E],
    value: E,
    proof: &[u8],
    kernel: Kernel,
) -> Result<Verification> {
    verify_inner(
        pp,
        commitment,
        point,
        value,
        proof,
        VerifyBackend::Baseline,
        None,
        false,
        kernel,
    )
}

#[allow(clippy::too_many_arguments)]
fn verify_inner<const C: u64>(
    pp: &Params<C>,
    commitment: &Commitment,
    point: &[E],
    value: E,
    proof: &[u8],
    backend: VerifyBackend,
    table: Option<&BottomTable<'_, C>>,
    audit: bool,
    kernel: Kernel,
) -> Result<Verification> {
    let table = if backend.uses_table() {
        Some(
            table
                .filter(|t| t.matches(pp))
                .ok_or("missing or mismatched public table")?,
        )
    } else {
        None
    };
    let batched = backend.batch_merkle() && merkle_batch::available();
    let mut stats = Verification {
        audit: audit.then(VerificationAudit::default),
        ..Verification::default()
    };
    let t = VerifyClock::now();
    if point.len() != pp.profile.bits as usize
        || !value.canonical::<C>()
        || point
            .iter()
            .chain(&commitment.binding)
            .any(|x| !x.canonical::<C>())
    {
        return Err("noncanonical statement");
    }
    let mut r = Reader(proof);
    stats.decode += t.elapsed();
    let t = VerifyClock::now();
    let mut tr = Transcript::new(pp);
    let mut root = commitment.root;
    let mut z = bind(&mut tr, 0, &root, point.len());
    tr.elems(BIND_ANSWERS, 0, &commitment.binding);
    z.push(point.to_vec());
    let mut statement = point.to_vec();
    statement.push(value);
    tr.elems(STATEMENT, 0, &statement);
    let g = tr.draw(INITIAL_BATCH, 0, 3);
    stats.fiats_shamir += t.elapsed();
    let t = VerifyClock::now();
    let mut mu = combine::<C>(&g, &[commitment.binding[0], commitment.binding[1], value]);
    let mut points: Vec<_> = z
        .into_iter()
        .zip(g)
        .map(|(point, weight)| PointTerm {
            point,
            weight,
            start: 0,
        })
        .collect();
    let mut batches = Vec::new();
    let mut betas = Vec::new();
    let mut y = [E::ZERO; 256];
    stats.scalar += t.elapsed();

    for i in 0..pp.profile.rounds() {
        let mut alphas = Vec::with_capacity(4);
        let folded = pp.profile.folds_through(i);
        for j in pp.profile.fold_range(i) {
            let t = VerifyClock::now();
            let fp = challenge_points(&mut tr, FOLD_POINTS, j, 4, point.len() - j - 1);
            stats.fiats_shamir += t.elapsed();
            let t = VerifyClock::now();
            let es = r.elems::<C, 10>()?;
            stats.decode += t.elapsed();
            let t = VerifyClock::now();
            tr.elems(FOLD_ANSWERS, j, &es);
            let alpha = tr.draw(FOLD_CHALLENGE, j, 1)[0];
            let batch = tr.draw(FOLD_BATCH, j, 5);
            stats.fiats_shamir += t.elapsed();
            let t = VerifyClock::now();
            let s = Scan {
                a: es[..4].try_into().unwrap(),
                b: es[4..8].try_into().unwrap(),
                h0: es[8],
                h2: es[9],
            };
            mu = advance::<C>(mu, s, alpha, &batch);
            scale_terms::<C>(&mut points, &mut batches, j, Some(alpha), batch[0]);
            points.extend(
                fp.into_iter()
                    .zip(&batch[1..])
                    .map(|(point, &weight)| PointTerm {
                        point,
                        weight,
                        start: j + 1,
                    }),
            );
            alphas.push(alpha);
            stats.scalar += t.elapsed();
        }
        let t = VerifyClock::now();
        let beta = eq_table::<C>(&alphas);
        stats.scalar += t.elapsed();
        let sw = if i + 1 == pp.profile.rounds() {
            let t = VerifyClock::now();
            y = r.elems::<C, 256>()?;
            stats.decode += t.elapsed();
            let t = VerifyClock::now();
            tr.elems(TAIL, i, &y);
            stats.fiats_shamir += t.elapsed();
            None
        } else {
            let t = VerifyClock::now();
            let next = r.digest()?;
            let answers = r.elems::<C, 2>()?;
            stats.decode += t.elapsed();
            let t = VerifyClock::now();
            let z = bind(&mut tr, i + 1, &next, point.len() - folded);
            tr.elems(BIND_ANSWERS, i + 1, &answers);
            stats.fiats_shamir += t.elapsed();
            Some((next, answers, z))
        };
        let t = VerifyClock::now();
        let nonce = r.nonce()?;
        stats.decode += t.elapsed();
        let t = VerifyClock::now();
        if !tr.pow(i).valid(nonce, pp.profile.pow) {
            return Err("invalid nonce");
        }
        stats.proof_of_work += t.elapsed();
        let t = VerifyClock::now();
        let (q, unique) = geometry(pp, &mut tr, i, nonce);
        let n = pp.profile.leaves(i);
        stats.query_layout += t.elapsed();
        let t = VerifyClock::now();
        let layout = batched.then(|| merkle::BatchLayout::new(n, &unique));
        let count = layout
            .as_ref()
            .map_or_else(|| merkle::schedule(n, &unique).len(), |l| l.siblings);
        let layout_time = t.elapsed();
        stats.merkle += layout_time;
        let t = VerifyClock::now();
        let paths = r.paths::<C>(pp.profile.leaf_words(i), unique.len(), count)?;
        stats.decode += t.elapsed();
        let t = VerifyClock::now();
        let mut detail = merkle::AuthMetrics {
            layout_time,
            ..Default::default()
        };
        let details = stats.audit.is_some().then_some(&mut detail);
        let recovered = if let Some(layout) = &layout {
            merkle::check_batch::<C>(
                pp.profile.leaf_words(i),
                i,
                layout,
                &paths,
                &root,
                true,
                details,
            )?
        } else {
            merkle::check_legacy::<C>(pp.profile, i, &unique, &paths, &root, details)?
        };
        stats.merkle += t.elapsed();
        if let Some(a) = &mut stats.audit {
            detail.leaves = unique.len();
            detail.siblings = paths.nodes.len();
            assert_eq!(
                detail.batches.iter().sum::<usize>(),
                detail.leaves + detail.siblings - 1
            );
            let mut hasher = blake3::Hasher::new();
            for node in &paths.nodes {
                hasher.update(node);
            }
            a.trees.push(TreeAudit {
                root: recovered,
                unique: unique.clone(),
                sibling_stream: *hasher.finalize().as_bytes(),
                metrics: detail,
                simd: batched,
            });
        }
        let t = VerifyClock::now();
        let values = queried_values::<C>(&paths, pp.profile.leaf_words(i), &q, &unique, &beta);
        stats.scalar += t.elapsed();
        if let Some((next, answers, z)) = sw {
            let t = VerifyClock::now();
            let g = tr.draw(QUERY_BATCH, i, 3 + q.len());
            stats.fiats_shamir += t.elapsed();
            let t = VerifyClock::now();
            scale_terms::<C>(&mut points, &mut batches, 0, None, g[0]);
            let mut claims = vec![mu, answers[0], answers[1]];
            claims.extend_from_slice(&values);
            mu = combine::<C>(&g, &claims);
            points.extend(
                z.into_iter()
                    .zip(&g[1..3])
                    .map(|(point, &weight)| PointTerm {
                        point,
                        weight,
                        start: folded,
                    }),
            );
            batches.push(QueryTerms {
                q,
                w: Some(g[3..].to_vec()),
                values,
            });
            root = next;
            stats.scalar += t.elapsed();
        } else {
            batches.push(QueryTerms { q, w: None, values });
        }
        if i != 0 {
            betas.push(beta);
        }
    }

    let t = VerifyClock::now();
    r.finish()?;
    stats.decode += t.elapsed();
    let t = VerifyClock::now();
    let base = code::encode_tail(pp, &y, kernel);
    stats.bottom_encode += t.elapsed();
    let t = VerifyClock::now();
    let grouped = if backend.grouped() {
        let qs: Vec<_> = batches.iter().map(|b| b.q.as_slice()).collect();
        let detail = stats.audit.as_mut().map(|a| {
            a.history.resize_with(qs.len(), HistoryMetrics::default);
            a.history.as_mut_slice()
        });
        Some(history::grouped(
            pp, &base, &betas, &qs, kernel, table, detail,
        ))
    } else {
        None
    };
    let mut tail = grouped.is_none().then(|| Tail::new(pp, base, &betas));
    let mut sum = E::ZERO;
    for (i, b) in batches.iter().enumerate() {
        let mut query_trace = Vec::new();
        for (a, &j) in b.q.iter().enumerate() {
            let expected = if let Some(t) = &mut tail {
                t.query(i, j)
            } else {
                grouped.as_ref().unwrap()[i][a]
            };
            if stats.audit.is_some() {
                query_trace.push((j, expected));
            }
            if let Some(w) = &b.w {
                sum = sum.add::<C>(w[a].mul::<C>(expected));
            } else if expected != b.values[a] {
                return Err("final codeword mismatch");
            }
        }
        if let Some(a) = &mut stats.audit {
            a.queries.push(query_trace);
        }
    }
    if let Some(a) = &mut stats.audit {
        a.history_sum = sum;
    }
    stats.bottom_and_history += t.elapsed();
    let t = VerifyClock::now();
    let planes = std::array::from_fn(|i| std::array::from_fn(|j| y[j].0[i]));
    for p in points {
        let v = kernel.tail_value::<C>(&y, &planes, &p.point[point.len() - 8 - p.start..]);
        sum = sum.add::<C>(v.mul::<C>(p.weight));
    }
    if sum != mu {
        return Err("final sumcheck mismatch");
    }
    stats.tail_inner_product += t.elapsed();
    if let Some(a) = &mut stats.audit {
        a.final_sum = sum;
        a.claim = mu;
    }
    Ok(stats)
}
