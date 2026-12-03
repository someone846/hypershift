mod benchmark_inputs;

use clap::{Parser, Subcommand, ValueEnum};
use hypershift::{
    BottomTable, E, GOLD, Metrics, Options, P64, Params, Profile, Verification, VerificationAudit,
    VerifyBackend, commit, field::modulus, open, params::SEED, peak_rss_kib, read_instance, verify,
    write_instance,
};
use hypershift::{verify_audited, verify_with_backend};
use rayon::{ThreadPoolBuilder, prelude::*};
use std::{
    error::Error,
    fmt::Write,
    fs,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

#[derive(Clone, Copy, ValueEnum, Debug)]
enum Domain {
    P64,
    Gold,
}
impl Domain {
    fn name(self) -> &'static str {
        match self {
            Self::P64 => "p64",
            Self::Gold => "gold",
        }
    }
}
#[derive(Parser)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    Prove {
        #[arg(long, value_enum, default_value = "p64")]
        domain: Domain,
        #[arg(long, default_value_t = 28)]
        bits: u8,
        #[arg(long, default_value_t = 20)]
        pow: u8,
        #[arg(long, default_value_t = 8)]
        threads: usize,
        #[arg(long, default_value_t = 10)]
        height: u8,
        #[arg(long, default_value_t = 1)]
        sample: u64,
        #[arg(long)]
        separated: bool,
        #[arg(long)]
        scalar: bool,
        #[arg(long, default_value_t = 30)]
        verify_reps: usize,
        #[arg(long)]
        out: PathBuf,
    },
    Verify {
        file: PathBuf,
        #[arg(long)]
        samples: Option<PathBuf>,
        #[arg(long, value_enum)]
        backend: Option<VerifyBackend>,
        #[arg(long)]
        audit: Option<PathBuf>,
    },
}

fn ms(x: Duration) -> f64 {
    x.as_secs_f64() * 1e3
}
fn checked<T>(r: hypershift::Result<T>) -> std::io::Result<T> {
    r.map_err(std::io::Error::other)
}

fn sample_data<const C: u64>(bits: u8, seed: u64) -> (Vec<u64>, Vec<E>) {
    let point = benchmark_inputs::point(bits, seed, modulus::<C>())
        .into_iter()
        .map(E)
        .collect();
    let data = (0..1usize << bits)
        .into_par_iter()
        .map(|j| benchmark_inputs::message(j, seed, modulus::<C>()))
        .collect();
    (data, point)
}

fn verify_row(j: usize, t: Duration, s: &Verification) -> String {
    let values = [
        ms(t),
        ms(s.decode),
        ms(s.fiats_shamir),
        ms(s.proof_of_work),
        ms(s.query_layout),
        ms(s.merkle),
        ms(s.scalar),
        ms(s.bottom_encode),
        ms(s.bottom_and_history),
        ms(s.tail_inner_product),
    ];
    format!("{j},{}\n", values.map(|v| format!("{v:.6}")).join(","))
}

fn timed_verifications(
    count: usize,
    mut run: impl FnMut() -> std::io::Result<Verification>,
) -> std::io::Result<(String, f64, f64)> {
    let mut csv = String::from(
        "repetition,verify_ms,decode_ms,fs_ms,pow_ms,query_layout_ms,merkle_ms,scalar_ms,bottom_encode_ms,history_ms,tail_inner_product_ms\n",
    );
    for _ in 0..5 {
        run()?;
    }
    let mut times = Vec::with_capacity(count);
    for j in 0..count {
        let t = Instant::now();
        let stats = run()?;
        let elapsed = t.elapsed();
        times.push(elapsed);
        csv.push_str(&verify_row(j, elapsed, &stats));
    }
    times.sort_unstable();
    let median = (ms(times[(count - 1) / 2]) + ms(times[count / 2])) / 2.0;
    let p95 = ms(times[(count * 95).div_ceil(100) - 1]);
    Ok((csv, median, p95))
}

#[allow(clippy::too_many_arguments)]
fn prove<const C: u64>(
    domain: Domain,
    bits: u8,
    pow: u8,
    threads: usize,
    height: u8,
    sample: u64,
    separated: bool,
    scalar: bool,
    verify_reps: usize,
    out: &Path,
) -> Result<(), Box<dyn Error>> {
    if threads == 0 || verify_reps == 0 {
        return Err("positive threads and verify reps required".into());
    }
    fs::create_dir_all(out)?;
    let pool = ThreadPoolBuilder::new().num_threads(threads).build()?;
    let profile = Profile { bits, pow };
    let t = Instant::now();
    let pp = checked(Params::<C>::setup(profile, SEED))?;
    let setup = t.elapsed();
    // Warm code and worker threads on a complete small transcript.
    let small = checked(Params::<C>::setup(Profile { bits: 12, pow: 0 }, SEED))?;
    pool.install(|| -> std::io::Result<()> {
        let (v, z) = sample_data::<C>(12, 0);
        let mut m = Metrics::default();
        let opt = Options {
            height,
            fused: !separated,
            scalar,
        };
        let (c, p) = checked(commit(&small, v, opt, &mut m))?;
        let proof = checked(open(&small, p, &z, &mut m))?;
        checked(verify(&small, &c, &z, proof.value, &proof.to_bytes()))?;
        Ok(())
    })?;
    let (message, point) = pool.install(|| sample_data::<C>(bits, sample));

    eprintln!("{domain:?} 2^{bits} threads={threads} height={height} sample={sample} Commit");
    let mut m = Metrics::default();
    let t = Instant::now();
    let (c, p) = checked(pool.install(|| {
        commit(
            &pp,
            message,
            Options {
                height,
                fused: !separated,
                scalar,
            },
            &mut m,
        )
    }))?;
    let commit_time = t.elapsed();
    eprintln!("Commit {:.3} s, Open", commit_time.as_secs_f64());
    let t = Instant::now();
    let proof = checked(pool.install(|| open(&pp, p, &point, &mut m)))?;
    let open_time = t.elapsed();
    let t = Instant::now();
    let bytes = proof.to_bytes();
    let commitment_bytes = c.to_bytes().len();
    let ser = t.elapsed();
    let path = out.join("instance.bin");
    write_instance(&path, &pp, &c, &point, proof.value, &bytes)?;
    let read_start = Instant::now();
    let disk = fs::read(&path)?;
    let read = read_start.elapsed();
    let envelope_start = Instant::now();
    let instance = checked(read_instance::<C>(&disk))?;
    let envelope = envelope_start.elapsed();

    let (verification, median, p95) = timed_verifications(verify_reps, || {
        checked(verify(
            &instance.pp,
            &instance.commitment,
            &instance.point,
            instance.value,
            &instance.proof,
        ))
    })?;
    fs::write(out.join("verify.csv"), verification)?;
    let rss = peak_rss_kib();
    let mut row = String::from(
        "domain,bits,threads,pow,height,sample,fused,scalar,commit_bytes,proof_bytes,total_bytes,commit_ms,open_ms,serialize_ms,verify_median_ms,verify_p95_ms,rss_kib,setup_ms,disk_read_ms,envelope_ms,encoding_ms,initial_root_ms,claim_ms,commit_state_bytes,dense_weight_bytes,scan_passes,verify_reps,scan_cumulative_hwm_kib\n",
    );
    writeln!(
        row,
        "{},{bits},{threads},{pow},{height},{sample},{},{scalar},{commitment_bytes},{},{},{:.6},{:.6},{:.6},{median:.6},{p95:.6},{rss},{:.6},{:.6},{:.6},{:.6},{:.6},{:.6},{},{},{},{verify_reps},{}",
        domain.name(),
        !separated,
        bytes.len(),
        bytes.len() + commitment_bytes,
        ms(commit_time),
        ms(open_time),
        ms(ser),
        ms(setup),
        ms(read),
        ms(envelope),
        ms(m.encoding),
        ms(m.initial_root),
        ms(m.claim),
        m.commit_state_bytes,
        m.dense_weight_bytes,
        m.scan_passes,
        m.scan_peak_rss_kib
    )?;
    fs::write(out.join("run.csv"), row)?;
    let mut paths = String::from(
        "round,leaves,subtree_height,upper_edges,queries,unique,hit_subtrees,recomputed_leaves,recomputed_hashes,auth_nodes,upper_bytes,native_bytes,opening_ms,binding_ms,next_refresh_ms,next_root_ms,pow_ms,attempts\n",
    );
    for (i, p) in m.paths.iter().enumerate() {
        let n = profile.leaves(i);
        writeln!(
            paths,
            "{i},{n},{},{},{},{},{},{},{},{},{},{},{:.6},{:.6},{:.6},{:.6},{:.6},{}",
            p.height,
            n.ilog2() - p.height as u32,
            profile.queries(i),
            p.unique,
            p.hit,
            p.rebuilt_leaves,
            p.rebuilt_hashes,
            p.auth_nodes,
            p.upper_bytes,
            p.native_bytes,
            ms(p.time),
            ms(m.binding[i]),
            ms(*m.refresh.get(i).unwrap_or(&Duration::ZERO)),
            ms(*m.root.get(i).unwrap_or(&Duration::ZERO)),
            ms(m.pow[i]),
            m.attempts[i]
        )?;
    }
    fs::write(out.join("merkle.csv"), paths)?;
    let mut rounds = String::from(
        "binary_round,scan_ms,message_fold_ms,initial_weights_ms,fold_and_fingerprint_weights_ms,switch_query_weights_ms\n",
    );
    for j in 0..bits as usize - 8 {
        writeln!(
            rounds,
            "{j},{:.6},{:.6},{:.6},{:.6},{:.6}",
            ms(m.scans[j]),
            ms(m.folds[j]),
            if j == 0 { ms(m.weight_updates[0]) } else { 0.0 },
            ms(m.weight_updates[j + 1]),
            ms(*m.query_weights.get(j / 4).unwrap_or(&Duration::ZERO))
                * if j + 1 == profile.folds_through(j / 4) {
                    1.0
                } else {
                    0.0
                }
        )?;
    }
    fs::write(out.join("fold.csv"), rounds)?;
    eprintln!(
        "Open {:.3} s, verify median {:.3} ms, {} B",
        open_time.as_secs_f64(),
        median,
        bytes.len()
    );
    Ok(())
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|a| format!("{a:02x}")).collect()
}

fn write_audit(path: &Path, audit: VerificationAudit) -> std::io::Result<()> {
    let mut t = String::from(
        "tree,leaves,siblings,internal,levels,scalar_tail_items,partial_lanes,layout_ms,hash_ms,root,sibling_stream,indices\n",
    );
    let format_list = |values: &[usize]| {
        values
            .iter()
            .map(ToString::to_string)
            .collect::<Vec<_>>()
            .join("/")
    };
    for (i, tree) in audit.trees.iter().enumerate() {
        let m = &tree.metrics;
        let counts = std::iter::once(m.leaves).chain(m.batches.iter().copied());
        let scalar_tail: usize = if tree.simd {
            counts.clone().map(|n| n % 16).filter(|&r| r < 4).sum()
        } else {
            0
        };
        let partial: usize = if tree.simd {
            counts.map(|n| n % 16).sum()
        } else {
            0
        };
        writeln!(
            &mut t,
            "{i},{},{},{},{},{scalar_tail},{partial},{:.6},{:.6},{},{},{}",
            m.leaves,
            m.siblings,
            m.batches.iter().sum::<usize>(),
            format_list(&m.batches),
            ms(m.layout_time),
            ms(m.hash_time),
            hex(&tree.root),
            hex(&tree.sibling_stream),
            format_list(&tree.unique)
        )
        .unwrap();
    }
    fs::write(path.with_extension("trees.csv"), t)?;
    let mut h = String::from(
        "layer,direct,requested,unique,parents,columns_per_parent_histogram,expand_ms,group_ms,derive_ms,contract_ms,refill_ms\n",
    );
    for (i, m) in audit.history.iter().enumerate() {
        writeln!(
            &mut h,
            "{i},{},{},{},{},{},{:.6},{:.6},{:.6},{:.6},{:.6}",
            m.direct,
            m.requested,
            m.unique,
            m.parents,
            format_list(&m.columns_per_parent),
            ms(m.expand),
            ms(m.grouping),
            ms(m.derive),
            ms(m.contraction),
            ms(m.refill)
        )
        .unwrap();
    }
    fs::write(path.with_extension("history.csv"), h)?;
    let elem = |e: E| e.0.map(|x| format!("{x:016x}")).join("/");
    let mut q = String::from("tree,sample,index,value\n");
    for (tree, queries) in audit.queries.iter().enumerate() {
        for (sample, (index, value)) in queries.iter().enumerate() {
            writeln!(&mut q, "{tree},{sample},{index},{}", elem(*value)).unwrap();
        }
    }
    fs::write(path.with_extension("queries.csv"), q)?;
    fs::write(
        path.with_extension("claim.csv"),
        format!(
            "history,final,claim\n{},{},{}\n",
            elem(audit.history_sum),
            elem(audit.final_sum),
            elem(audit.claim)
        ),
    )
}

fn disk_verify<const C: u64>(
    bytes: &[u8],
    samples: Option<&Path>,
    backend: Option<VerifyBackend>,
    audit: Option<&Path>,
    disk_read: Duration,
) -> Result<(), Box<dyn Error>> {
    let start = Instant::now();
    let i = checked(read_instance::<C>(bytes))?;
    let envelope = start.elapsed();
    let backend = backend.unwrap_or_else(|| VerifyBackend::default_for(i.pp.profile()));
    let start = Instant::now();
    let table = backend.uses_table().then(|| BottomTable::new(&i.pp));
    let table_setup = start.elapsed();
    let run = || {
        checked(verify_with_backend(
            &i.pp,
            &i.commitment,
            &i.point,
            i.value,
            &i.proof,
            backend,
            table.as_ref(),
        ))
    };
    let t = Instant::now();
    run()?;
    let first = t.elapsed();
    if let Some(path) = samples {
        let (csv, median, p95) = timed_verifications(30, run)?;
        fs::write(path, csv)?;
        fs::write(
            path.with_extension("meta.csv"),
            format!(
                "proof_bytes,disk_read_ms,envelope_ms,table_setup_ms,table_bytes,first_verify_ms\n{},{:.6},{:.6},{:.6},{},{:.6}\n",
                i.proof.len(),
                ms(disk_read),
                ms(envelope),
                if table.is_some() {
                    ms(table_setup)
                } else {
                    0.0
                },
                table.as_ref().map_or(0, BottomTable::bytes),
                ms(first)
            ),
        )?;
        println!(
            "accepted {} proof bytes, median {:.3} ms, P95 {:.3} ms",
            i.proof.len(),
            median,
            p95
        );
    } else {
        println!(
            "accepted {} proof bytes in {:.3} ms",
            i.proof.len(),
            ms(first)
        );
    }
    if let Some(path) = audit {
        let verified = checked(verify_audited(
            &i.pp,
            &i.commitment,
            &i.point,
            i.value,
            &i.proof,
            backend,
            table.as_ref(),
        ))?;
        write_audit(path, verified.audit.unwrap())?;
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    match Cli::parse().command {
        Command::Verify {
            file,
            samples,
            backend,
            audit,
        } => {
            let t = Instant::now();
            let bytes = fs::read(file)?;
            let disk_read = t.elapsed();
            match bytes
                .get(8..16)
                .map(|p| u64::from_le_bytes(p.try_into().unwrap()))
            {
                Some(p) if p == modulus::<P64>() => disk_verify::<P64>(
                    &bytes,
                    samples.as_deref(),
                    backend,
                    audit.as_deref(),
                    disk_read,
                ),
                Some(p) if p == modulus::<GOLD>() => disk_verify::<GOLD>(
                    &bytes,
                    samples.as_deref(),
                    backend,
                    audit.as_deref(),
                    disk_read,
                ),
                _ => Err("invalid instance field".into()),
            }
        }
        Command::Prove {
            domain,
            bits,
            pow,
            threads,
            height,
            sample,
            separated,
            scalar,
            verify_reps,
            out,
        } => match domain {
            Domain::P64 => prove::<P64>(
                domain,
                bits,
                pow,
                threads,
                height,
                sample,
                separated,
                scalar,
                verify_reps,
                &out,
            ),
            Domain::Gold => prove::<GOLD>(
                domain,
                bits,
                pow,
                threads,
                height,
                sample,
                separated,
                scalar,
                verify_reps,
                &out,
            ),
        },
    }
}
