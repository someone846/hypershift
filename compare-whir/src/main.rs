use ark_ff::{AdditiveGroup, Field, Fp3, Fp3Config, MontFp, PrimeField, UniformRand};
#[path = "../../src/benchmark_inputs.rs"]
mod benchmark_inputs;
const GOLD: u64 = 0xffff_ffff_0000_0001;
use ark_std::rand::{
    SeedableRng,
    distributions::{Distribution, Standard},
    rngs::StdRng,
};
use rayon::ThreadPoolBuilder;
use std::sync::Arc;
use std::{error::Error, fs, path::Path, time::Instant};
use whir::{
    algebra::{
        embedding::Basefield,
        fields::{Field64, Field64_3},
        linear_form::{Evaluate, LinearForm, MultilinearExtension},
        ntt::{NTT, ReedSolomon},
    },
    bits::Bits,
    buffer::{Buffer, BufferOps, DefaultRs},
    cmdline_utils::AvailableHash,
    parameters::ProtocolParameters,
    protocols::{params::DecodingRegime, whir::Config},
    transcript::{Codec, DomainSeparator, Proof, ProverState, VerifierState, codecs::Empty},
};

// The same Goldilocks cubic basis as HyperShift. The base field and the
// 2-adic root are the WHIR definitions, since the field order is unchanged.
struct Gold7;
type MatchedField = Fp3<Gold7>;
impl Fp3Config for Gold7 {
    type Fp = Field64;
    const NONRESIDUE: Field64 = MontFp!("7");
    const FROBENIUS_COEFF_FP3_C1: &[Field64] = &[
        MontFp!("1"),
        MontFp!("18446744065119617025"),
        MontFp!("4294967295"),
    ];
    const FROBENIUS_COEFF_FP3_C2: &[Field64] = &[
        MontFp!("1"),
        MontFp!("4294967295"),
        MontFp!("18446744065119617025"),
    ];
    const TWO_ADICITY: u32 = 32;
    const QUADRATIC_NONRESIDUE_TO_T: Fp3<Self> =
        Fp3::new(MontFp!("5944137876247729999"), MontFp!("0"), MontFp!("0"));
    const TRACE_MINUS_ONE_DIV_TWO: &[u64] = &[0x80000002fffffffe, 0x80000002fffffffc, 0x7ffffffe];
}

fn parameters<F: Field<BasePrimeField = Field64> + Codec>(bits: u32) -> Config<Basefield<F>> {
    Config::<Basefield<F>>::new(
        1 << bits,
        &ProtocolParameters {
            security_level: 100,
            pow_bits: 20,
            initial_folding_factor: 4,
            folding_factor: 4,
            decoding_regime: DecodingRegime::Johnson,
            starting_log_inv_rate: 1,
            batch_size: 1,
            hash_id: AvailableHash::Blake3.hash_id(),
        },
    )
}

fn matched_point<F: Field<BasePrimeField = Field64>>(
    bits: u32,
    sample: u64,
) -> MultilinearExtension<F> {
    let point = benchmark_inputs::point(bits as u8, sample, GOLD)
        .into_iter()
        .map(|x| F::from_base_prime_field_elems(x.into_iter().map(Field64::from)).unwrap())
        .collect();
    MultilinearExtension::new(point)
}

fn inputs<F: Field<BasePrimeField = Field64>>(
    bits: u32,
    sample: u64,
    matched: bool,
) -> (Vec<Field64>, MultilinearExtension<F>) {
    if matched {
        let input = (0..1 << bits)
            .map(|j| Field64::from(benchmark_inputs::message(j, sample, GOLD)))
            .collect();
        return (input, matched_point(bits, sample));
    }
    let mut rng = StdRng::seed_from_u64(sample);
    let input: Vec<_> = (0..1 << bits).map(|_| Field64::rand(&mut rng)).collect();
    let form = MultilinearExtension::new((0..bits).map(|_| F::rand(&mut rng)).collect());
    (input, form)
}

fn measure<F: Field<BasePrimeField = Field64> + Codec>(
    bits: u32,
    sample: u64,
    threads: usize,
    path: &Path,
    matched: bool,
) -> Result<(), Box<dyn Error>>
where
    Standard: Distribution<F>,
{
    let pool = ThreadPoolBuilder::new().num_threads(threads).build()?;
    if matched {
        pool.install(warm::<F>)?;
    }
    let params = parameters::<F>(bits);
    let actual_pow = (0..=64)
        .find(|&x| params.check_max_pow_bits(Bits::new(f64::from(x))))
        .unwrap();
    eprintln!("{params}");
    let ds = DomainSeparator::protocol(&params)
        .session(&"HyperShift comparison, WHIR")
        .instance(&Empty);
    let (input, form) = inputs::<F>(bits, sample, matched);

    let start = Instant::now();
    let buf = if matched {
        Buffer::from(input)
    } else {
        Buffer::from(input.as_slice())
    };
    let mut tr = ProverState::new_std(&ds);
    let witness = pool.install(|| params.commit(&mut tr, &[&buf]));
    let commit = start.elapsed().as_secs_f64() * 1e3;
    let commitment_bytes = tr.proof_size();
    eprintln!("WHIR Commit {:.3} s, Open", commit / 1e3);
    let start = Instant::now();
    let value = pool.install(|| form.evaluate(params.embedding(), buf.to_slice()));
    pool.install(|| {
        let _ = params.prove(
            &mut tr,
            &[&buf],
            vec![&witness],
            vec![Box::new(form.clone()) as Box<dyn LinearForm<F>>],
            Buffer::from(vec![value]),
        );
    });
    let open = start.elapsed().as_secs_f64() * 1e3;
    let start = Instant::now();
    let proof = tr.proof();
    let size = proof.narg_string.len() + proof.hints.len();
    let mut wire = Vec::with_capacity(size + 8);
    wire.extend((proof.narg_string.len() as u64).to_le_bytes());
    wire.extend(&proof.narg_string);
    wire.extend(&proof.hints);
    let serialize = start.elapsed().as_secs_f64() * 1e3;
    fs::create_dir_all(path)?;
    fs::write(path.join("whir-proof.bin"), wire)?;
    verify_file(&params, &form, value, path, "verify.csv")?;
    let value_bytes: Vec<_> = value
        .to_base_prime_field_elements()
        .flat_map(|x| x.into_bigint().0[0].to_le_bytes())
        .collect();
    fs::write(path.join("claimed-value.bin"), value_bytes)?;

    let status = fs::read_to_string("/proc/self/status")?;
    let hwm = status
        .lines()
        .find(|l| l.starts_with("VmHWM:"))
        .and_then(|l| l.split_whitespace().nth(1))
        .unwrap_or("0");
    fs::write(
        path.join("run.csv"),
        format!(
            "bits,sample,threads,max_pow,commit_bytes,proof_bytes,total_bytes,commit_ms,open_ms,serialize_ms,rss_kib\n{bits},{sample},{threads},{actual_pow},{commitment_bytes},{},{size},{commit:.6},{open:.6},{serialize:.6},{hwm}\n",
            size - commitment_bytes
        ),
    )?;
    eprintln!("WHIR Open {:.3} s, verified {size} B", open / 1e3);
    Ok(())
}

fn warm<F: Field<BasePrimeField = Field64> + Codec>() -> Result<(), &'static str>
where
    Standard: Distribution<F>,
{
    let params = parameters::<F>(12);
    let ds = DomainSeparator::protocol(&params)
        .session(&"HyperShift comparison, WHIR warmup")
        .instance(&Empty);
    let (input, form) = inputs::<F>(12, 0, true);
    let buf = Buffer::from(input);
    let mut tr = ProverState::new_std(&ds);
    let witness = params.commit(&mut tr, &[&buf]);
    let value = form.evaluate(params.embedding(), buf.to_slice());
    let _ = params.prove(
        &mut tr,
        &[&buf],
        vec![&witness],
        vec![Box::new(form.clone()) as Box<dyn LinearForm<F>>],
        Buffer::from(vec![value]),
    );
    let proof = tr.proof();
    let mut vt = VerifierState::new_std(&ds, &proof);
    let c = params
        .receive_commitment(&mut vt)
        .map_err(|_| "warmup commit")?;
    let claim = params
        .verify(&mut vt, &[&c], &[value])
        .map_err(|_| "warmup proof")?;
    claim
        .verify([&form as &dyn LinearForm<_>])
        .map_err(|_| "warmup evaluation")?;
    vt.check_eof().map_err(|_| "warmup EOF")
}

fn verify_file<F: Field<BasePrimeField = Field64> + Codec>(
    params: &Config<Basefield<F>>,
    form: &MultilinearExtension<F>,
    value: F,
    path: &Path,
    csv: &str,
) -> Result<(), Box<dyn Error>> {
    let disk_start = Instant::now();
    let wire = fs::read(path.join("whir-proof.bin"))?;
    let disk_ms = disk_start.elapsed().as_secs_f64() * 1e3;
    let (head, wire) = wire.split_at_checked(8).ok_or("truncated file")?;
    let prefix: usize = u64::from_le_bytes(head.try_into()?).try_into()?;
    let ds = DomainSeparator::protocol(params)
        .session(&"HyperShift comparison, WHIR")
        .instance(&Empty);

    let v = || {
        #[cfg(feature = "verify-profile")]
        let profile = whir::verify_profile::Span::other();
        let (narg, hints) = wire.split_at_checked(prefix).ok_or("bad length")?;
        let proof = Proof {
            narg_string: narg.to_vec(),
            hints: hints.to_vec(),
            #[cfg(debug_assertions)]
            pattern: Vec::new(),
        };
        let mut vt = VerifierState::new_std(&ds, &proof);
        #[cfg(feature = "verify-profile")]
        drop(profile);
        let c = params
            .receive_commitment(&mut vt)
            .map_err(|_| "decode commitment")?;
        let final_claim = params
            .verify(&mut vt, &[&c], &[value])
            .map_err(|_| "verify proof")?;
        final_claim
            .verify([form as &dyn LinearForm<_>])
            .map_err(|_| "verify MLE")?;
        vt.check_eof().map_err(|_| "trailing bytes")
    };
    let verifier = ThreadPoolBuilder::new().num_threads(1).build()?;
    for _ in 0..5 {
        verifier.install(v)?;
    }
    let mut times =
        String::from("repetition,verify_ms,merkle_ms,algebra_ms,other_ms,disk_read_ms\n");
    for j in 0..30 {
        let (elapsed, merkle, algebra, other) = verifier.install(|| {
            #[cfg(feature = "verify-profile")]
            whir::verify_profile::start();
            let start = Instant::now();
            v()?;
            let elapsed = start.elapsed();
            #[cfg(feature = "verify-profile")]
            let [merkle, other] = whir::verify_profile::finish();
            #[cfg(not(feature = "verify-profile"))]
            let [merkle, other] = [std::time::Duration::ZERO; 2];
            Ok::<_, &str>((
                elapsed,
                merkle,
                elapsed.saturating_sub(merkle + other),
                other,
            ))
        })?;
        let ms = [elapsed, merkle, algebra, other].map(|x| x.as_secs_f64() * 1e3);
        times.push_str(&format!(
            "{j},{:.6},{:.6},{:.6},{:.6},{disk_ms:.6}\n",
            ms[0], ms[1], ms[2], ms[3]
        ));
    }
    fs::write(path.join(csv), times)?;

    Ok(())
}

fn register_matched_field() {
    NTT.insert(Arc::new(DefaultRs::<MatchedField>::new_from_fftfield())
        as Arc<dyn ReedSolomon<MatchedField>>);
}

fn matched_verify(bits: u32, sample: u64, path: &Path) -> Result<(), Box<dyn Error>> {
    register_matched_field();
    let params = parameters::<MatchedField>(bits);
    let form = matched_point(bits, sample);
    let bytes = fs::read(path.join("claimed-value.bin"))?;
    if bytes.len() != 24 {
        return Err("invalid claimed value length".into());
    }
    let mut coeffs = [Field64::ZERO; 3];
    for (word, coeff) in bytes.chunks_exact(8).zip(&mut coeffs) {
        let word = u64::from_le_bytes(word.try_into()?);
        if word >= GOLD {
            return Err("noncanonical claimed value".into());
        }
        *coeff = Field64::from(word);
    }
    let value = MatchedField::new(coeffs[0], coeffs[1], coeffs[2]);
    verify_file(&params, &form, value, path, "verify-pinned.csv")
}

fn main() -> Result<(), Box<dyn Error>> {
    let a: Vec<_> = std::env::args().collect();
    if a.len() == 5 && a[1] == "reverify" {
        let bits = a[2].parse()?;
        let sample = a[3].parse()?;
        let path = Path::new(&a[4]);
        let params = parameters::<Field64_3>(bits);
        let (input, form) = inputs::<Field64_3>(bits, sample, false);
        let value = form.evaluate(params.embedding(), &input);
        drop(input);
        return verify_file(&params, &form, value, path, "verify-single.csv");
    }
    if a.len() == 5 && a[1] == "matched-verify" {
        return matched_verify(a[2].parse()?, a[3].parse()?, Path::new(&a[4]));
    }
    if a.len() == 6 && a[1] == "matched" {
        register_matched_field();
        return measure::<MatchedField>(
            a[2].parse()?,
            a[3].parse()?,
            a[4].parse()?,
            Path::new(&a[5]),
            true,
        );
    }
    if a.len() != 5 {
        return Err("usage: hypershift-compare-whir <bits> <sample> <threads> <out> | reverify <bits> <sample> <out>".into());
    }
    measure::<Field64_3>(
        a[1].parse()?,
        a[2].parse()?,
        a[3].parse()?,
        Path::new(&a[4]),
        false,
    )
}
