mod code;
pub mod field;
mod history;
mod merkle;
mod merkle_batch;
pub mod params;
mod pcs;
mod scan;
mod simd;
mod transcript;
mod wire;
pub use field::{E, GOLD, P64};
pub use history::BottomTable;
pub use params::{Params, Profile};
pub use pcs::{
    Commitment, Metrics, Opening, Options, Prover, Verification, VerificationAudit, VerifyBackend,
    commit, open, peak_rss_kib, verify, verify_audited, verify_with_backend,
};
pub use wire::{read_instance, write_instance};
pub type Result<T> = std::result::Result<T, &'static str>;

#[cfg(test)]
mod tests;
