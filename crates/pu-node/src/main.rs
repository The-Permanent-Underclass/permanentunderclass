#![forbid(unsafe_code)]

use clap::{Args, Parser, Subcommand, ValueEnum};
use pu_client::{ClientError, Result};
use pu_net::LoopbackProxyAddr;
use pu_shards::LayerRange;
use std::{path::PathBuf, process::ExitCode};

#[allow(dead_code)]
mod admission {
    // Preserve pu-client's capacity and identity checks for both verifier
    // placements. Only the Tor variant can reach the network dialer.
    mod pu_net {
        pub use crate::replay::Endpoint as OnionV3Addr;
        pub use ::pu_net::PeerId;
    }
    include!("../../pu-client/src/model.rs");
}
mod client;
mod donor;
mod model;
mod pilot;
mod replay;
#[cfg(test)]
mod tests;
mod verify;
include!(concat!(env!("OUT_DIR"), "/bindings.rs"));
use admission::{Boundary, Donor, LocalModel, Manifest, SamplerState, StagePool};
use client::embedded_row;
use journal::{CommitJournal, Snapshot};
use pu_supervisor::node as worker;

type Fallible<T> = std::result::Result<T, Box<dyn std::error::Error>>;
fn random<const N: usize>() -> Result<[u8; N]> {
    let mut bytes = [0; N];
    getrandom::fill(&mut bytes).map_err(|_| ClientError::Runtime)?;
    Ok(bytes)
}

#[derive(Parser)]
#[command(about = "Pinned Tor inference for verified PU01 stages")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    Donor(DonorArgs),
    Client(Client),
    Pilot(Pilot),
}

#[derive(Args)]
struct Common {
    #[arg(long)]
    manifest: PathBuf,
    /// Digest-bound HF config (default: config.json next to the manifest).
    #[arg(long)]
    config: Option<PathBuf>,
    #[arg(long)]
    identity_key: PathBuf,
    #[arg(long)]
    tor_socks: LoopbackProxyAddr,
    #[arg(long, default_value = "python3")]
    worker_python: PathBuf,
}

#[derive(Args)]
struct DonorArgs {
    #[command(flatten)]
    common: Common,
    #[arg(long)]
    stage_range: LayerRange,
    /// Pinned client Ed25519 public key (hex), or identity-key with extension .client.
    #[arg(long)]
    client_pubkey: Option<String>,
    #[arg(long)]
    tor_control: LoopbackProxyAddr,
    #[arg(long)]
    tor_cookie: PathBuf,
    #[arg(long, default_value_t = 4 << 30)]
    max_rss_bytes: u64,
    #[arg(long, default_value_t = 120000)]
    max_wall_ms: u64,
    #[arg(long)]
    scratch_root: PathBuf,
    #[arg(long)]
    peer_descriptor_out: PathBuf,
}

#[derive(Clone, Copy, PartialEq, ValueEnum)]
enum Mode {
    Exact,
    Spot,
}

#[derive(Args)]
struct Client {
    #[command(flatten)]
    common: Common,
    #[arg(long)]
    route_plan: PathBuf,
    #[arg(long)]
    journal: PathBuf,
    #[arg(long, conflicts_with = "prompt_file")]
    prompt_ids: Option<String>,
    /// UTF-8 text when tokenizer.json exists, otherwise CSV token IDs.
    #[arg(long)]
    prompt_file: Option<PathBuf>,
    #[arg(long, value_parser=clap::value_parser!(u32).range(1..))]
    max_new_tokens: u32,
    #[arg(long, value_enum, default_value = "exact")]
    verify_mode: Mode,
    #[arg(long, default_value_t = 0.1)]
    spot_prob: f64,
    #[arg(long, default_value_t = 0)]
    tier: u8,
    #[arg(long)]
    acknowledge_tier0_warning: bool,
    #[arg(long, default_value_t = 10000, value_parser=clap::value_parser!(u64).range(1..=120000))]
    rpc_timeout_ms: u64,
    /// Resume a journal after acknowledging this many generated tokens.
    #[arg(long)]
    resume_from: Option<usize>,
    #[arg(long, hide = true)]
    pilot_trial: Option<pilot::Trial>,
}

#[derive(Args)]
struct Pilot {
    #[arg(long)]
    work_dir: PathBuf,
    #[arg(long)]
    out_report: PathBuf,
    #[arg(long)]
    live_tor: bool,
    /// Complete four-arm trials, limited by the fleet's replay protection budget.
    #[arg(long, default_value_t = 1, value_parser=clap::value_parser!(u32).range(1..=pilot::trial_limit(donor::MAX_SESSIONS) as i64))]
    trials: u32,
}

const WARNING: &str = "In standard mode (Tier 0), volunteers may be able to infer your prompt from Stage-0 embeddings. Keep sensitive text out of this mode. Confidential mode (Tier 1) requires attested hardware; if unavailable, your request stops.";

fn run() -> Fallible<()> {
    // This limit also covers exec'd local boundary processes. Never leave a
    // plaintext journal, prompt or identity seed in a crash dump.
    use rustix::process::{setrlimit, Resource, Rlimit};
    setrlimit(
        Resource::Core,
        Rlimit {
            current: Some(0),
            maximum: Some(0),
        },
    )?;
    // Tier rejection does not depend on a readable manifest, a usable proxy,
    // or even a complete route. Never ask for more input in this mode.
    let mut args = std::env::args_os().skip(1);
    if args.next().as_deref() == Some("client".as_ref()) {
        while let Some(arg) = args.next() {
            if arg == "--tier=1"
                || (arg == "--tier" && args.next().as_deref() == Some("1".as_ref()))
            {
                return Err("CONFIDENTIAL_UNAVAILABLE".into());
            }
        }
    }
    // Do not echo parser diagnostics: arguments can contain a prompt or key.
    let cli = Cli::try_parse().map_err(|err| {
        if err.kind() == clap::error::ErrorKind::DisplayHelp {
            let _ = err.print();
            std::process::exit(0);
        }
        "INVALID_ARGUMENTS"
    })?;
    match cli.command {
        Command::Client(args) => {
            if args.tier != 0 {
                return Err("CONFIDENTIAL_UNAVAILABLE".into());
            }
            eprintln!("{WARNING}");
            if !args.acknowledge_tier0_warning {
                return Err("ACK_REQUIRED".into());
            }
            client::run(args)
        }
        Command::Donor(args) => donor::run(args),
        Command::Pilot(args) => pilot::run(args),
    }
}

fn main() -> ExitCode {
    std::panic::set_hook(Box::new(|_| eprintln!("ERR_INTERNAL")));
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            let code = match err.to_string().as_str() {
                "CONFIDENTIAL_UNAVAILABLE" => "CONFIDENTIAL_UNAVAILABLE",
                "ACK_REQUIRED" => "ACK_REQUIRED",
                "INVALID_ARGUMENTS" => "INVALID_ARGUMENTS",
                "ARITH_CLASS_MISMATCH" => "ERR_NODE_ARITH_CLASS_MISMATCH",
                "launch" => "ERR_LAUNCH",
                "worker" => "ERR_WORKER",
                "reference" => "ERR_REFERENCE",
                "client" => "ERR_CLIENT",
                "control aborted" => "ERR_CONTROL_ABORTED",
                "missed fault" | "unexpected failover" => "ERR_FAULT",
                "leak" => "ERR_LEAK",
                "journal" => "ERR_JOURNAL",
                "replay" => "ERR_REPLAY_EVIDENCE",
                "publication" => "ERR_PUBLICATION",
                "worker scan" => "ERR_WORKER_SCAN",
                "attempt" => "ERR_ATTEMPT",
                "exchange" => "ERR_IPC",
                "cut" => "ERR_CUT",
                "isolation" => "ERR_ISOLATION",
                _ => "ERR_NODE",
            };
            eprintln!("{{\"error\":\"{code}\"}}");
            ExitCode::FAILURE
        }
    }
}
