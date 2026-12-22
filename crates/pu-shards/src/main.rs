use std::path::PathBuf;
use std::process::ExitCode;
use std::str::FromStr;

use clap::{Parser, Subcommand};
use pu_shards::{
    parse_layer_ranges, reassemble_model, split_model, verify_manifest_file, verify_stage_range,
    LayerRange, SplitOptions, DEFAULT_CHUNK_SIZE,
};

#[derive(Debug, Parser)]
#[command(
    name = "pu-shards",
    version,
    about = "BLAKE3 content-addressed safetensors shard splitter, verifier, and reassembler"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Split a Hugging Face safetensors model directory into immutable BLAKE3-verified shards.
    Split {
        /// Path to Hugging Face model directory (config.json + safetensors weights).
        #[arg(long)]
        input: PathBuf,

        /// Output directory for immutable shards, chunks.idx files, and manifest.json.
        #[arg(long)]
        output: PathBuf,

        /// Contiguous comma-separated half-open layer ranges covering [0, num_layers), e.g. 0-2,2-4.
        #[arg(long)]
        ranges: String,

        /// Deterministic chunk size in bytes (default: 1048576 = 1 MiB, max: 64 MiB).
        #[arg(long, default_value_t = DEFAULT_CHUNK_SIZE)]
        chunk_size: u32,

        /// Optional model identifier recorded in manifest.json (defaults to input directory name).
        #[arg(long)]
        model_id: Option<String>,
    },

    /// Verify all shards (or a single stage layer range) referenced by manifest.json fail-closed.
    Verify {
        /// Path to manifest.json.
        #[arg(long)]
        manifest: PathBuf,

        /// Optional stage layer range to verify, e.g. 0-2.
        #[arg(long)]
        stage_range: Option<String>,
    },

    /// Verify all shards and reassemble them into a single safetensors file byte-for-byte.
    Reassemble {
        /// Path to manifest.json.
        #[arg(long)]
        manifest: PathBuf,

        /// Output path for the reassembled safetensors file.
        #[arg(long)]
        output: PathBuf,
    },
}

fn run(cli: Cli) -> pu_shards::Result<()> {
    match cli.command {
        Commands::Split {
            input,
            output,
            ranges,
            chunk_size,
            model_id,
        } => {
            let parsed_ranges = parse_layer_ranges(&ranges)?;
            let mut opts = SplitOptions::new(input, output, parsed_ranges);
            opts.chunk_size = chunk_size;
            opts.model_id = model_id;

            let manifest = split_model(&opts)?;
            let total_bytes: u64 = manifest.shards.iter().map(|s| s.total_bytes).sum();
            println!(
                "split ok: model_id={} arch={} layers={} shards={} chunk_size={} total_bytes={}",
                manifest.model_id,
                manifest.architecture,
                manifest.num_layers,
                manifest.shards.len(),
                manifest.chunk_size,
                total_bytes
            );
            Ok(())
        }

        Commands::Verify {
            manifest,
            stage_range,
        } => {
            let report = if let Some(range_str) = stage_range {
                let range = LayerRange::from_str(&range_str)?;
                verify_stage_range(&manifest, range)?
            } else {
                verify_manifest_file(&manifest)?
            };
            println!(
                "verify ok: model_id={} shards={} chunks={} tensors={} total_bytes={}",
                report.model_id,
                report.verified_shards,
                report.verified_chunks,
                report.verified_tensors,
                report.total_bytes
            );
            Ok(())
        }

        Commands::Reassemble { manifest, output } => {
            let report = reassemble_model(&manifest, &output)?;
            println!(
                "reassemble ok: model_id={} tensors={} total_bytes={} blake3={}",
                report.model_id, report.tensor_count, report.total_bytes, report.blake3_hex
            );
            Ok(())
        }
    }
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("pu-shards error: {err}");
            ExitCode::FAILURE
        }
    }
}
