use std::fmt;
use std::path::PathBuf;
use std::process::ExitCode;
use std::str::FromStr;

use clap::{Parser, Subcommand};
use pu_shards::{
    parse_layer_ranges, reassemble_model, split_model, verify_manifest_file, verify_stage_range,
    LayerRange, ShardError, SplitOptions, DEFAULT_CHUNK_SIZE,
};

#[derive(Debug, Parser)]
#[command(
    name = "pu-shards",
    bin_name = "pu-shards",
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
                "split ok: layers={} shards={} chunk_size={} total_bytes={}",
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
                "verify ok: shards={} chunks={} tensors={} total_bytes={}",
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
                "reassemble ok: tensors={} total_bytes={} blake3={}",
                report.tensor_count, report.total_bytes, report.blake3_hex
            );
            Ok(())
        }
    }
}

// Some bounded decoders report their subcategory through serde's custom
// errors. Only emit literals from this list, never the matched input string.
fn decode_category(reason: &str, fallback: &'static str) -> &'static str {
    const CATEGORIES: &[&str] = &[
        "invalid UTF-8 in JSON",
        "JSON key: string length exceeds maximum",
        "source_metadata key length",
        "source_metadata value: string length exceeds maximum",
        "config.json string: string length exceeds maximum",
        "config.json architectures array length exceeds",
        "weight_map tensor name: string length exceeds maximum",
        "weight_map tensor count exceeds",
        "weight_map expanded memory budget",
        "metadata entry count exceeds",
        "duplicate JSON key",
        "manifest expanded memory budget",
        "expected_tensors must be strictly sorted by unique name",
        "tensor descriptor memory budget",
        "tensor rank exceeds maximum",
        "conflicting source metadata values",
        "unexpected extra tensor",
        "missing required tensor",
    ];
    CATEGORIES
        .iter()
        .copied()
        .find(|s| reason.starts_with(s))
        .unwrap_or(fallback)
}

/// Only fixed categories and numeric context cross the CLI logging boundary.
/// In particular, neither Display nor Debug on ShardError is safe here.
struct Diagnostic<'a>(&'a ShardError);

impl fmt::Display for Diagnostic<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        use ShardError::*;
        let category = match self.0 {
            Io { .. } => "I/O error",
            Json { source, .. } => {
                let category = decode_category(&source.to_string(), "invalid JSON");
                return write!(
                    f,
                    "{category} (line {} column {})",
                    source.line(),
                    source.column()
                );
            }
            InvalidSafetensorsHeader(reason) => {
                decode_category(reason, "invalid safetensors header")
            }
            HeaderTooLarge { size, max } => {
                return write!(f, "header size {size} exceeds maximum {max}")
            }
            FileTooLarge { size, max, .. } => {
                return write!(f, "file size {size} exceeds maximum {max}")
            }
            MemoryLimitExceeded {
                requested_bytes,
                context,
            } => {
                let budget = match *context {
                    "split planning memory budget" | "split staging memory budget" => {
                        "split memory budget"
                    }
                    _ => "memory budget",
                };
                return write!(
                    f,
                    "{budget}: memory allocation of {requested_bytes} bytes failed"
                );
            }
            AlreadyExists(_) => "immutable path already exists",
            PayloadIntegrityMismatch { .. } => "payload integrity mismatch",
            InvalidTensorBounds { .. } => "invalid tensor bounds",
            OverlappingTensorData { .. } => "overlapping or non-contiguous tensor data",
            TensorByteLengthMismatch { .. } => "tensor byte length mismatch",
            TensorRankTooLarge { .. } => "tensor rank exceeds maximum",
            UnknownDtype(_) => "unknown safetensors dtype",
            ArithmeticOverflow(_) => "arithmetic overflow",
            InvalidLayerRanges(_) => "invalid layer ranges",
            UnclassifiedTensor(_) => "unclassified tensor",
            DuplicateTensor(_) => "duplicate tensor",
            LayerOutOfRange { .. } => "layer out of range",
            InvalidChunkSize { .. } => "invalid chunk size",
            UnsafePath { .. } => "unsafe relative path",
            DuplicateShardPath(_) => "duplicate shard path",
            SymlinkNotAllowed(_) => "symlink not allowed",
            NotARegularFile(_) => "non-regular file",
            FileSizeMismatch { .. } => "file size mismatch",
            ChunksIndexMismatch { .. } => "chunks index size mismatch",
            ChunkHashMismatch { chunk_index, .. } => {
                return write!(f, "chunk hash mismatch: chunk {chunk_index}")
            }
            MerkleRootMismatch { .. } => "Merkle root mismatch",
            InvalidMerkleProof { .. } => "invalid Merkle proof",
            TensorListMismatch { details, .. } => {
                decode_category(details, "tensor completeness mismatch")
            }
            ManifestValidation(reason) => decode_category(reason, "manifest validation failed"),
            BinaryCodec(_) => "binary manifest codec error",
            StageRangeNotFound { .. } => "stage range not found",
            InvalidConfig(reason) => {
                return write!(
                    f,
                    "invalid model config: {}",
                    decode_category(reason, "invalid field")
                )
            }
            UnsupportedPlatform(_) => "unsupported platform",
        };
        f.write_str(category)
    }
}

fn main() -> ExitCode {
    let cli = match Cli::try_parse() {
        Ok(cli) => cli,
        Err(err) if !err.use_stderr() => err.exit(), // help or version
        Err(_) => {
            eprintln!("pu-shards error: invalid arguments; use --help");
            return ExitCode::from(2);
        }
    };
    match run(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("pu-shards error: {}", Diagnostic(&err));
            ExitCode::FAILURE
        }
    }
}
