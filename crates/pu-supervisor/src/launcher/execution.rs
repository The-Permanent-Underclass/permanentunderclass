use pu_sandbox::{ComputeDtype, GpuPolicy};
use std::ffi::OsString;

#[derive(Debug, Default, PartialEq)]
pub struct StageLaunchPlan {
    pub gpu: GpuPolicy,
    pub dtype: ComputeDtype,
}

impl StageLaunchPlan {
    pub fn parse(mut args: impl Iterator<Item = OsString>) -> Result<Self, &'static str> {
        let mut device = None;
        let mut dtype = None;
        let mut limit = None;
        while let Some(key) = args.next() {
            let value = args.next().ok_or("missing value")?;
            let value = value.to_str().ok_or("encoding")?;
            match key.to_str() {
                Some("--device") if device.is_none() => {
                    device = Some(if value == "cpu" {
                        None
                    } else {
                        let index = value.strip_prefix("cuda:").ok_or("device")?;
                        let n = index.parse::<u32>().map_err(|_| "index")?;
                        if n.to_string() != index {
                            return Err("index");
                        }
                        Some(n)
                    });
                }
                Some("--dtype") if dtype.is_none() => {
                    dtype = Some(match value {
                        "bf16" => ComputeDtype::Bf16,
                        "fp16" => ComputeDtype::Fp16,
                        "fp32" => ComputeDtype::Fp32,
                        _ => return Err("dtype"),
                    });
                }
                Some("--vram-limit-bytes") if limit.is_none() => {
                    if !value.bytes().all(|c| c.is_ascii_digit()) {
                        return Err("limit");
                    }
                    limit = Some(value.parse::<u64>().map_err(|_| "limit")?);
                }
                _ => return Err("unknown or repeated flag"),
            }
        }
        let gpu = match (device.flatten(), limit) {
            (None, None) => GpuPolicy::Disabled,
            (Some(device_index), Some(vram_limit_bytes)) => GpuPolicy::Nvidia {
                device_index,
                vram_limit_bytes,
            },
            _ => return Err("device limit"),
        };
        gpu.validate().map_err(|_| "gpu policy")?;
        Ok(Self {
            gpu,
            dtype: dtype.unwrap_or_default(),
        })
    }

    /// Keep the original CPU FP32 echo. Other profiles commit to both the
    /// verified snapshot and the actual backend, without expanding PU01 Hello.
    pub fn arithmetic_class(&self, commitment: &[u8; 16], reply: &[u8; 16]) -> Option<String> {
        let dtype = self.dtype.name();
        let matches = |class: &str| {
            let mut hash = blake3::Hasher::new();
            hash.update(commitment).update(class.as_bytes());
            hash.finalize().as_bytes()[..16] == *reply
        };
        match self.gpu {
            GpuPolicy::Disabled => {
                let class = format!("cpu-{dtype}");
                let ok = if self.dtype == ComputeDtype::Fp32 {
                    commitment == reply
                } else {
                    matches(&class)
                };
                ok.then_some(class)
            }
            // Bounded set of canonical major/minor codes (1.0 through 99.9).
            GpuPolicy::Nvidia { .. } => (10..=999)
                .map(|cc| format!("cuda-sm{cc}-{dtype}"))
                .find(|id| matches(id)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn parse(s: &str) -> Result<StageLaunchPlan, &'static str> {
        StageLaunchPlan::parse(s.split_whitespace().map(OsString::from))
    }

    #[test]
    fn strict_device_and_cap_pair() {
        assert_eq!(parse("").unwrap(), StageLaunchPlan::default());
        assert_eq!(
            parse("--device cpu --dtype fp16").unwrap().dtype,
            ComputeDtype::Fp16
        );
        for bad in [
            "--device cuda:0",
            "--dtype fp8",
            "--dtype",
            "--device cpu --vram-limit-bytes 0",
            "--vram-limit-bytes 67108864",
            "--device cpu --device cpu",
            "--unknown x",
        ] {
            assert!(parse(bad).is_err(), "{bad}");
        }
        for device in [
            "cuda", "cuda:", "cuda:+1", "cuda:-1", "cuda:01", "cuda:64", "cuda:99", "cuda:1:2",
            "gpu:0",
        ] {
            assert!(parse(&format!("--device {device} --vram-limit-bytes 67108864")).is_err());
        }
        for cap in ["0", "-1", "67108863", "+67108864", "18446744073709551616"] {
            assert!(parse(&format!("--device cuda:0 --vram-limit-bytes {cap}")).is_err());
        }
    }

    #[test]
    fn no_cpu_echo_or_wrong_dtype_for_cuda() {
        let plan = parse("--dtype bf16 --vram-limit-bytes 67108864 --device cuda:63").unwrap();
        let commitment = [7; 16];
        assert_eq!(plan.arithmetic_class(&commitment, &commitment), None);
        let mut hash = blake3::Hasher::new();
        hash.update(&commitment).update(b"cuda-sm100-bf16");
        let reply = hash.finalize().as_bytes()[..16].try_into().unwrap();
        assert_eq!(
            plan.arithmetic_class(&commitment, &reply).as_deref(),
            Some("cuda-sm100-bf16")
        );
        assert_eq!(plan.arithmetic_class(&[8; 16], &reply), None);
        assert_eq!(
            StageLaunchPlan {
                dtype: ComputeDtype::Fp16,
                ..plan
            }
            .arithmetic_class(&commitment, &reply),
            None
        );
    }
}
