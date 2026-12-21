//! Host capabilities relevant to optional VECTRA-owned CPU kernels.
//!
//! These flags do not describe which instructions Candle executes. VECTRA
//! currently delegates all production tensor operations to Candle.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CpuCapabilities {
    pub architecture: &'static str,
    pub logical_processors: usize,
    pub sse2: bool,
    pub sse41: bool,
    pub avx: bool,
    pub avx2: bool,
    pub fma: bool,
}

pub fn detect() -> CpuCapabilities {
    let mut capabilities = CpuCapabilities {
        architecture: std::env::consts::ARCH,
        logical_processors: std::thread::available_parallelism()
            .map(usize::from)
            .unwrap_or(1),
        sse2: false,
        sse41: false,
        avx: false,
        avx2: false,
        fma: false,
    };
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        capabilities.sse2 = std::is_x86_feature_detected!("sse2");
        capabilities.sse41 = std::is_x86_feature_detected!("sse4.1");
        capabilities.avx = std::is_x86_feature_detected!("avx");
        capabilities.avx2 = std::is_x86_feature_detected!("avx2");
        capabilities.fma = std::is_x86_feature_detected!("fma");
    }
    capabilities
}

#[cfg(test)]
mod tests {
    use super::detect;

    #[test]
    fn detected_features_are_consistent() {
        let cpu = detect();
        assert!(cpu.logical_processors >= 1);
        assert!(!cpu.avx2 || cpu.avx);
        assert!(!cpu.fma || cpu.avx);
    }
}
