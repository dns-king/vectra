use anyhow::{Result, ensure};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{fs::File, io::Read, path::Path};

const NAMES: [&str; 3] = ["config.json", "tokenizer.json", "model.safetensors"];

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ArtifactFingerprints {
    pub config_sha256: String,
    pub tokenizer_sha256: String,
    pub weights_sha256: String,
    pub overall_sha256: String,
}

fn digest(path: &Path) -> Result<[u8; 32]> {
    let mut reader = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buffer = [0u8; 64 * 1024];
    loop {
        let n = reader.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        hasher.update(&buffer[..n]);
    }
    Ok(hasher.finalize().into())
}
fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

pub fn sha256_file(path: &Path) -> Result<String> {
    Ok(format!("{:x}", Sha256::digest(std::fs::read(path)?)))
}

pub fn fingerprint_files(paths: &[std::path::PathBuf; 3]) -> Result<ArtifactFingerprints> {
    for path in paths {
        ensure!(path.is_file(), "model file missing: {}", path.display());
    }
    let hashes = [digest(&paths[0])?, digest(&paths[1])?, digest(&paths[2])?];
    let mut aggregate = Sha256::new();
    aggregate.update(b"vectra-model-artifacts-v1\0");
    for (name, hash) in NAMES.iter().zip(hashes.iter()) {
        aggregate.update((name.len() as u32).to_be_bytes());
        aggregate.update(name.as_bytes());
        aggregate.update(hash);
    }
    Ok(ArtifactFingerprints {
        config_sha256: hex(&hashes[0]),
        tokenizer_sha256: hex(&hashes[1]),
        weights_sha256: hex(&hashes[2]),
        overall_sha256: format!("{:x}", aggregate.finalize()),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn identical_content_has_location_independent_fingerprint() -> Result<()> {
        let first = tempfile::tempdir()?;
        let second = tempfile::tempdir()?;
        let paths = |dir: &Path| NAMES.map(|name| dir.join(name));
        for dir in [first.path(), second.path()] {
            for (name, content) in
                NAMES
                    .iter()
                    .zip([b"config".as_slice(), b"tokenizer", b"weights"])
            {
                std::fs::write(dir.join(name), content)?;
            }
        }
        let a = fingerprint_files(&paths(first.path()))?;
        let b = fingerprint_files(&paths(second.path()))?;
        assert_eq!(a, b);
        std::fs::write(second.path().join(NAMES[1]), b"changed")?;
        assert_ne!(
            a.overall_sha256,
            fingerprint_files(&paths(second.path()))?.overall_sha256
        );
        std::fs::remove_file(second.path().join(NAMES[2]))?;
        assert!(fingerprint_files(&paths(second.path())).is_err());
        Ok(())
    }
}
