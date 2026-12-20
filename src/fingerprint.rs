use anyhow::{Result, ensure};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fs::File, io::Read, path::Path};

const NAMES: [&str; 3] = ["config.json", "tokenizer.json", "model.safetensors"];

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ArtifactFingerprints {
    pub config_sha256: String,
    pub tokenizer_sha256: String,
    pub weights_sha256: String,
    pub additional_sha256: BTreeMap<String, String>,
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
    let named = NAMES
        .iter()
        .zip(paths.iter())
        .map(|(name, path)| (*name, path.clone()))
        .collect::<Vec<_>>();
    fingerprint_named_files(&named)
}

pub fn fingerprint_named_files(
    files: &[(&str, std::path::PathBuf)],
) -> Result<ArtifactFingerprints> {
    ensure!(files.len() >= 3, "expected config, tokenizer, and weights");
    ensure!(
        files.iter().take(3).map(|(name, _)| *name).eq(NAMES),
        "core model artifact order mismatch"
    );
    let mut ordered = files.to_vec();
    ordered[3..].sort_by(|a, b| a.0.cmp(b.0));
    let mut names = std::collections::BTreeSet::new();
    for (name, path) in &ordered {
        ensure!(names.insert(*name), "duplicate model artifact name: {name}");
        ensure!(path.is_file(), "model file missing: {}", path.display());
    }
    let hashes = ordered
        .iter()
        .map(|(_, path)| digest(path))
        .collect::<Result<Vec<_>>>()?;
    let mut aggregate = Sha256::new();
    aggregate.update(b"vectra-model-artifacts-v1\0");
    for ((name, _), hash) in ordered.iter().zip(hashes.iter()) {
        aggregate.update((name.len() as u32).to_be_bytes());
        aggregate.update(name.as_bytes());
        aggregate.update(hash);
    }
    let additional_sha256 = ordered
        .iter()
        .skip(3)
        .zip(hashes.iter().skip(3))
        .map(|((name, _), hash)| ((*name).to_owned(), hex(hash)))
        .collect();
    Ok(ArtifactFingerprints {
        config_sha256: hex(&hashes[0]),
        tokenizer_sha256: hex(&hashes[1]),
        weights_sha256: hex(&hashes[2]),
        additional_sha256,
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

    #[test]
    fn additional_artifacts_are_order_independent_and_content_sensitive() -> Result<()> {
        let first = tempfile::tempdir()?;
        let second = tempfile::tempdir()?;
        for dir in [first.path(), second.path()] {
            for name in NAMES {
                std::fs::write(dir.join(name), name)?;
            }
            std::fs::write(dir.join("tokenizer_config.json"), b"tokenizer settings")?;
            std::fs::write(dir.join("special_tokens_map.json"), b"special tokens")?;
        }
        let files = |dir: &Path, reverse: bool| {
            let mut entries = NAMES
                .iter()
                .map(|name| (*name, dir.join(name)))
                .collect::<Vec<_>>();
            let mut extras = vec![
                ("tokenizer_config.json", dir.join("tokenizer_config.json")),
                (
                    "special_tokens_map.json",
                    dir.join("special_tokens_map.json"),
                ),
            ];
            if reverse {
                extras.reverse();
            }
            entries.extend(extras);
            entries
        };
        let a = fingerprint_named_files(&files(first.path(), false))?;
        let b = fingerprint_named_files(&files(second.path(), true))?;
        assert_eq!(a, b);
        assert_eq!(a.additional_sha256.len(), 2);
        std::fs::write(second.path().join("special_tokens_map.json"), b"changed")?;
        assert_ne!(
            a.overall_sha256,
            fingerprint_named_files(&files(second.path(), true))?.overall_sha256
        );
        Ok(())
    }
}
