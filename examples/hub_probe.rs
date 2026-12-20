//! Bounded externally: run this example in an isolated HF_HOME with a process watchdog.
use anyhow::{Context, Result, ensure};
use hf_hub::{
    Repo, RepoType,
    api::{Progress, sync::ApiBuilder},
};
use std::{path::Path, time::Instant};

struct TransferProgress {
    started: Instant,
    bytes: usize,
    last_report: Instant,
}

impl TransferProgress {
    fn new() -> Self {
        Self {
            started: Instant::now(),
            bytes: 0,
            last_report: Instant::now(),
        }
    }
}

impl Progress for TransferProgress {
    fn init(&mut self, size: usize, filename: &str) {
        eprintln!(
            "event=body_start file={filename} expected_bytes={size} elapsed_s={:.2}",
            self.started.elapsed().as_secs_f64()
        );
    }
    fn update(&mut self, size: usize) {
        self.bytes += size;
        if self.last_report.elapsed().as_secs() >= 5 {
            eprintln!(
                "event=body_progress bytes={} elapsed_s={:.2}",
                self.bytes,
                self.started.elapsed().as_secs_f64()
            );
            self.last_report = Instant::now();
        }
    }
    fn finish(&mut self) {
        eprintln!(
            "event=body_finish bytes={} elapsed_s={:.2}",
            self.bytes,
            self.started.elapsed().as_secs_f64()
        );
    }
}

fn main() -> Result<()> {
    let filename = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "model.safetensors".into());
    ensure!(
        !filename.contains('/') && !filename.contains('\\'),
        "probe accepts a root artifact only"
    );
    let cache = std::env::var("HF_HOME").context("set HF_HOME to an isolated cache")?;
    eprintln!(
        "event=start repo={} revision={} file={} cache_kind=isolated",
        vectra::E5_MODEL_ID,
        vectra::E5_MODEL_REVISION,
        filename
    );
    let started = Instant::now();
    let api = ApiBuilder::from_env().with_progress(false).build()?;
    let repo = api.repo(Repo::with_revision(
        vectra::E5_MODEL_ID.into(),
        RepoType::Model,
        vectra::E5_MODEL_REVISION.into(),
    ));
    eprintln!(
        "event=metadata_start host=huggingface.co elapsed_s={:.2}",
        started.elapsed().as_secs_f64()
    );
    let metadata = api.metadata(&repo.url(&filename))?;
    eprintln!(
        "event=metadata_done commit={} expected_bytes={} elapsed_s={:.2}",
        metadata.commit_hash(),
        metadata.size(),
        started.elapsed().as_secs_f64()
    );
    ensure!(
        metadata.commit_hash() == vectra::E5_MODEL_REVISION,
        "metadata revision mismatch"
    );
    ensure!(metadata.size() > 0, "zero-length remote artifact");
    eprintln!(
        "event=download_start elapsed_s={:.2}",
        started.elapsed().as_secs_f64()
    );
    let path = repo.download_with_progress(&filename, TransferProgress::new())?;
    ensure!(
        path.starts_with(Path::new(&cache).join("hub")),
        "cache path outside HF_HOME"
    );
    ensure!(
        path.ends_with(
            Path::new("snapshots")
                .join(vectra::E5_MODEL_REVISION)
                .join(&filename)
        ),
        "wrong snapshot path"
    );
    ensure!(
        path.metadata()?.len() == metadata.size() as u64,
        "download size mismatch"
    );
    eprintln!(
        "event=complete bytes={} elapsed_s={:.2}",
        path.metadata()?.len(),
        started.elapsed().as_secs_f64()
    );
    Ok(())
}
