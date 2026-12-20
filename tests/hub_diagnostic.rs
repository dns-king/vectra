use hf_hub::{Repo, RepoType, api::sync::ApiBuilder};

#[test]
#[ignore = "network diagnostic; set HF_HOME to an isolated cache"]
fn pinned_hub_request_stages() -> anyhow::Result<()> {
    let started = std::time::Instant::now();
    eprintln!("starting API client");
    let api = ApiBuilder::from_env().build()?;
    eprintln!("API client ready: {:.2}s", started.elapsed().as_secs_f64());
    let repo = Repo::with_revision(
        vectra::MODEL_ID.into(),
        RepoType::Model,
        vectra::MODEL_REVISION.into(),
    );
    let repo_api = api.repo(repo);
    eprintln!("requesting config metadata");
    let metadata = api.metadata(&repo_api.url("config.json"))?;
    eprintln!(
        "config metadata: commit={} size={} {:.2}s",
        metadata.commit_hash(),
        metadata.size(),
        started.elapsed().as_secs_f64()
    );
    eprintln!("requesting config file");
    let path = repo_api.get("config.json")?;
    if let Ok(home) = std::env::var("HF_HOME") {
        assert!(path.starts_with(std::path::Path::new(&home).join("hub")));
    }
    eprintln!(
        "config file: {} {:.2}s",
        path.display(),
        started.elapsed().as_secs_f64()
    );
    Ok(())
}
