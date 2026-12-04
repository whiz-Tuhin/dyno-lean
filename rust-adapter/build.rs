use std::env;
use std::error::Error;
use std::path::{Path, PathBuf};
use std::process::Command;

// The workspace manifests and local Dynamo crates linked by the adapter.
const INPUTS: &[&str] = &[
    "Cargo.toml",
    "Cargo.lock",
    "lib/router/protocol",
    "lib/router/slot-tracker",
    "lib/tokens",
];

fn git_output(checkout: &Path, args: &[&str]) -> Result<Vec<u8>, Box<dyn Error>> {
    let output = Command::new("git")
        .arg("-C")
        .arg(checkout)
        .args(args)
        .output()?;
    if !output.status.success() {
        return Err(format!(
            "git {} failed: {}",
            args.join(" "),
            String::from_utf8_lossy(&output.stderr).trim()
        )
        .into());
    }
    Ok(output.stdout)
}

fn main() -> Result<(), Box<dyn Error>> {
    let manifest = PathBuf::from(env::var("CARGO_MANIFEST_DIR")?);
    let checkout = manifest.join("../vendor/dynamo");
    let revision = String::from_utf8(git_output(&checkout, &["rev-parse", "HEAD"])?)?
        .trim()
        .to_owned();
    let mut status = vec!["status", "--porcelain", "--untracked-files=no", "--"];
    status.extend_from_slice(INPUTS);
    let tracked_changes = !git_output(&checkout, &status)?.is_empty();

    println!("cargo:rustc-env=DYNAMO_BUILD_REVISION={revision}");
    println!("cargo:rustc-env=DYNAMO_BUILD_TRACKED_CHANGES={tracked_changes}");
    let head_ref = String::from_utf8(git_output(
        &checkout,
        &["rev-parse", "--symbolic-full-name", "HEAD"],
    )?)?;
    for file in ["HEAD", "index", "packed-refs", head_ref.trim()] {
        let path = String::from_utf8(git_output(&checkout, &["rev-parse", "--git-path", file])?)?;
        println!(
            "cargo:rerun-if-changed={}",
            checkout.join(path.trim()).display()
        );
    }

    // The adapter links these three pinned crates. Watching their tracked files keeps
    // build-time provenance aligned when the checked-out code changes without a commit.
    let mut paths = vec!["ls-files", "-z", "--"];
    paths.extend_from_slice(INPUTS);
    let tracked = git_output(&checkout, &paths)?;
    for path in tracked
        .split(|byte| *byte == 0)
        .filter(|path| !path.is_empty())
    {
        let path = std::str::from_utf8(path)?;
        println!("cargo:rerun-if-changed={}", checkout.join(path).display());
    }
    for path in [
        "lib/router/protocol/src",
        "lib/router/slot-tracker/src",
        "lib/tokens/src",
    ] {
        println!("cargo:rerun-if-changed={}", checkout.join(path).display());
    }

    Ok(())
}
