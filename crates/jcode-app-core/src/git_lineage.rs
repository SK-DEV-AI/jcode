//! Commit-lineage comparison for reload targets.
//!
//! The reload guard used to answer "is this candidate newer?" by comparing
//! file modification times. That is a weak signal: a release install writes a
//! brand-new payload whose mtime is newer than our build's, so the guard
//! happily exec'd into upstream's release and the daemon ran code containing
//! none of our fixes. mtime says "the file was written later"; it says nothing
//! about whether the file's HISTORY is ahead of ours.
//!
//! This module answers the real question: **does the candidate's compiled
//! commit contain the running binary's compiled commit?** The answer comes from
//! two independent sources:
//!
//! 1. The candidate's OWN version report (`jcode version --json`), which names
//!    the exact commit it was built from. We read it by running the candidate,
//!    never by trusting a path or a marker file.
//! 2. Git's own ancestry test (`merge-base --is-ancestor`) in a local checkout.
//!
//! Everything here fails CLOSED towards `Unknown`: when the relation cannot be
//! established, the caller falls back to the weaker checks it had before. The
//! module never blocks a reload on its own.

use std::io::Read;
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// How long a candidate gets to answer `version --json` before we give up on
/// it. A candidate that cannot answer in this budget is treated as unknown,
/// never as "newer" and never as "older".
const PROBE_TIMEOUT: Duration = Duration::from_secs(2);

/// A version report larger than this is not a version report.
const MAX_REPORT_BYTES: usize = 64 * 1024;

/// The relation between the running binary's compiled commit and a candidate's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Lineage {
    /// The candidate's commit is the running commit, or a descendant of it:
    /// the candidate contains every commit the running binary has.
    Forward,
    /// The candidate's commit is a strict ancestor of the running commit:
    /// the candidate is provably OLDER code.
    Older,
    /// The two histories diverge: neither commit contains the other, so the
    /// candidate does NOT contain the running binary's commits. A fork's build
    /// next to an upstream release lands here, and that is exactly the case
    /// that must never be exec'd into.
    Divergent,
    /// The relation could not be established (no repository, git failed, or a
    /// commit id that does not resolve). Callers fall back to weaker checks.
    Unknown,
}

/// A commit id is a hexadecimal object name of 7..=64 characters. It is never a
/// git expression, never an option, and never the literal `unknown`.
pub(crate) fn is_valid_commit_id(value: &str) -> bool {
    (7..=64).contains(&value.len()) && value.bytes().all(|byte| byte.is_ascii_hexdigit())
}

/// `git` with the replacement-refs guard the ancestry test needs.
fn git(repo: &Path) -> Command {
    let mut command = Command::new("git");
    command.current_dir(repo).env("GIT_NO_REPLACE_OBJECTS", "1");
    command
}

/// Resolve a revision to a full commit id, or `None` when it does not resolve.
///
/// The revision is passed with `--end-of-options` so a value that starts with a
/// dash can never be read as an option.
fn resolve_commit(repo: &Path, revision: &str) -> Option<String> {
    let output = git(repo)
        .args([
            "rev-parse",
            "--verify",
            "--end-of-options",
            &format!("{revision}^{{commit}}"),
        ])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let hash = String::from_utf8(output.stdout).ok()?.trim().to_owned();
    if !matches!(hash.len(), 40 | 64) || !hash.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return None;
    }
    Some(hash)
}

/// `git merge-base --is-ancestor`, distinguishing "not an ancestor" (exit 1)
/// from "git could not answer" (any other exit status).
fn is_ancestor(repo: &Path, ancestor: &str, descendant: &str) -> Option<bool> {
    // Both arguments are resolved full hexadecimal IDs, never user options.
    let output = git(repo)
        .args(["merge-base", "--is-ancestor", ancestor, descendant])
        .output()
        .ok()?;
    match output.status.code() {
        Some(0) => Some(true),
        Some(1) => Some(false),
        _ => None,
    }
}

/// Compare two commit ids by their position in history.
///
/// `running` is the commit the live binary was compiled from; `candidate` is
/// the commit the candidate binary was compiled from. `repo` is a local
/// checkout that contains both.
///
/// The result is `Forward` when the candidate contains the running commit (or
/// is it), `Older` when the candidate is provably behind, `Divergent` when the
/// histories do not contain each other, and `Unknown` when the question cannot
/// be answered at all.
pub(crate) fn compare_commits(repo: Option<&Path>, running: &str, candidate: &str) -> Lineage {
    let Some(repo) = repo else {
        return Lineage::Unknown;
    };
    if !is_valid_commit_id(running) || !is_valid_commit_id(candidate) {
        return Lineage::Unknown;
    }
    let Some(running_full) = resolve_commit(repo, running) else {
        return Lineage::Unknown;
    };
    let Some(candidate_full) = resolve_commit(repo, candidate) else {
        return Lineage::Unknown;
    };
    // A hexadecimal branch name must not stand in for a compiled object id.
    if !running_full.starts_with(&running.to_ascii_lowercase())
        || !candidate_full.starts_with(&candidate.to_ascii_lowercase())
    {
        return Lineage::Unknown;
    }
    if running_full == candidate_full {
        return Lineage::Forward;
    }
    match is_ancestor(repo, &running_full, &candidate_full) {
        Some(true) => return Lineage::Forward,
        Some(false) => {}
        None => return Lineage::Unknown,
    }
    match is_ancestor(repo, &candidate_full, &running_full) {
        Some(true) => Lineage::Older,
        Some(false) => Lineage::Divergent,
        None => Lineage::Unknown,
    }
}

/// The identity a candidate binary reports about itself.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct BinaryIdentity {
    /// The commit the binary was compiled from, as the binary itself reports it.
    pub(crate) git_hash: String,
    /// `Some(true)` for a clean release build, `Some(false)` for a development
    /// build, `None` if the candidate did not say. This is what separates our
    /// `-dev` builds from a release install without needing a repository.
    pub(crate) release_build: Option<bool>,
}

/// Ask a candidate binary which commit it was compiled from.
///
/// The binary is the only authority on its own identity: a path, a symlink, or
/// a channel marker can all be stale, and the release installer has been
/// observed repointing every channel at a binary that did not match the
/// marker. So we run the candidate and read its own version report.
///
/// The runtime identity variables are removed first: the fast-release wrapper
/// exports them, and a candidate that inherited OUR identity would report our
/// commit instead of its own — which would make every candidate look like a
/// perfect descendant of the running binary.
pub(crate) fn probe_binary_identity(path: &Path) -> Option<BinaryIdentity> {
    let mut command = Command::new(path);
    command
        .args(["--no-update", "version", "--json"])
        .env_remove("JCODE_RUNTIME_RELEASE_SEMVER")
        .env_remove("JCODE_RUNTIME_RELEASE_GIT_HASH")
        .env_remove("JCODE_RUNTIME_RELEASE_GIT_DATE")
        .env_remove("JCODE_RUNTIME_RELEASE_GIT_TAG")
        .env_remove("JCODE_READY_FD")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null());
    // A release payload expects its shared libraries next to itself; the
    // wrapper script sets this for us, but we probe the payload directly.
    if let Some(dir) = path.parent() {
        let existing = std::env::var("LD_LIBRARY_PATH").unwrap_or_default();
        let combined = if existing.is_empty() {
            dir.to_string_lossy().into_owned()
        } else {
            format!("{}:{}", dir.to_string_lossy(), existing)
        };
        command.env("LD_LIBRARY_PATH", combined);
    }

    let mut child = command.spawn().ok()?;
    let deadline = Instant::now() + PROBE_TIMEOUT;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                if !status.success() {
                    return None;
                }
                let mut bytes = Vec::new();
                if let Some(mut stdout) = child.stdout.take() {
                    let _ = stdout.read_to_end(&mut bytes);
                }
                if bytes.len() > MAX_REPORT_BYTES {
                    return None;
                }
                let report: serde_json::Value = serde_json::from_slice(&bytes).ok()?;
                let hash = report
                    .get("git_hash")
                    .and_then(|value| value.as_str())
                    .map(str::trim)
                    .filter(|hash| is_valid_commit_id(hash))?;
                let release_build = report
                    .get("release_build")
                    .and_then(|value| value.as_bool());
                return Some(BinaryIdentity {
                    git_hash: hash.to_string(),
                    release_build,
                });
            }
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return None;
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            Err(_) => return None,
        }
    }
}

/// Ask a candidate binary which commit it was compiled from.
pub(crate) fn probe_binary_commit(path: &Path) -> Option<String> {
    probe_binary_identity(path).map(|identity| identity.git_hash)
}

/// The lineage of a candidate binary relative to the running binary's commit.
///
/// This is the production entry point: probe the candidate for its own commit,
/// then place it in history relative to `running_commit`.
pub(crate) fn lineage_for_candidate(
    running_commit: &str,
    candidate_path: &Path,
    repo: Option<&Path>,
) -> Lineage {
    let Some(candidate_commit) = probe_binary_commit(candidate_path) else {
        return Lineage::Unknown;
    };
    compare_commits(repo, running_commit, &candidate_commit)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    /// A throwaway git repo with a small history: base -> a -> b, plus a
    /// divergent branch `side` off `base`.
    struct Repo {
        dir: tempfile::TempDir,
    }

    impl Repo {
        fn new() -> Self {
            let dir = tempfile::tempdir().expect("tempdir");
            let repo = Self { dir };
            repo.run(&["init", "--quiet", "--initial-branch=main"]);
            repo.run(&["config", "user.name", "Lineage Test"]);
            repo.run(&["config", "user.email", "lineage@example.invalid"]);
            repo.run(&["config", "commit.gpgsign", "false"]);
            repo
        }

        fn path(&self) -> &Path {
            self.dir.path()
        }

        fn run(&self, args: &[&str]) -> String {
            let output = git(self.path())
                .env("GIT_CONFIG_NOSYSTEM", "1")
                .env("GIT_CONFIG_GLOBAL", "/dev/null")
                .args(args)
                .output()
                .expect("git runs");
            assert!(
                output.status.success(),
                "git {args:?}: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            String::from_utf8(output.stdout).unwrap().trim().to_owned()
        }

        fn commit(&self, message: &str) -> String {
            self.run(&[
                "-c",
                "commit.gpgsign=false",
                "commit",
                "--quiet",
                "--allow-empty",
                "-m",
                message,
            ]);
            self.run(&["rev-parse", "HEAD"])
        }
    }

    #[test]
    fn same_commit_is_forward() {
        let repo = Repo::new();
        let head = repo.commit("only");
        assert_eq!(
            compare_commits(Some(repo.path()), &head, &head),
            Lineage::Forward
        );
    }

    #[test]
    fn descendant_is_forward_and_ancestor_is_older() {
        let repo = Repo::new();
        let base = repo.commit("base");
        let child = repo.commit("child");
        assert_eq!(
            compare_commits(Some(repo.path()), &base, &child),
            Lineage::Forward
        );
        assert_eq!(
            compare_commits(Some(repo.path()), &child, &base),
            Lineage::Older
        );
    }

    #[test]
    fn divergent_histories_are_divergent_not_forward() {
        let repo = Repo::new();
        let base = repo.commit("base");
        let ours = repo.commit("ours");
        repo.run(&["checkout", "--quiet", "--detach", &base]);
        let theirs = repo.commit("theirs");
        assert_eq!(
            compare_commits(Some(repo.path()), &ours, &theirs),
            Lineage::Divergent
        );
        assert_eq!(
            compare_commits(Some(repo.path()), &theirs, &ours),
            Lineage::Divergent
        );
    }

    #[test]
    fn abbreviated_ids_resolve_to_the_same_commit() {
        let repo = Repo::new();
        let head = repo.commit("only");
        let short = &head[..9];
        assert_eq!(
            compare_commits(Some(repo.path()), short, &head),
            Lineage::Forward
        );
        assert_eq!(
            compare_commits(Some(repo.path()), &head, short),
            Lineage::Forward
        );
    }

    #[test]
    fn missing_repository_and_unresolvable_commits_are_unknown() {
        let repo = Repo::new();
        let head = repo.commit("only");
        let missing = repo.path().join("not-a-repo");
        // No repository at all.
        assert_eq!(compare_commits(None, &head, &head), Lineage::Unknown);
        // A directory that is not a repository.
        assert_eq!(
            compare_commits(Some(missing.as_path()), &head, &head),
            Lineage::Unknown
        );
        // A commit id that does not exist in the repository.
        assert_eq!(
            compare_commits(Some(repo.path()), &head, &"0".repeat(40)),
            Lineage::Unknown
        );
    }

    #[test]
    fn invalid_commit_ids_are_rejected_before_git() {
        for bad in ["", "unknown", "HEAD", "--help", "123456", "abcdefg"] {
            assert!(!is_valid_commit_id(bad), "{bad:?}");
        }
        assert!(is_valid_commit_id(&"a".repeat(40)));
        assert!(is_valid_commit_id("774613c90"));
        assert!(!is_valid_commit_id(&"a".repeat(65)));
    }

    #[test]
    fn probe_reads_the_commit_from_the_binary_own_report() {
        let dir = tempfile::tempdir().expect("tempdir");
        let script = dir.path().join("fake-jcode");
        std::fs::write(
            &script,
            "#!/usr/bin/env sh\nprintf '%s' '{\"version\":\"v1\",\"git_hash\":\"79f115ffd6a25514e6693f66fa79eb47f3226d0a\"}'\n",
        )
        .expect("write script");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755))
                .expect("chmod");
            assert_eq!(
                probe_binary_commit(&script).as_deref(),
                Some("79f115ffd6a25514e6693f66fa79eb47f3226d0a")
            );
        }
    }

    #[test]
    fn probe_of_a_non_jcode_binary_is_unknown_not_a_crash() {
        let dir = tempfile::tempdir().expect("tempdir");
        let script = dir.path().join("not-jcode");
        std::fs::write(&script, "#!/usr/bin/env sh\necho 'hello'\n").expect("write");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755))
                .expect("chmod");
            assert_eq!(probe_binary_commit(&script), None);
            // A missing file is unknown too.
            assert_eq!(probe_binary_commit(&dir.path().join("absent")), None);
        }
    }

    #[test]
    fn probe_ignores_an_inherited_runtime_identity() {
        // The fast-release wrapper exports the release identity into the child.
        // A candidate that inherited OUR identity would report our commit and
        // look like a perfect descendant, so the probe must strip it.
        let dir = tempfile::tempdir().expect("tempdir");
        let script = dir.path().join("echo-identity");
        std::fs::write(
            &script,
            "#!/usr/bin/env sh\nprintf '%s' \"{\\\"git_hash\\\":\\\"${JCODE_RUNTIME_RELEASE_GIT_HASH:-unset}\\\"}\"\n",
        )
        .expect("write script");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755))
                .expect("chmod");
            // SAFETY: single-threaded test that sets and restores an env var.
            unsafe {
                std::env::set_var("JCODE_RUNTIME_RELEASE_GIT_HASH", "deadbeefdeadbeef");
            }
            let probed = probe_binary_commit(&script);
            unsafe {
                std::env::remove_var("JCODE_RUNTIME_RELEASE_GIT_HASH");
            }
            // The script echoes the inherited value, which is not a valid commit
            // id, so the probe reports "unknown" instead of believing it.
            assert_eq!(probed, None);
        }
    }

    #[test]
    fn lineage_for_candidate_falls_back_to_unknown_without_a_report() {
        let repo = Repo::new();
        let head = repo.commit("only");
        let dir = tempfile::tempdir().expect("tempdir");
        let absent: PathBuf = dir.path().join("absent");
        assert_eq!(
            lineage_for_candidate(&head, &absent, Some(repo.path())),
            Lineage::Unknown
        );
    }
}
