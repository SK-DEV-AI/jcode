use jcode::memory::{MemoryCategory, MemoryEntry, MemoryStore, canonical_project_identity};
use jcode::memory_graph::MemoryGraph;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::{Duration, SystemTime};

struct Fixture {
    temp: tempfile::TempDir,
    home: PathBuf,
    current: PathBuf,
    other: PathBuf,
}

impl Fixture {
    fn new() -> Self {
        let temp = tempfile::tempdir().unwrap();
        let home = temp.path().join("home");
        let current = temp.path().join("current");
        let other = temp.path().join("other");
        fs::create_dir_all(home.join("memory/projects")).unwrap();
        fs::create_dir(&current).unwrap();
        fs::create_dir(&other).unwrap();
        Self {
            temp,
            home,
            current,
            other,
        }
    }

    fn global(&self) -> PathBuf {
        self.home.join("memory/global.json")
    }

    fn project(&self, dir: &Path) -> PathBuf {
        let key = canonical_project_identity(dir).file_key();
        self.home.join(format!("memory/projects/{key}.json"))
    }

    fn search(&self, cwd: &Path, args: &[&str], env_scope: Option<&str>) -> Output {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_jcode"));
        cmd.current_dir(cwd)
            .env_clear()
            .env("HOME", &self.home)
            .env("JCODE_HOME", &self.home)
            .args(["--no-update", "--no-selfdev", "memory", "search"])
            .args(args);
        if let Some(scope) = env_scope {
            cmd.env("JCODE_MEMORY_RECALL_SCOPE", scope);
        }
        cmd.output().unwrap()
    }
}

fn row(id: &str, content: &str) -> MemoryEntry {
    let mut entry = MemoryEntry::new(MemoryCategory::Fact, content);
    entry.id = id.to_owned();
    entry.embedding = Some(vec![1.0]);
    entry
}

fn seed(path: &Path, rows: impl IntoIterator<Item = MemoryEntry>) -> Vec<u8> {
    let mut graph = MemoryGraph::new();
    for row in rows {
        let id = graph.add_memory(row);
        // A normal graph load would rewrite this field. Search all must
        // still match this row, without normalizing the file on disk.
        graph.memories.get_mut(&id).unwrap().search_text = "stale index text".into();
    }
    let bytes = serde_json::to_vec_pretty(&graph).unwrap();
    fs::write(path, &bytes).unwrap();
    bytes
}

fn assert_hits(output: Output, mut expected: Vec<&str>) {
    assert!(output.status.success(), "{output:?}");
    let stdout = String::from_utf8(output.stdout).unwrap();
    let mut ids: Vec<_> = stdout
        .lines()
        .filter_map(|line| line.strip_prefix("  id: "))
        .collect();
    ids.sort_unstable();
    expected.sort_unstable();
    assert_eq!(ids, expected, "{stdout}");
}

fn assert_failure(output: Output, message: &str) {
    assert!(!output.status.success(), "{output:?}");
    assert!(output.stdout.is_empty(), "{output:?}");
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains(message), "{stderr}");
}

#[test]
fn all_searches_both_projects_and_global_once_from_any_cwd() {
    let f = Fixture::new();
    let current = f.project(&f.current);
    let other = f.project(&f.other);
    let global = f.global();
    let current_row = row("here", "needlehere");
    let other_row = row("there", "needlethere");
    let global_row = row("everywhere", "needleglobal");
    let duplicate = row("duplicated", "needleglobal");
    let stale = row("superseded", "needlethere");
    let mut inactive = stale.clone();
    inactive.active = false; // Same updated_at as the copy left in the other graph.
    let a = seed(&current, [current_row, inactive, duplicate.clone()]);
    let b = seed(&other, [other_row, stale]);
    let g = seed(&global, [global_row, duplicate]);
    let backup = other.with_extension("bak");
    let previous = b"old rotating backup";
    fs::write(&backup, previous).unwrap();
    File::open(&backup)
        .unwrap()
        .set_modified(SystemTime::now() - Duration::from_secs(31 * 24 * 60 * 60))
        .unwrap();
    let query = "needlehere needlethere needleglobal"; // OR, not AND.

    for dir in [f.current.as_path(), f.other.as_path(), f.temp.path()] {
        assert_hits(
            f.search(dir, &["--scope", "all", query], None),
            vec!["here", "there", "everywhere", "duplicated"],
        );
    }
    for (path, original) in [(&current, a), (&other, b), (&global, g)] {
        assert_eq!(fs::read(path).unwrap(), original);
    }
    assert!(!f.home.join("sessions-bak-prune.stamp").exists());
    assert_eq!(fs::read(&backup).unwrap(), previous);
    // No sidecar, backup, or lock files may appear during all-store search.
    assert_eq!(fs::read_dir(f.home.join("memory")).unwrap().count(), 2);
    assert_eq!(
        fs::read_dir(f.home.join("memory/projects"))
            .unwrap()
            .count(),
        3
    );

    assert_hits(
        f.search(&f.current, &["--scope", "project", query], Some("all")),
        vec!["here", "duplicated"],
    );
}

#[test]
fn global_scope_is_only_global_and_omitted_scope_keeps_legacy_default() {
    let f = Fixture::new();
    seed(&f.project(&f.current), [row("here", "shared")]);
    seed(&f.project(&f.other), [row("there", "shared")]);
    seed(&f.global(), [row("everywhere", "shared")]);

    assert_hits(
        f.search(&f.current, &["--scope", "global", "shared"], Some("all")),
        vec!["everywhere"],
    );
    assert_hits(f.search(&f.current, &["shared"], None), vec!["here"]);
    assert_hits(
        f.search(&f.current, &["shared"], Some("all")),
        vec!["here", "everywhere"],
    );
    assert_hits(
        f.search(
            &f.current,
            &["--scope", "current-and-global", "shared"],
            None,
        ),
        vec!["here", "everywhere"],
    );
}

#[test]
fn all_reports_busy_writer_then_reads_the_store_after_unlock() {
    let f = Fixture::new();
    let store = f.project(&f.other);
    let before = seed(&store, [row("there", "probe")]);
    let lock = File::create(store.with_extension("json.lock")).unwrap();
    lock.lock().unwrap(); // Same writer lock as the graph update path.
    assert_failure(
        f.search(&f.current, &["--scope", "all", "probe"], None),
        "memory store is busy",
    );
    drop(lock);

    assert_hits(
        f.search(&f.current, &["--scope", "all", "probe"], None),
        vec!["there"],
    );
    assert_eq!(fs::read(store).unwrap(), before);
}

#[test]
fn all_reads_legacy_store_without_migrating_it() {
    let f = Fixture::new();
    let store = f.project(&f.other);
    let legacy = MemoryStore {
        entries: vec![row("there", "probe")],
        ..MemoryStore::default()
    };
    let before = serde_json::to_vec(&legacy).unwrap();
    fs::write(&store, &before).unwrap();

    assert_hits(
        f.search(&f.current, &["--scope", "all", "probe"], None),
        vec!["there"],
    );
    assert_eq!(fs::read(store).unwrap(), before);
    assert_eq!(
        fs::read_dir(f.home.join("memory/projects"))
            .unwrap()
            .count(),
        1
    );
}

#[test]
fn all_reports_corrupt_store_instead_of_repairing_or_skipping_it() {
    let f = Fixture::new();
    let store = f.project(&f.other);
    let backup = store.with_extension("bak");
    let before = seed(&backup, [row("there", "probe")]);
    fs::write(&store, b"broken").unwrap();

    assert_failure(
        f.search(&f.current, &["--scope", "all", "probe"], None),
        &format!("read memory store {}", store.display()),
    );
    assert_eq!(fs::read(store).unwrap(), b"broken");
    assert_eq!(fs::read(backup).unwrap(), before);
}

#[test]
fn all_does_not_expand_the_corpus_of_remote_semantic_search() {
    let f = Fixture::new();
    assert_failure(
        f.search(&f.current, &["--scope", "all", "--semantic", "probe"], None),
        "use --scope current-and-global with --semantic",
    );
}
