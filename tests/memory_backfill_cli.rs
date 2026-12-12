#![cfg(unix)]

use jcode::memory::{MemoryCategory, MemoryEntry};
use jcode::memory_graph::MemoryGraph;
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::process::Output;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::TcpListener;
use tokio::process::Command;

async fn invoke(home: &Path, flags: &[&str]) -> Output {
    tokio::time::timeout(
        Duration::from_secs(15),
        Command::new(env!("CARGO_BIN_EXE_jcode"))
            .kill_on_drop(true)
            .current_dir(home)
            .env_clear()
            .env("HOME", home)
            .env("JCODE_HOME", home)
            .env("OPENAI_API_KEY", "fixture-key")
            .args(["memory", "backfill"])
            .args(flags)
            .output(),
    )
    .await
    .expect("backfill must not block")
    .expect("run jcode memory backfill")
}

fn success(output: Output) -> String {
    assert!(output.status.success(), "{output:?}");
    String::from_utf8(output.stdout).unwrap()
}

fn entry(content: &str, active: bool, vector: Option<Vec<f32>>) -> MemoryEntry {
    let mut row = MemoryEntry::new(MemoryCategory::Fact, content);
    row.active = active;
    row.embedding = vector; // Include legacy vectors with no model tag.
    row
}

fn seed_graph(home: &Path, name: &str, rows: impl IntoIterator<Item = MemoryEntry>) -> PathBuf {
    let path = home.join("memory").join(name);
    let mut graph = MemoryGraph::new();
    for row in rows {
        graph.add_memory(row);
    }
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(&path, serde_json::to_vec_pretty(&graph).unwrap()).unwrap();
    path
}

fn snapshot(root: &Path) -> BTreeMap<PathBuf, Option<Vec<u8>>> {
    fn walk(root: &Path, dir: &Path, snapshot: &mut BTreeMap<PathBuf, Option<Vec<u8>>>) {
        for entry in fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            let bytes = (!path.is_dir()).then(|| fs::read(&path).unwrap());
            if bytes.is_none() {
                walk(root, &path, snapshot);
            }
            snapshot.insert(path.strip_prefix(root).unwrap().into(), bytes);
        }
    }
    let mut tree = BTreeMap::new();
    walk(root, root, &mut tree);
    tree
}

async fn mock_embeddings(
    home: &Path,
    mut before_reply: impl FnMut() + Send + 'static,
    status: &'static str,
) -> Arc<AtomicUsize> {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    fs::write(
        home.join("config.toml"),
        format!(
            "[agents]\nmemory_embedding_backend = 'openai'\n\
             memory_embedding_dim = 2\nmemory_embedding_base_url = 'http://{}/v1'\n",
            listener.local_addr().unwrap(),
        ),
    )
    .unwrap();
    let requests = Arc::new(AtomicUsize::new(0));
    let count = Arc::clone(&requests);
    tokio::spawn(async move {
        while let Ok((stream, _)) = listener.accept().await {
            let mut stream = BufReader::new(stream);
            let mut line = String::new();
            stream.read_line(&mut line).await.unwrap();
            assert!(line.starts_with("POST /v1/embeddings "), "{line}");
            let mut len = 0;
            loop {
                line.clear();
                let read = stream.read_line(&mut line).await.unwrap();
                assert!(read > 0, "incomplete HTTP headers");
                if line == "\r\n" {
                    break;
                }
                if let Some(value) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                    len = value.trim().parse().unwrap();
                }
            }
            stream.read_exact(&mut vec![0; len]).await.unwrap();
            count.fetch_add(1, Ordering::Relaxed);
            before_reply();
            let body = r#"{"data":[{"index":0,"embedding":[0.6,0.8]}]}"#;
            stream.get_mut().write_all(
                format!("HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).as_bytes(),
            ).await.unwrap();
        }
    });
    requests
}

#[tokio::test]
async fn dry_run_counts_per_store_and_writes_nothing() {
    let home = tempfile::tempdir().unwrap();
    let path = home.path();
    let calls = mock_embeddings(path, || {}, "200 OK").await;
    seed_graph(path, "global.json", [entry("global", true, None)]);
    seed_graph(
        path,
        "projects/one.json",
        [
            entry("active", true, None),
            entry("inactive", false, None),
            entry("has a vector but no model tag", true, Some(vec![1.0])),
        ],
    );
    seed_graph(
        path,
        "projects/two.json",
        [entry("complete", true, Some(vec![1.0]))],
    );
    let before = snapshot(path);

    let out = success(invoke(path, &["--dry-run", "--limit", "2"]).await);
    assert_eq!(
        out.lines().collect::<Vec<_>>(),
        [
            "global.json: missing=1 active_missing=1",
            "projects/one.json: missing=2 active_missing=1",
            "projects/two.json: missing=0 active_missing=0",
            "total: missing=3 active_missing=2 would_attempt=2",
        ]
    );
    let help = success(invoke(path, &["--help"]).await);
    assert!(help.contains("backfill-backup-<UTC stamp>"), "{help}");
    assert_eq!(calls.load(Ordering::Relaxed), 0);
    assert_eq!(snapshot(path), before);
}

#[tokio::test]
async fn limit_is_shared_and_backups_preserve_original_bytes() {
    let home = tempfile::tempdir().unwrap();
    let path = home.path();
    let calls = mock_embeddings(path, || {}, "200 OK").await;
    let global = seed_graph(path, "global.json", [entry("global", true, None)]);
    fs::write(global.with_extension("bak"), b"prior recovery copy").unwrap();
    let inactive = entry("inactive", false, None);
    let legacy = entry("preexisting vector", true, Some(vec![0.0, 1.0]));
    let project = seed_graph(
        path,
        "projects/one.json",
        [inactive.clone(), legacy.clone()],
    );
    let untouched = seed_graph(
        path,
        "projects/two.json",
        [entry("over budget", true, None)],
    );
    let read = |path: &Path| fs::read(path).unwrap();
    let (global_before, project_before, untouched_before) =
        (read(&global), read(&project), read(&untouched));

    let out = success(invoke(path, &["--limit", "2"]).await);
    assert!(
        out.contains("generated=2 failed=0 elapsed_seconds="),
        "{out}"
    );
    assert_eq!(calls.load(Ordering::Relaxed), 2);
    let backups: Vec<_> = fs::read_dir(path.join("memory"))
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| {
            p.file_name()
                .unwrap()
                .to_str()
                .unwrap()
                .starts_with("backfill-backup-")
        })
        .collect();
    assert_eq!(backups.len(), 1);
    let backup = &backups[0];
    assert_eq!(read(&backup.join("global.json")), global_before);
    assert_eq!(read(&backup.join("global.bak")), b"prior recovery copy");
    assert_eq!(read(&backup.join("projects/one.json")), project_before);
    assert!(!backup.join("projects/two.json").exists());
    assert_eq!(read(&untouched), untouched_before);
    let graph: MemoryGraph = serde_json::from_slice(&read(&project)).unwrap();
    let row = graph.get_memory(&inactive.id).unwrap();
    assert!(!row.active);
    assert_eq!(row.embedding.as_deref(), Some(&[0.6, 0.8][..]));
    assert_eq!(
        serde_json::to_value(graph.get_memory(&legacy.id).unwrap()).unwrap(),
        serde_json::to_value(&legacy).unwrap()
    );

    let out = success(invoke(path, &[]).await);
    assert!(out.contains("generated=1 failed=0"), "{out}");
    let out = success(invoke(path, &[]).await);
    assert!(out.contains("generated=0 failed=0"), "{out}");
    assert_eq!(calls.load(Ordering::Relaxed), 3);
}

fn hold_lock(path: &Path) -> File {
    let lock = File::create(path).unwrap();
    // Use the normal graph writer's flock directly, independent of the CLI.
    assert_eq!(
        unsafe { libc::flock(lock.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) },
        0
    );
    lock
}

#[tokio::test]
async fn held_writer_lock_refuses_with_no_changes() {
    for lock_name in [
        "global.json.lock",
        "projects/one.json.lock",
        "projects/new.json.lock",
    ] {
        let home = tempfile::tempdir().unwrap();
        let path = home.path();
        let calls = mock_embeddings(path, || {}, "200 OK").await;
        seed_graph(path, "global.json", [entry("global", true, None)]);
        seed_graph(path, "projects/one.json", [entry("project", true, None)]);
        let _writer = hold_lock(&path.join("memory").join(lock_name));
        let before = snapshot(path);

        let out = invoke(path, &[]).await;
        assert!(!out.status.success(), "{out:?}");
        let err = String::from_utf8(out.stderr).unwrap();
        assert!(err.contains("memory store lock is held"), "{err}");
        assert!(err.contains(lock_name), "{err}");
        assert_eq!(calls.load(Ordering::Relaxed), 0);
        assert_eq!(snapshot(path), before);
    }
}

#[tokio::test]
async fn lock_acquired_during_inference_blocks_first_commit() {
    let home = tempfile::tempdir().unwrap();
    let path = home.path();
    seed_graph(path, "global.json", [entry("global", true, None)]);
    let lock_path = path.join("memory/global.json.lock");
    File::create(&lock_path).unwrap();
    let mut writer = None;
    let calls = mock_embeddings(
        path,
        move || {
            writer.get_or_insert_with(|| hold_lock(&lock_path));
        },
        "200 OK",
    )
    .await;
    let before = snapshot(path);

    let out = invoke(path, &["--limit", "1"]).await;
    assert!(!out.status.success(), "{out:?}");
    assert!(
        String::from_utf8(out.stderr)
            .unwrap()
            .contains("memory store lock is held")
    );
    assert_eq!(calls.load(Ordering::Relaxed), 1);
    assert_eq!(snapshot(path), before);
}

#[tokio::test]
async fn failed_embedding_consumes_limit_without_turning_into_command_error() {
    let home = tempfile::tempdir().unwrap();
    let path = home.path();
    let calls = mock_embeddings(path, || {}, "503 Unavailable").await;
    seed_graph(
        path,
        "global.json",
        [entry("one", true, None), entry("two", true, None)],
    );
    let before = snapshot(path);

    let out = success(invoke(path, &["--limit", "1"]).await);
    assert!(
        out.contains("generated=0 failed=1 elapsed_seconds="),
        "{out}"
    );
    assert_eq!(calls.load(Ordering::Relaxed), 1);
    assert_eq!(snapshot(path), before);
}
