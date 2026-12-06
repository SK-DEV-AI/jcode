use super::*;
use crate::memory::{MemoryCategory, MemoryEntry};

/// A7-7 (L7-2): the old 200-char floor in `trigger_final_extraction_with_dir`
/// silently dropped exactly the short crash transcripts A6-2 was built to
/// save. A crashed-before-first-write stub / one-user-line + partial
/// assistant line (the A6-2 target shape, well under 200 chars) must stay
/// eligible; only empty/whitespace transcripts are dropped (and now logged).
/// FAILS without the fix: the sub-200 crash transcript is ineligible.
/// $0: pure predicate, no env, no I/O, no locks.
#[test]
fn a77_short_crash_transcript_survives_extraction_floor() {
    // A6-2 target shape: one user line + partial assistant line, mid-turn
    // crash. Deliberately well under the old 200-char floor.
    let crash_transcript = "**User:**\ndeploy the fix\n**Assistant:**\nOn it, chec";
    assert!(
        crash_transcript.len() < 200,
        "fixture must sit under the old 200-char floor, got {}",
        crash_transcript.len()
    );
    assert!(
        transcript_eligible_for_extraction(crash_transcript),
        "sub-200-char crash transcript must survive the extraction floor"
    );
    // A realistic builder-produced short transcript survives too.
    let built = build_transcript_for_extraction(&[
        crate::message::Message::user("deploy the fix"),
        crate::message::Message::assistant_text("On it, chec"),
    ]);
    assert!(built.len() < 200, "built fixture must stay short");
    assert!(
        transcript_eligible_for_extraction(&built),
        "builder-produced short crash transcript must survive"
    );
    // Long transcripts stay eligible (no behavior change there).
    let long = format!("**User:**\n{}\n", "x".repeat(500));
    assert!(transcript_eligible_for_extraction(&long));
    // Empty / whitespace-only transcripts are still dropped (pure spend).
    assert!(!transcript_eligible_for_extraction(""));
    assert!(!transcript_eligible_for_extraction("   \n\t  "));
}

#[test]
fn extraction_transcript_omits_internal_system_reminders() {
    let messages = vec![
        crate::message::Message::user(
            "<system-reminder>\n# Session Context\nHardware: private\n</system-reminder>",
        ),
        crate::message::Message::user("Remember that tests use a temporary database."),
        crate::message::Message::assistant_text("Understood."),
    ];
    let transcript = build_transcript_for_extraction(&messages);
    assert!(!transcript.contains("Hardware: private"));
    assert!(transcript.contains("tests use a temporary database"));
    assert!(transcript.contains("Understood"));
}

struct TestEnv(Vec<(&'static str, Option<std::ffi::OsString>)>);
impl TestEnv {
    fn set(values: &[(&'static str, &str)]) -> Self {
        let old = values
            .iter()
            .map(|(key, value)| {
                let old = std::env::var_os(key);
                crate::env::set_var(key, value);
                (*key, old)
            })
            .collect();
        Self(old)
    }
}
impl Drop for TestEnv {
    fn drop(&mut self) {
        for (key, value) in self.0.drain(..) {
            match value {
                Some(value) => crate::env::set_var(key, value),
                None => crate::env::remove_var(key),
            }
        }
    }
}

#[tokio::test]
async fn missing_jev_access_clears_pending_without_fallback() {
    let _lock = crate::storage::lock_test_env();
    let _env = TestEnv::set(&[("JCODE_MEMORY_JEV_PROVIDER", "disabled-for-test")]);
    let sid = "jev-agent-no-fallback";
    memory::set_pending_memory(sid, "stale result".into(), 1);
    let (_, rx) = mpsc::channel(1);
    let mut agent = MemoryAgent::new(rx);
    agent
        .process_context(sid, &[crate::message::Message::user("current query")])
        .await
        .unwrap();
    assert!(!memory::has_pending_memory(sid));
}

#[test]
fn manager_without_working_dir_does_not_infer_process_project() {
    let manager = manager_for_working_dir(None);
    assert!(manager.load_project_graph().unwrap().memories.is_empty());
}

/// Exercises the real credential resolver, subscription capability check, HTTP
/// Decisions adapter, local stores, selection, and pending-injection boundary.
/// No provider calls or credentials leave this loopback fixture.
#[tokio::test]
async fn retained_recall_pipeline_uses_jev_http_without_embeddings_or_sidecar() {
    use std::io::{Read, Write};
    let _lock = crate::storage::lock_test_env();
    let dir = tempfile::tempdir().unwrap();
    // The local embedder resolves its weights under JCODE_HOME. This sandbox is
    // empty, and `jcode-embedding` downloads a missing model on first use with a
    // 300 s timeout, so a write here would spend the whole fixture window on a
    // network fetch and report a misleading "no Decisions request reached".
    // Seed the sandbox from the real cache when it exists (the same read-only
    // symlink the D2 fixtures use); without it the historical
    // download-on-demand behaviour is unchanged.
    #[cfg(unix)]
    if let Some(home) = dirs::home_dir() {
        let real = home.join(".jcode/models/all-MiniLM-L6-v2");
        if real.join("model.onnx").is_file() {
            let sandbox = dir.path().join("models");
            std::fs::create_dir_all(&sandbox).unwrap();
            std::os::unix::fs::symlink(&real, sandbox.join("all-MiniLM-L6-v2")).unwrap();
        }
    }
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let base = format!("http://{}/v1", listener.local_addr().unwrap());
    let _env = TestEnv::set(&[
        ("JCODE_HOME", dir.path().to_str().unwrap()),
        ("JCODE_MEMORY_JEV_PROVIDER", "jcode"),
        // R1 (2026-11-01): the judge is OFF by default, so this acceptance
        // test must ask for the judge explicitly. `always` = every recall
        // reaches the judge, which is what the fixture asserts (a Decisions
        // POST must arrive and its answer must select the cargo-test row).
        ("JCODE_MEMORY_JUDGE_ROUTER", "always"),
        ("JCODE_API_KEY", "jcode_test_only_never_a_real_key"),
        ("JCODE_API_BASE", &base),
    ]);
    // TestEnv mutates the process env, but `config()` memoizes, so a
    // previously built config (buddy tests set the judge off) would keep
    // `judge_mode()` at Off and the judge would never fire. Drop the cache so
    // the `always` above is what this recall actually reads.
    crate::config::Config::invalidate_cache();
    let server = std::thread::spawn(move || {
        // Long enough for the first local-model load plus the Decisions round
        // trip; the 10 s it used to be measured model warmup, not the contract.
        let deadline = Instant::now() + Duration::from_secs(60);
        let mut decisions_seen = false;
        while !decisions_seen && Instant::now() < deadline {
            let (mut stream, _) = match listener.accept() {
                Ok(value) => value,
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(5));
                    continue;
                }
                Err(error) => panic!("{error}"),
            };
            // On BSD/macOS an accepted socket can inherit the listener's nonblocking flag.
            stream.set_nonblocking(false).unwrap();
            stream
                .set_read_timeout(Some(Duration::from_secs(3)))
                .unwrap();
            let mut bytes = Vec::new();
            let (header_end, length) = loop {
                let mut chunk = [0; 4096];
                let n = stream.read(&mut chunk).unwrap();
                assert!(n > 0);
                bytes.extend_from_slice(&chunk[..n]);
                if let Some(offset) = bytes.windows(4).position(|w| w == b"\r\n\r\n") {
                    let headers = String::from_utf8_lossy(&bytes[..offset]);
                    let length = headers
                        .lines()
                        .find_map(|line| {
                            let (key, value) = line.split_once(':')?;
                            key.eq_ignore_ascii_case("content-length")
                                .then(|| value.trim().parse::<usize>().unwrap())
                        })
                        .unwrap_or(0);
                    break (offset + 4, length);
                }
            };
            while bytes.len() < header_end + length {
                let mut chunk = [0; 4096];
                let n = stream.read(&mut chunk).unwrap();
                assert!(n > 0);
                bytes.extend_from_slice(&chunk[..n]);
            }
            let headers = String::from_utf8_lossy(&bytes[..header_end]);
            let response = if headers.starts_with("GET /v1/me ") {
                serde_json::json!({"capabilities":{"memory_jev":true}})
            } else {
                assert!(headers.starts_with("POST /v1/decisions "));
                let body: serde_json::Value =
                    serde_json::from_slice(&bytes[header_end..header_end + length]).unwrap();
                assert_eq!(body["model"], "typesafe/jev-1.13");
                let state: serde_json::Value =
                    serde_json::from_str(body["state"].as_str().unwrap()).unwrap();
                let mut answers = serde_json::Map::new();
                for (id, question) in body["questions"].as_object().unwrap() {
                    assert_eq!(question["type"], "noul");
                    assert!(state["candidates"][id].get("embedding").is_none());
                    let relevant = state["candidates"][id]["content"]
                        .as_str()
                        .unwrap()
                        .contains("cargo test");
                    answers.insert(
                        id.clone(),
                        serde_json::json!({"type":"noul","noul":if relevant {0.98} else {0.01}}),
                    );
                }
                decisions_seen = true;
                serde_json::json!({"answers":answers})
            };
            let body = serde_json::to_vec(&response).unwrap();
            write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len()).unwrap();
            stream.write_all(&body).unwrap();
        }
        assert!(decisions_seen, "no Decisions request reached fixture");
    });
    let manager = MemoryManager::new().with_project_dir("/jev-project");
    let id = manager
        .remember_project(MemoryEntry::new(
            MemoryCategory::Fact,
            "Run cargo test to test this Rust project.",
        ))
        .unwrap();
    manager
        .remember_project(MemoryEntry::new(
            MemoryCategory::Fact,
            "The garden has red flowers.",
        ))
        .unwrap();
    // The fixture above already asserts the contract this test exists for: the
    // Decisions payload carries NO candidate embeddings, i.e. the recall
    // pipeline does not need the dense sidecar to reach the judge. We do not
    // assert `m.embedding.is_none()` here: storage attaches vectors on write
    // whenever the local ONNX model is available, so that assertion was a
    // claim about the machine, not about the pipeline, and it fails on any box
    // with the bundled model cached. `id` stays bound: the fixture asserts the
    // judge's answer selects exactly this row.
    let _ = &id;
    let sid = "jev-agent-http-acceptance";
    // FORK-DIVERGENCE (merge-09): upstream's disabled-arm assumes
    // process_context hits the stub (true on master — baa360ff0 left the
    // agent caller alone). Our re-point sends process_context through
    // _enabled, so the live pipeline injects here and pending is Some.
    // The disabled-arm below covers the stub contract directly instead.
    let disabled_mgr = MemoryManager::new().with_project_dir("/jev-project");
    let disabled_res = disabled_mgr
        .get_relevant_parallel(
            sid,
            &[crate::message::Message::user(
                "How do I test this Rust project?",
            )],
            None,
        )
        .await;
    disabled_res.unwrap();
    assert!(memory::take_pending_memory_for_project(sid, Some("/jev-project")).is_none());
    let result = manager
        .get_relevant_parallel_enabled(
            sid,
            &[crate::message::Message::user(
                "How do I test this Rust project?",
            )],
            None,
        )
        .await
        .unwrap();
    server.join().unwrap();
    memory::set_pending_memory_for_project_with_selection(
        sid,
        result.prompt.unwrap(),
        result.selected_entries.len(),
        &result.selected_entries,
        result.display_prompt,
        Some("/jev-project"),
    );
    let pending = memory::take_pending_memory_for_project(sid, Some("/jev-project"))
        .expect("judged memory ready for next turn");
    assert_eq!(pending.memory_ids, vec![id]);
    assert!(pending.prompt.contains("cargo test"));
    assert!(!pending.prompt.contains("red flowers"));
    // No `<JCODE_HOME>/embeddings` sidecar exists to assert on (the model lives
    // under `models/`), so the old `!dir/embeddings.exists()` line was vacuous.
    // The real contract is asserted above: the fixture shows the Decisions
    // payload carries NO candidate embeddings, and the judge's answer alone
    // selects the row.
    memory::clear_pending_memory(sid);
    memory::clear_injected_memories(sid);
}
