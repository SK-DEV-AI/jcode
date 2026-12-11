use jcode_base::memory::{MemoryCategory, MemoryEntry, MemoryManager, project_memory_file};
use jcode_base::memory_graph::MemoryGraph;
use serde_json::Value;
use std::path::Path;

fn with_store(test: impl FnOnce(&MemoryManager, &Path)) {
    static ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _lock = ENV_LOCK.lock().unwrap_or_else(|err| err.into_inner());
    let home = tempfile::tempdir().unwrap();
    struct RestoreEnv(&'static str, Option<std::ffi::OsString>);
    impl Drop for RestoreEnv {
        fn drop(&mut self) {
            match self.1.take() {
                Some(value) => jcode_base::env::set_var(self.0, value),
                None => jcode_base::env::remove_var(self.0),
            }
        }
    }
    let _home = RestoreEnv("JCODE_HOME", std::env::var_os("JCODE_HOME"));
    let _backend = RestoreEnv(
        "JCODE_MEMORY_EMBEDDING_BACKEND",
        std::env::var_os("JCODE_MEMORY_EMBEDDING_BACKEND"),
    );
    jcode_base::env::set_var("JCODE_HOME", home.path());
    jcode_base::env::set_var("JCODE_MEMORY_EMBEDDING_BACKEND", "local");
    let project = home.path().join("project");
    std::fs::create_dir(&project).unwrap();
    let graph_path = project_memory_file(&project).unwrap();
    assert!(graph_path.starts_with(home.path()));
    test(&MemoryManager::new().with_project_dir(project), &graph_path);
}

fn stored(path: &Path, id: &str) -> Value {
    let graph: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let row = graph["memories"][id].clone();
    assert_eq!(row["id"], id);
    row
}

#[test]
fn remember_rewrite_recovers_missing_embedding() {
    with_store(|manager, path| {
        // Create a historical gap in an isolated store without running backfill.
        let old = MemoryEntry::new(MemoryCategory::Fact, "The test tram runs hourly");
        let mut graph = MemoryGraph::new();
        let id = graph.add_memory(old.clone());
        manager.save_project_graph(&graph).unwrap();
        assert!(stored(path, &id)["embedding_model"].is_null());

        let banked_id = manager
            .remember_project(old.with_embedding_for_model(vec![0.0, 1.0], "test-model"))
            .unwrap();
        assert_eq!(banked_id, id, "an exact duplicate must reinforce in place");
        let row = stored(path, &id);
        assert_eq!(row["embedding_model"], "test-model");
        assert_eq!(row["embedding"], serde_json::json!([0.0, 1.0]));
        assert!(row["embedding_deferred"].is_null());
        assert_eq!(row["strength"], 2);
    });
}

// Exercise the actual stub, not a test double or a model-download failure.
#[cfg(not(feature = "embeddings"))]
#[test]
fn remember_write_marks_embedding_deferred() {
    with_store(|manager, path| {
        let entry = MemoryEntry::new(MemoryCategory::Fact, "The test ferry runs daily");
        let id = manager.remember_project(entry.clone()).unwrap();
        let row = stored(path, &id);
        assert_eq!(row["active"], true);
        assert!(row["embedding"].is_null());
        assert!(row["embedding_model"].is_null());
        assert_eq!(row["embedding_deferred"], "backend_error");

        let revived = manager
            .remember_project(entry.with_embedding_for_model(vec![1.0, 0.0], "test-model"))
            .unwrap();
        assert_eq!(revived, id);
        let row = stored(path, &id);
        assert_eq!(row["embedding_model"], "test-model");
        assert!(row["embedding_deferred"].is_null());
    });
}

#[test]
fn goal_upsert_defers_without_losing_a_supplied_embedding() {
    with_store(|manager, path| {
        let mut entry = MemoryEntry::new(MemoryCategory::Custom("goal".into()), "Goal: Ship MVP");
        entry.id = "goal:ship-mvp".into();
        let id = manager.upsert_project_memory(entry.clone()).unwrap();
        let row = stored(path, &id);
        assert!(row["embedding"].is_null());
        assert!(row["embedding_model"].is_null());
        assert_eq!(row["embedding_deferred"], "upsert_without_embedding");

        entry.content = "Goal: Ship MVP to testers".into();
        let embedded = entry
            .clone()
            .with_embedding_for_model(vec![0.5, 1.0], "test-model");
        assert_eq!(manager.upsert_project_memory(embedded).unwrap(), id);
        let row = stored(path, &id);
        assert_eq!(row["content"], entry.content.as_str());
        assert_eq!(row["embedding_model"], "test-model");
        assert_eq!(row["embedding"], serde_json::json!([0.5, 1.0]));
        assert!(row["embedding_deferred"].is_null());

        // Repeating unchanged content while no vector is supplied must not
        // replace the intact pair with the incoming deferral marker.
        assert_eq!(manager.upsert_project_memory(entry.clone()).unwrap(), id);
        let repeated = stored(path, &id);
        assert_eq!(repeated["embedding"], row["embedding"]);
        assert_eq!(repeated["embedding_model"], row["embedding_model"]);
        assert!(repeated["embedding_deferred"].is_null());

        entry.content = "Goal: Ship MVP publicly".into();
        assert_eq!(manager.upsert_project_memory(entry).unwrap(), id);
        let row = stored(path, &id);
        assert!(row["embedding"].is_null());
        assert!(row["embedding_model"].is_null());
        assert_eq!(row["embedding_deferred"], "upsert_without_embedding");
    });
}

#[test]
fn legacy_store_migration_records_missing_embedding_without_losing_vectors() {
    with_store(|manager, path| {
        let pending = MemoryEntry::new(MemoryCategory::Fact, "Old note without a vector");
        let embedded = MemoryEntry::new(MemoryCategory::Fact, "Old note with a tagged vector")
            .with_embedding_for_model(vec![1.0, 0.0], "old-model");
        let untagged = MemoryEntry::new(MemoryCategory::Fact, "Old note with a MiniLM vector")
            .with_embedding(vec![0.0, 1.0]);
        let legacy = serde_json::json!({"entries": [&pending, &embedded, &untagged]});
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, serde_json::to_vec(&legacy).unwrap()).unwrap();

        manager.load_project_graph().unwrap();
        let pending = stored(path, &pending.id);
        assert!(pending["embedding"].is_null());
        assert!(pending["embedding_model"].is_null());
        assert_eq!(pending["embedding_deferred"], "legacy_store_migration");
        let embedded = stored(path, &embedded.id);
        assert_eq!(embedded["embedding"], serde_json::json!([1.0, 0.0]));
        assert_eq!(embedded["embedding_model"], "old-model");
        assert!(embedded["embedding_deferred"].is_null());
        let untagged = stored(path, &untagged.id);
        assert_eq!(untagged["embedding"], serde_json::json!([0.0, 1.0]));
        assert_eq!(untagged["embedding_model"], "minilm-l6-v2");
        assert!(untagged["embedding_deferred"].is_null());
    });
}
