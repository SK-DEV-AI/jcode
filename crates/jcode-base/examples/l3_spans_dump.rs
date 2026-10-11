//! l3_spans_dump: freeze R6 spans for the L3 gate fixtures (provenance tool).
//!
//! Reads an L3 sessions file (lines with `id` + `turns[].text`), runs the
//! REAL `extract_transcript` over each session's turns, and prints the
//! machine-extracted span arrays as JSON. Fixture `spans` are pasted from
//! this output, never hand-authored (a hand-written span id is
//! indistinguishable from a dangling-header test case).
//!
//! Usage:
//!   cargo run -q -p jcode-base --example l3_spans_dump -- <sessions.jsonl>

use jcode_base::evidence_spans::extract_transcript;
use std::collections::BTreeMap;

fn main() {
    let path = std::env::args()
        .nth(1)
        .expect("usage: l3_spans_dump <sessions.jsonl>");
    let body = std::fs::read_to_string(&path).expect("read sessions file");
    let mut out: BTreeMap<String, serde_json::Value> = BTreeMap::new();
    for line in body.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let v: serde_json::Value = serde_json::from_str(line).expect("session line parses");
        let id = v
            .get("id")
            .and_then(|s| s.as_str())
            .expect("session has id")
            .to_string();
        let turns: Vec<&str> = v
            .get("turns")
            .and_then(|t| t.as_array())
            .expect("session has turns")
            .iter()
            .map(|t| {
                t.get("text")
                    .and_then(|s| s.as_str())
                    .expect("turn has text")
            })
            .collect();
        let spans = extract_transcript(&turns);
        out.insert(id, serde_json::to_value(&spans).expect("spans serialize"));
    }
    println!("{}", serde_json::to_string_pretty(&out).expect("render"));
}
