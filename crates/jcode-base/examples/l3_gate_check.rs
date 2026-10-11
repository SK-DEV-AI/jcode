//! l3_gate_check: exercise the REAL `enrich_row_with_anchors` API over the
//! REAL L3 gate fixture rows (acceptance-path proof, NOT a shipped artifact).
//!
//! Reads the three l3 fixture files, runs the cited-anchors entry point on
//! every writer row (the writer header stands in for LLM output: its
//! anchors are what the model cited, its header_text what it generated),
//! and prints per-class outcomes. Expected: grounded rows Ok(Some) with
//! anchors preserved verbatim, spanless rows Err(Spanless), dangling rows
//! Err(DanglingAnchor/IdentifierLeak). Any deviation = the product module
//! and the gate disagree about the same data.
//!
//! Usage:
//!   cargo run -q -p jcode-base --example l3_gate_check -- <fixtures/l3 dir>

use jcode_base::memory_headers::{EnrichError, HeaderAnchor, enrich_row_with_anchors};
use std::collections::HashMap;

fn main() {
    let dir = std::env::args().nth(1).expect("usage: l3_gate_check <dir>");
    let mut turns: HashMap<String, Vec<String>> = HashMap::new();
    for line in std::fs::read_to_string(format!("{dir}/l3-sessions.jsonl"))
        .expect("read sessions")
        .lines()
    {
        let v: serde_json::Value = serde_json::from_str(line).expect("session parses");
        let texts: Vec<String> = v["turns"]
            .as_array()
            .expect("turns")
            .iter()
            .map(|t| t["text"].as_str().expect("text").to_string())
            .collect();
        turns.insert(v["id"].as_str().expect("id").to_string(), texts);
    }
    let mut gold: HashMap<String, String> = HashMap::new();
    for line in std::fs::read_to_string(format!("{dir}/l3-gold.jsonl"))
        .expect("read gold")
        .lines()
    {
        let v: serde_json::Value = serde_json::from_str(line).expect("gold parses");
        gold.insert(
            v["id"].as_str().expect("id").to_string(),
            v["gold"].as_str().expect("gold").to_string(),
        );
    }
    // (class, ok_some, err_spanless, err_other)
    let mut stats: HashMap<String, (usize, usize, usize, usize)> = HashMap::new();
    let mut mismatches: Vec<String> = Vec::new();
    for line in std::fs::read_to_string(format!("{dir}/l3-writer.jsonl"))
        .expect("read writer")
        .lines()
    {
        let v: serde_json::Value = serde_json::from_str(line).expect("row parses");
        let id = v["id"].as_str().expect("id");
        let sid = v["session"].as_str().expect("session");
        let content = v["content"].as_str().expect("content");
        let raw = turns.get(sid).expect("session turns");
        let refs: Vec<&str> = raw.iter().map(String::as_str).collect();
        // The writer header IS the stand-in LLM output: pass its anchors as
        // cited (what the model claims) and its header_text as generated.
        // Null-header rows pass empty citations (abstention, not forgery).
        let (header_text, cited): (String, Vec<HeaderAnchor>) = match v.get("header") {
            Some(h) if h.is_object() => (
                h["header_text"].as_str().expect("header_text").to_string(),
                h["anchors"]
                    .as_array()
                    .expect("anchors")
                    .iter()
                    .map(|a| HeaderAnchor {
                        span_id: a["span_id"].as_str().expect("span_id").to_string(),
                        quote: a["quote"].as_str().expect("quote").to_string(),
                    })
                    .collect(),
            ),
            None => ("session context note".to_string(), Vec::new()),
            _ => ("session context note".to_string(), Vec::new()),
        };
        let out = enrich_row_with_anchors(content, &refs, &header_text, &cited, true);
        let class = gold.get(id).expect("gold").clone();
        let entry = stats.entry(class.clone()).or_insert((0, 0, 0, 0));
        entry.0 += 1;
        let anchors_preserved = match &out {
            Ok(Some(row)) => row.header.anchors == cited,
            _ => false,
        };
        match (&class as &str, &out) {
            ("grounded", Ok(Some(_))) if anchors_preserved => entry.1 += 1,
            ("spanless-no-header", Err(EnrichError::Spanless)) => entry.2 += 1,
            ("spanless-headered", Err(EnrichError::Spanless)) => entry.2 += 1,
            ("dangling", Err(EnrichError::DanglingAnchor(_))) => entry.3 += 1,
            ("dangling", Err(EnrichError::IdentifierLeak(_))) => entry.3 += 1,
            _ => mismatches.push(format!("{id} class={class} out={out:?}")),
        }
    }
    let mut classes: Vec<_> = stats.into_iter().collect();
    classes.sort();
    for (class, (n, ok, spanless, other)) in &classes {
        println!("{class}: n={n} ok_some={ok} err_spanless={spanless} err_other={other}");
    }
    if mismatches.is_empty() {
        println!("PRODUCT-GATE-AGREE: all 36 rows");
    } else {
        println!("MISMATCHES ({})", mismatches.len());
        for m in &mismatches {
            println!("  {m}");
        }
        std::process::exit(1);
    }
}
