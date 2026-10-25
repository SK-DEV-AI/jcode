//! T14 P1 (2026-10-25): the deterministic constraint carry-forward.
//!
//! The compaction prompt asks the model to merge the previous summary and never
//! to soften a constraint. Nothing checked that it did. These tests pin the
//! backstop: a constraint the new summary lost comes back VERBATIM, and the
//! function can never remove or rewrite anything.

use super::reinstate_missing_constraints;

const PREVIOUS: &str = "\
## Summary

- **User constraints (verbatim):**
- never commit secrets to git
- do not restart the daemon; ask me first
- keep replies short
- **Task:** wire the carry-forward
- **Current state:** compiling
";

#[test]
fn a_dropped_constraint_is_reinstated_verbatim() {
    let new_summary = "\
## Summary

- **User constraints (verbatim):**
- never commit secrets to git
- keep replies short
- **Task:** wire the carry-forward
- **Current state:** compiling
";
    let (merged, reinstated) = reinstate_missing_constraints(Some(PREVIOUS), new_summary);
    assert_eq!(reinstated.len(), 1, "exactly one rule went missing");
    assert_eq!(reinstated[0], "do not restart the daemon; ask me first");
    assert!(
        merged.contains("- do not restart the daemon; ask me first"),
        "the rule must come back as a bullet: {merged}"
    );
    // Verbatim, not paraphrased, and the other sections are untouched.
    assert!(merged.contains("- **Task:** wire the carry-forward"));
    assert!(merged.contains("- **Current state:** compiling"));
}

#[test]
fn a_softened_constraint_counts_as_missing() {
    let new_summary = "\
## Summary

- **User constraints (verbatim):**
- never commit secrets to git
- try to avoid restarting the daemon
- keep replies short
";
    let (merged, reinstated) = reinstate_missing_constraints(Some(PREVIOUS), new_summary);
    assert_eq!(
        reinstated.len(),
        1,
        "a rewritten rule is a different rule, and it must be counted"
    );
    assert!(merged.contains("- do not restart the daemon; ask me first"));
    assert!(
        merged.contains("- try to avoid restarting the daemon"),
        "the model's wording stays; the original is ADDED, never swapped in"
    );
}

#[test]
fn a_vanished_constraint_section_is_recreated_at_the_top() {
    let new_summary = "\
## Summary

- **Task:** something else entirely
- **Current state:** compiling
";
    let (merged, reinstated) = reinstate_missing_constraints(Some(PREVIOUS), new_summary);
    assert_eq!(reinstated.len(), 3, "all three rules were lost");
    let first = merged.lines().next().unwrap_or_default();
    assert!(
        first.contains("User constraints"),
        "the section must come back BEFORE everything else, got: {first}"
    );
    for rule in [
        "never commit secrets to git",
        "do not restart the daemon; ask me first",
        "keep replies short",
    ] {
        assert!(merged.contains(rule), "missing {rule} in: {merged}");
    }
}

#[test]
fn a_complete_merge_is_returned_unchanged() {
    let new_summary = PREVIOUS.replace("compiling", "compiled");
    let (merged, reinstated) = reinstate_missing_constraints(Some(PREVIOUS), &new_summary);
    assert!(reinstated.is_empty(), "nothing was dropped");
    assert_eq!(merged, new_summary, "an unchanged summary stays byte-identical");
}

#[test]
fn no_previous_summary_is_a_no_op() {
    let (merged, reinstated) = reinstate_missing_constraints(None, "## Summary\n\n- **Task:** x\n");
    assert!(reinstated.is_empty());
    assert_eq!(merged, "## Summary\n\n- **Task:** x\n");
}

#[test]
fn a_previous_summary_with_no_constraints_is_a_no_op() {
    let previous = "## Summary\n\n- **Task:** x\n- **User constraints (verbatim):** none\n";
    let new_summary = "## Summary\n\n- **Task:** y\n";
    let (merged, reinstated) = reinstate_missing_constraints(Some(previous), new_summary);
    assert!(
        reinstated.is_empty(),
        "an explicitly empty constraint section carries nothing forward"
    );
    assert_eq!(merged, new_summary);
}
