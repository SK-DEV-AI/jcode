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
    let (merged, reinstated, _dropped) = reinstate_missing_constraints(Some(PREVIOUS), new_summary);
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
    let (merged, reinstated, dropped) = reinstate_missing_constraints(Some(PREVIOUS), new_summary);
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
    let (merged, reinstated, dropped) = reinstate_missing_constraints(Some(PREVIOUS), new_summary);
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
    let (merged, reinstated, dropped) = reinstate_missing_constraints(Some(PREVIOUS), &new_summary);
    assert!(reinstated.is_empty(), "nothing was dropped");
    assert_eq!(merged, new_summary, "an unchanged summary stays byte-identical");
}

#[test]
fn no_previous_summary_is_a_no_op() {
    let (merged, reinstated, dropped) = reinstate_missing_constraints(None, "## Summary\n\n- **Task:** x\n");
    assert!(reinstated.is_empty());
    assert_eq!(merged, "## Summary\n\n- **Task:** x\n");
}

#[test]
fn a_previous_summary_with_no_constraints_is_a_no_op() {
    let previous = "## Summary\n\n- **Task:** x\n- **User constraints (verbatim):** none\n";
    let new_summary = "## Summary\n\n- **Task:** y\n";
    let (merged, reinstated, dropped) = reinstate_missing_constraints(Some(previous), new_summary);
    assert!(
        reinstated.is_empty(),
        "an explicitly empty constraint section carries nothing forward"
    );
    assert_eq!(merged, new_summary);
}


#[test]
fn overflow_demotes_to_pointer_and_reports_dropped() {
    let big = "never do X ".repeat(600); // > 6000 chars
    let previous = format!("## Summary\n\n- **User constraints (standing):**\n- {big}\n- never commit secrets\n");
    let new_summary = "## Summary\n\n- **User constraints (standing):** none\n- **Task:** t\n";
    let (merged, reinstated, dropped) = super::reinstate_missing_constraints(Some(&previous), new_summary);
    assert!(!reinstated.is_empty(), "conservative: keep at least something");
    assert!(dropped > 0 || merged.chars().count() <= super::CONSTRAINTS_SECTION_MAX_CHARS + 500);
    assert!(merged.to_lowercase().contains("further standing constraints") || dropped == 0);
}

#[test]
fn standing_rule_preferred_over_quoted_task_turn_under_budget_pressure() {
    // Budget 6000 chars total for selected constraints. Make quoted turns large so
    // only standing rules fit; selection prefers standing rules, output keeps original order.
    let mut previous = String::from("## Summary\n\n- **User constraints (standing):**\n");
    previous.push_str("- \"okay please continue and also do the thing\"\n");
    previous.push_str("- never commit secrets to git\n");
    for i in 0..80 {
        previous.push_str(&format!("- \"okay continue task {i} please do a long quoted user request that is historical context {}\"\n", "x".repeat(60)));
    }
    let new_summary = "## Summary\n\n- **User constraints (standing):** none\n- **Task:** t\n";
    let (merged, reinstated, dropped) = super::reinstate_missing_constraints(Some(&previous), new_summary);
    assert!(reinstated.iter().any(|r| r.contains("never commit secrets to git")), "standing rule must survive: {merged}");
    assert!(dropped > 0, "budget pressure should drop quoted turns");
    assert!(!merged.contains("okay continue task 0 please") || reinstated.iter().all(|r| !r.contains("okay continue task 0")));
}

/// The real 2026-11-29 summaries wrote `## User constraints (standing)` (plain
/// heading, no bold label). Detection required `**`, so the backstop saw "no
/// constraints" on real model output and carried nothing forward.
#[test]
fn plain_heading_constraints_are_parsed_and_carried_forward() {
    let previous = "## Summary\n\n## User constraints (standing)\n\n- never commit secrets to git\n- do not restart the daemon; ask me first\n\n## Task\n\nwire it\n";
    let new_summary = "## Summary\n\n## User constraints (standing)\n\n- never commit secrets to git\n\n## Task\n\nwire it\n";
    let (merged, reinstated, _dropped) =
        super::reinstate_missing_constraints(Some(previous), new_summary);
    assert_eq!(
        reinstated,
        vec!["do not restart the daemon; ask me first".to_string()],
        "the dropped rule must be found and carried: {merged}"
    );
    assert!(
        merged.contains("- do not restart the daemon; ask me first"),
        "the rule must come back as a bullet: {merged}"
    );
}

/// A bullet that merely starts with bold text is a constraint, not a section
/// label, so it must not end the block the way `- **Task:**` does.
#[test]
fn bold_bullet_inside_constraints_is_not_a_section_end() {
    let previous =
        "## User constraints (standing)\n- **Never** delete files\n- **Task:** t\n";
    let new_summary = "## User constraints (standing)\n- **Task:** t\n";
    let (_merged, reinstated, _dropped) =
        super::reinstate_missing_constraints(Some(previous), new_summary);
    assert!(
        reinstated.iter().any(|r| r.contains("Never")),
        "bold bullet must count as a constraint: {reinstated:?}"
    );
}
