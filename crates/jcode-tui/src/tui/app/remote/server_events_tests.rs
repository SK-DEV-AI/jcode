//! Tests for the client-side runtime-skew detector in `server_events.rs`.
//!
//! The detector exists because dev builds are unorderable on purpose (#277/#291)
//! and that refusal, correct for ordering, used to hide dev-vs-dev skew
//! entirely. These tests pin down the identity rule: different commit id (or
//! different release line) with at least one unorderable side is skew, and it
//! is only ever reported as a notice, never as a newer/older claim.

use super::{
    RuntimeSkewKind, detect_runtime_skew, parse_base_semver, parse_runtime_build_identity,
    runtime_skew_notice, version_commit_id,
};

const CLIENT: &str = "v0.99.291-dev (08aa23d8c1f4e5b6a7c8d9e0f1a2b3c4d5e6f7a8)";
const STALE_SERVER: &str = "v0.99.282-dev (79f115ffd6a25514e6693f66fa79eb47f3226d0a)";
const SAME_LINE_OTHER_COMMIT: &str = "v0.99.291-dev (79f115ffd6a25514e6693f66fa79eb47f3226d0a)";

#[test]
fn base_semver_is_extracted_from_dev_and_dirty_versions() {
    assert_eq!(parse_base_semver(STALE_SERVER), Some((0, 99, 282)));
    assert_eq!(
        parse_base_semver("v0.99.291-dev (08aa23d8, dirty)"),
        Some((0, 99, 291))
    );
    assert_eq!(parse_base_semver("v0.17.0 (d741696f)"), Some((0, 17, 0)));
    assert_eq!(parse_base_semver("0.14.2"), Some((0, 14, 2)));
    assert_eq!(parse_base_semver("unknown"), None);
    assert_eq!(parse_base_semver(""), None);
}

#[test]
fn commit_id_is_read_from_the_parenthesised_part() {
    assert_eq!(
        version_commit_id(STALE_SERVER),
        Some("79f115ffd6a25514e6693f66fa79eb47f3226d0a")
    );
    assert_eq!(
        version_commit_id("v0.99.291-dev (08aa23d8c, dirty)"),
        Some("08aa23d8c")
    );
    // Too short / not hex / absent: no identity claim.
    assert_eq!(version_commit_id("v0.99.291-dev (abc)"), None);
    assert_eq!(version_commit_id("v0.99.291-dev (unknown)"), None);
    assert_eq!(version_commit_id("v0.99.291-dev"), None);
}

#[test]
fn runtime_identity_keeps_dev_builds_unorderable_but_identifiable() {
    let identity = parse_runtime_build_identity(STALE_SERVER).expect("dev version parses");
    assert_eq!(identity.base, (0, 99, 282));
    assert!(identity.commit.is_some());
    // Ordering still refuses dev builds; identity parsing must not change that.
    assert!(!identity.orderable);
    assert!(
        parse_runtime_build_identity("v0.17.0 (d741696f)")
            .expect("release parses")
            .orderable
    );
}

#[test]
fn two_dev_builds_with_different_commits_are_skew() {
    // Same release line, different commits.
    assert_eq!(
        detect_runtime_skew(SAME_LINE_OTHER_COMMIT, CLIENT),
        Some(RuntimeSkewKind::DifferentBuild)
    );
    assert_eq!(
        detect_runtime_skew(CLIENT, SAME_LINE_OTHER_COMMIT),
        Some(RuntimeSkewKind::DifferentBuild)
    );
}

#[test]
fn the_2026_10_21_incident_pair_is_skew_on_different_release_lines() {
    // `v0.99.282-dev` daemon against a `v0.99.291-dev` client: the base semver
    // differs, so identity already proves different code - hashes are not the
    // only signal.
    assert_eq!(
        detect_runtime_skew(STALE_SERVER, CLIENT),
        Some(RuntimeSkewKind::DifferentBase)
    );
    assert_eq!(
        detect_runtime_skew(CLIENT, STALE_SERVER),
        Some(RuntimeSkewKind::DifferentBase)
    );
}

#[test]
fn two_dev_builds_of_the_same_commit_are_not_skew() {
    let short = "v0.99.291-dev (08aa23d8c)";
    let full = "v0.99.291-dev (08aa23d8c1f4e5b6a7c8d9e0f1a2b3c4d5e6f7a8)";
    assert_eq!(detect_runtime_skew(full, short), None);
    assert_eq!(detect_runtime_skew(short, full), None);
    assert_eq!(
        detect_runtime_skew(short, "v0.99.291-dev (08aa23d8c)"),
        None
    );
}

#[test]
fn a_dirty_tree_is_a_different_build_even_on_the_same_commit() {
    assert_eq!(
        detect_runtime_skew(
            "v0.99.291-dev (08aa23d8c, dirty)",
            "v0.99.291-dev (08aa23d8c)"
        ),
        Some(RuntimeSkewKind::DifferentBuild)
    );
}

#[test]
fn different_release_lines_are_skew_when_a_side_is_unorderable() {
    assert_eq!(
        detect_runtime_skew(
            STALE_SERVER,
            "v0.99.289-dev (08aa23d8c1f4e5b6a7c8d9e0f1a2b3c4d5e6f7a8)"
        ),
        Some(RuntimeSkewKind::DifferentBase)
    );
    assert_eq!(
        detect_runtime_skew("v0.14.2-dev (38452185, dirty)", "v0.17.0 (d741696f)"),
        Some(RuntimeSkewKind::DifferentBase)
    );
}

#[test]
fn two_clean_releases_stay_with_the_existing_ordering_path() {
    // Both directions: this detector must never take over ordering, not even to
    // agree with it.
    assert_eq!(
        detect_runtime_skew("v0.14.2 (38452185)", "v0.17.0 (d741696f)"),
        None
    );
    assert_eq!(
        detect_runtime_skew("v0.17.0 (d741696f)", "v0.14.2 (38452185)"),
        None
    );
    assert_eq!(detect_runtime_skew("v0.17.0", "v0.17.0"), None);
}

#[test]
fn unknown_identity_is_never_reported_as_skew() {
    // Same release line, no commit id on one side: unprovable, so stay quiet.
    // (A DIFFERENT release line is provable without hashes; see the incident
    // test above.)
    assert_eq!(detect_runtime_skew("v0.99.291-dev", CLIENT), None);
    assert_eq!(
        detect_runtime_skew(SAME_LINE_OTHER_COMMIT, "v0.99.291-dev"),
        None
    );
    assert_eq!(detect_runtime_skew("unknown", CLIENT), None);
    assert_eq!(detect_runtime_skew(STALE_SERVER, "unknown"), None);
}

#[test]
fn skew_notice_fires_once_per_observed_server_build() {
    let notice = runtime_skew_notice(None, Some(STALE_SERVER), CLIENT, false)
        .expect("a stale dev server must produce a notice");
    assert!(
        notice.contains(STALE_SERVER),
        "notice names the server build: {notice}"
    );
    assert!(
        notice.contains(CLIENT),
        "notice names the client build: {notice}"
    );
    // Direction-neutral wording: identity, not ordering.
    let lowered = notice.to_ascii_lowercase();
    assert!(!lowered.contains("older"), "must not claim older: {notice}");
    assert!(!lowered.contains("newer"), "must not claim newer: {notice}");
    assert!(
        lowered.contains("nothing was reloaded"),
        "must say nothing reloaded: {notice}"
    );

    // Same identity already adopted: redeliveries and reconnects stay quiet.
    assert_eq!(
        runtime_skew_notice(Some(STALE_SERVER), Some(STALE_SERVER), CLIENT, false),
        None
    );
    // Server moved to a different build: announce that one.
    assert!(
        runtime_skew_notice(Some(STALE_SERVER), Some(CLIENT), CLIENT, false).is_none(),
        "client and server on the same build is not skew"
    );
    assert!(
        runtime_skew_notice(
            Some(STALE_SERVER),
            Some("v0.99.291-dev (deadbeef1234)"),
            CLIENT,
            false
        )
        .is_some()
    );
}

#[test]
fn allow_mismatch_and_missing_versions_suppress_the_notice() {
    assert_eq!(
        runtime_skew_notice(None, Some(STALE_SERVER), CLIENT, true),
        None,
        "JCODE_ALLOW_SERVER_VERSION_MISMATCH (or SSH remote) must silence the notice"
    );
    assert_eq!(runtime_skew_notice(None, None, CLIENT, false), None);
}
