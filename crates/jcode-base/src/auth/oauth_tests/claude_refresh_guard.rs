//! A7-16: `refresh_claude_tokens_for_account` must fail fast on a refresh
//! token the provider already rejected, mirroring the OpenAI pre-check.
//! Without the guard every catalog sweep pays a doomed round-trip per
//! rejected account. Sandbox + dummy credentials only; the rejected-token
//! case never reaches the network.
use super::*;

fn sandbox() -> crate::auth::test_sandbox::AuthTestSandbox {
    crate::auth::test_sandbox::AuthTestSandbox::new().expect("auth test sandbox")
}

#[tokio::test]
async fn claude_refresh_for_account_refuses_known_rejected_token() {
    let _sandbox = sandbox();
    let dead = "claude-dead-refresh-token-a716";
    crate::auth::refresh_state::record_permanent_rejection("claude", dead, "invalid_grant")
        .expect("record rejection");

    let err = crate::auth::oauth::refresh_claude_tokens_for_account(dead, "label-a716")
        .await
        .expect_err("a rejected token must fail before any network round-trip");
    assert!(
        err.to_string().contains("previously rejected"),
        "guard error must name the terminal state: {err:#}"
    );
    assert!(
        err.to_string().contains("jcode login"),
        "guard error must carry the re-login hint: {err:#}"
    );
}

#[tokio::test]
async fn claude_refresh_for_account_allows_unrejected_token_to_proceed() {
    // Companion pin: a token with no rejection history must NOT hit the
    // guard — it proceeds into the normal path (which fails here only
    // because there is no account/network in the sandbox).
    let _sandbox = sandbox();
    let fresh = "claude-fresh-refresh-token-a716";

    let err = crate::auth::oauth::refresh_claude_tokens_for_account(fresh, "label-a716")
        .await
        .expect_err("sandbox has no account or network, so refresh must fail");
    assert!(
        !err.to_string().contains("previously rejected"),
        "a healthy token must not hit the known-rejected guard: {err:#}"
    );
}
