use std::sync::{LazyLock, RwLock};

use jcode_provider_metadata::{is_safe_env_file_name, is_safe_env_key_name};

/// Fallback resolvers consulted by [`load_api_key_from_env_or_config`] after the
/// environment and config-file lookups fail. Higher-level crates register
/// resolvers at startup so this leaf crate does not need to depend on auth.
type ApiKeyFallbackResolver = fn(&str) -> Option<String>;

static API_KEY_FALLBACK_RESOLVERS: LazyLock<RwLock<Vec<ApiKeyFallbackResolver>>> =
    LazyLock::new(|| RwLock::new(Vec::new()));

/// Register a fallback API-key resolver consulted when env/config lookups miss.
pub fn register_api_key_fallback_resolver(resolver: ApiKeyFallbackResolver) {
    API_KEY_FALLBACK_RESOLVERS
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .push(resolver);
}

fn resolve_api_key_fallback(env_key: &str) -> Option<String> {
    let resolvers = API_KEY_FALLBACK_RESOLVERS
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    for resolver in resolvers.iter() {
        if let Some(key) = resolver(env_key) {
            return Some(key);
        }
    }
    None
}

/// Characters that editors, terminals, and `cat` render invisibly but that
/// corrupt a credential when embedded in it. Rust's [`str::trim`] only removes
/// ASCII whitespace, so these survive a plain trim and silently break auth
/// (see GitHub issue #376). [`char::is_whitespace`] covers Unicode White_Space
/// (NBSP U+00A0, the en/em spaces U+2002-U+200A, line/paragraph separators,
/// etc.); the explicit cases below are zero-width characters and the BOM, which
/// are not classified as whitespace.
fn is_invisible_boundary_char(c: char) -> bool {
    c.is_whitespace()
        || matches!(
            c,
            '\u{200B}' // zero-width space
                | '\u{200C}' // zero-width non-joiner
                | '\u{200D}' // zero-width joiner
                | '\u{2060}' // word joiner
                | '\u{FEFF}' // BOM / zero-width no-break space
        )
}

/// Strip leading/trailing invisible (Unicode whitespace and zero-width)
/// characters and one optional layer of surrounding quotes from a loaded
/// secret or config value.
///
/// Exposed so other credential loaders (e.g. the Cursor key reader) can apply
/// the same sanitizing as [`load_api_key_from_env_or_config`].
pub fn sanitize_secret_value(raw: &str) -> &str {
    raw.trim_matches(is_invisible_boundary_char)
        .trim_matches('"')
        .trim_matches('\'')
        .trim_matches(is_invisible_boundary_char)
}

/// Sanitize a loaded value and surface a warning when Unicode invisible
/// characters were present, so the failure mode in issue #376 is no longer
/// silent. Returns `None` for values that are empty after sanitizing.
fn clean_loaded_value(raw: &str, env_key: &str) -> Option<String> {
    let cleaned = sanitize_secret_value(raw);
    if cleaned.is_empty() {
        return None;
    }
    // A plain ASCII trim is what we previously did; if it leaves a different
    // result than the Unicode-aware sanitize, hidden characters were stripped.
    let ascii_only = raw.trim().trim_matches('"').trim_matches('\'').trim();
    if ascii_only != cleaned {
        jcode_logging::warn(&format!(
            "Stripped Unicode invisible or non-ASCII whitespace characters from '{}' while loading credentials; verify the value contains no hidden characters",
            env_key
        ));
    }
    Some(cleaned.to_string())
}

pub fn load_api_key_from_env_or_config(env_key: &str, file_name: &str) -> Option<String> {
    if !is_safe_env_key_name(env_key) {
        jcode_logging::warn(&format!(
            "Ignoring invalid API key variable name '{}' while loading credentials",
            env_key
        ));
        return None;
    }
    if !is_safe_env_file_name(file_name) {
        jcode_logging::warn(&format!(
            "Ignoring invalid env file name '{}' while loading credentials",
            file_name
        ));
        return None;
    }

    if let Ok(key) = std::env::var(env_key)
        && let Some(key) = clean_loaded_value(&key, env_key)
    {
        return Some(key);
    }

    let config_path = jcode_storage::app_config_dir().ok()?.join(file_name);
    jcode_storage::harden_secret_file_permissions(&config_path);
    let content = std::fs::read_to_string(config_path).ok()?;
    let prefix = format!("{}=", env_key);

    for line in content.lines() {
        if let Some(key) = line.strip_prefix(&prefix)
            && let Some(key) = clean_loaded_value(key, env_key)
        {
            return Some(key);
        }
    }

    if env_key == "ZHIPU_API_KEY" {
        if let Ok(key) = std::env::var("ZAI_API_KEY")
            && let Some(key) = clean_loaded_value(&key, "ZAI_API_KEY")
        {
            return Some(key);
        }

        let legacy_prefix = "ZAI_API_KEY=";
        for line in content.lines() {
            if let Some(key) = line.strip_prefix(legacy_prefix)
                && let Some(key) = clean_loaded_value(key, "ZAI_API_KEY")
            {
                return Some(key);
            }
        }
    }

    if let Some(key) = resolve_api_key_fallback(env_key) {
        return Some(key);
    }

    None
}

pub fn load_env_value_from_env_or_config(env_key: &str, file_name: &str) -> Option<String> {
    if !is_safe_env_key_name(env_key) {
        jcode_logging::warn(&format!(
            "Ignoring invalid variable name '{}' while loading config value",
            env_key
        ));
        return None;
    }
    if !is_safe_env_file_name(file_name) {
        jcode_logging::warn(&format!(
            "Ignoring invalid env file name '{}' while loading config value",
            file_name
        ));
        return None;
    }

    if let Ok(value) = std::env::var(env_key)
        && let Some(value) = clean_loaded_value(&value, env_key)
    {
        return Some(value);
    }

    load_env_value_from_config_file(env_key, file_name)
}

/// Load a value only from the saved env file under the jcode config dir,
/// ignoring the process environment.
///
/// [`load_env_value_from_env_or_config`] prefers the process env var, which is
/// correct for ambient configuration but wrong right after an explicit
/// `/login`: a stale env var inherited by a long-lived server process would
/// silently win over the credential the user just saved (issue #453). This
/// reader lets the auth-change path resolve what the file actually contains.
pub fn load_env_value_from_config_file(env_key: &str, file_name: &str) -> Option<String> {
    if !is_safe_env_key_name(env_key) {
        jcode_logging::warn(&format!(
            "Ignoring invalid variable name '{}' while loading config value",
            env_key
        ));
        return None;
    }
    if !is_safe_env_file_name(file_name) {
        jcode_logging::warn(&format!(
            "Ignoring invalid env file name '{}' while loading config value",
            file_name
        ));
        return None;
    }

    let config_path = jcode_storage::app_config_dir().ok()?.join(file_name);
    jcode_storage::harden_secret_file_permissions(&config_path);
    let content = std::fs::read_to_string(config_path).ok()?;
    let prefix = format!("{}=", env_key);

    for line in content.lines() {
        if let Some(value) = line.strip_prefix(&prefix)
            && let Some(value) = clean_loaded_value(value, env_key)
        {
            return Some(value);
        }
    }

    None
}

pub fn save_env_value_to_env_file(
    env_key: &str,
    file_name: &str,
    value: Option<&str>,
) -> anyhow::Result<()> {
    if !is_safe_env_key_name(env_key) {
        anyhow::bail!("Invalid variable name: {}", env_key);
    }
    if !is_safe_env_file_name(file_name) {
        anyhow::bail!("Invalid env file name: {}", file_name);
    }
    // E-P1-3: the mirror writes into the live process env, where env wins
    // over file on every load — a secret saved here shadows later file
    // edits until restart (#1386) and lingers in-process after logout.
    // Secrets go through `save_named_api_key` (file-only); refuse
    // secret-shaped names on this path so a future caller cannot
    // re-open the hole with no tripwire.
    if is_secret_shaped_key_name(env_key) {
        anyhow::bail!(
            "Refusing to save secret-shaped key '{}' via the process-env mirror; use save_named_api_key (file-only)",
            env_key
        );
    }

    let config_dir = jcode_storage::app_config_dir()?;
    let file_path = config_dir.join(file_name);
    jcode_storage::upsert_env_file_value(&file_path, env_key, value)?;

    if let Some(value) = value {
        jcode_core::env::set_var(env_key, value);
    } else {
        jcode_core::env::remove_var(env_key);
    }

    Ok(())
}

/// True when `env_key` looks like it names a secret: contains
/// KEY/SECRET/TOKEN (case-insensitive). Callers pass compile-time
/// constants, so the scan is a cheap substring match, not a regex.
fn is_secret_shaped_key_name(env_key: &str) -> bool {
    let upper = env_key.to_ascii_uppercase();
    upper.contains("KEY") || upper.contains("SECRET") || upper.contains("TOKEN")
}

/// Persist a named API key to its provider env file, file-only.
///
/// Deliberately unlike [`save_env_value_to_env_file`]: no process env write.
/// Env wins over file in [`load_api_key_from_env_or_config`], so a `set_var`
/// here would shadow later file edits until restart (issue #1386).
pub fn save_named_api_key(env_file: &str, key_name: &str, key: &str) -> anyhow::Result<()> {
    if !is_safe_env_key_name(key_name) {
        anyhow::bail!("Invalid API key variable name: {}", key_name);
    }
    if !is_safe_env_file_name(env_file) {
        anyhow::bail!("Invalid env file name: {}", env_file);
    }

    let file_path = jcode_storage::app_config_dir()?.join(env_file);
    jcode_storage::upsert_env_file_value(&file_path, key_name, Some(key))?;
    Ok(())
}

/// Clear a named API key from its provider env file, file-only.
///
/// The clear half of [`save_named_api_key`]: removes the file line (via
/// `upsert_env_file_value` with `None`) and the live process env var,
/// without touching the process-env mirror write path. This is the
/// re-route target for logout/clear callers that previously passed key
/// NAMES through `save_env_value_to_env_file(..., None)` (E-P1-3: the
/// mirror now refuses secret-shaped names).
pub fn clear_named_api_key(env_file: &str, key_name: &str) -> anyhow::Result<()> {
    if !is_safe_env_key_name(key_name) {
        anyhow::bail!("Invalid API key variable name: {}", key_name);
    }
    if !is_safe_env_file_name(env_file) {
        anyhow::bail!("Invalid env file name: {}", env_file);
    }

    let file_path = jcode_storage::app_config_dir()?.join(env_file);
    jcode_storage::upsert_env_file_value(&file_path, key_name, None)?;
    jcode_core::env::remove_var(key_name);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsString;
    use std::sync::{Mutex, MutexGuard};

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    struct EnvGuard {
        _lock: MutexGuard<'static, ()>,
        saved: Vec<(&'static str, Option<OsString>)>,
    }

    impl EnvGuard {
        fn new(keys: &[&'static str]) -> Self {
            let lock = ENV_LOCK
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let saved = keys
                .iter()
                .map(|key| (*key, std::env::var_os(key)))
                .collect::<Vec<_>>();
            for key in keys {
                jcode_core::env::remove_var(key);
            }
            Self { _lock: lock, saved }
        }
    }

    impl Drop for EnvGuard {
        fn drop(&mut self) {
            for (key, value) in self.saved.drain(..) {
                match value {
                    Some(value) => jcode_core::env::set_var(key, value),
                    None => jcode_core::env::remove_var(key),
                }
            }
        }
    }

    #[test]
    fn loads_api_key_from_env_before_config_file() {
        let temp = tempfile::tempdir().expect("tempdir");
        let _guard = EnvGuard::new(&["JCODE_HOME", "JCODE_PROVIDER_ENV_TEST_KEY"]);
        jcode_core::env::set_var("JCODE_HOME", temp.path());

        // E-P1-3: secret-shaped names no longer go through the mirror;
        // file-only save + explicit env set preserves the test's intent
        // (env wins over file on load).
        save_named_api_key(
            "provider-env-test.env",
            "JCODE_PROVIDER_ENV_TEST_KEY",
            "file-key",
        )
        .expect("save file key");
        jcode_core::env::set_var("JCODE_PROVIDER_ENV_TEST_KEY", "env-key");

        assert_eq!(
            load_api_key_from_env_or_config("JCODE_PROVIDER_ENV_TEST_KEY", "provider-env-test.env")
                .as_deref(),
            Some("env-key")
        );
    }

    #[test]
    fn loads_and_removes_values_from_sandboxed_config_file() {
        let temp = tempfile::tempdir().expect("tempdir");
        let _guard = EnvGuard::new(&["JCODE_HOME", "JCODE_PROVIDER_ENV_TEST_VALUE"]);
        jcode_core::env::set_var("JCODE_HOME", temp.path());

        save_env_value_to_env_file(
            "JCODE_PROVIDER_ENV_TEST_VALUE",
            "provider-env-test.env",
            Some("file-value"),
        )
        .expect("save file value");

        jcode_core::env::remove_var("JCODE_PROVIDER_ENV_TEST_VALUE");
        assert_eq!(
            load_env_value_from_env_or_config(
                "JCODE_PROVIDER_ENV_TEST_VALUE",
                "provider-env-test.env"
            )
            .as_deref(),
            Some("file-value")
        );

        save_env_value_to_env_file(
            "JCODE_PROVIDER_ENV_TEST_VALUE",
            "provider-env-test.env",
            None,
        )
        .expect("remove file value");
        assert_eq!(
            load_env_value_from_env_or_config(
                "JCODE_PROVIDER_ENV_TEST_VALUE",
                "provider-env-test.env"
            ),
            None
        );
    }

    #[test]
    fn accepts_legacy_zai_key_for_zhipu() {
        let temp = tempfile::tempdir().expect("tempdir");
        let _guard = EnvGuard::new(&["JCODE_HOME", "ZHIPU_API_KEY", "ZAI_API_KEY"]);
        jcode_core::env::set_var("JCODE_HOME", temp.path());

        save_named_api_key("zai.env", "ZAI_API_KEY", "legacy-zai-key")
            .expect("save legacy key");
        jcode_core::env::remove_var("ZAI_API_KEY");

        assert_eq!(
            load_api_key_from_env_or_config("ZHIPU_API_KEY", "zai.env").as_deref(),
            Some("legacy-zai-key")
        );
    }

    #[test]
    fn save_named_api_key_writes_file_without_poisoning_process_env() {
        let temp = tempfile::tempdir().expect("tempdir");
        let _guard = EnvGuard::new(&["JCODE_HOME", "TEST_NAMED_API_KEY"]);
        jcode_core::env::set_var("JCODE_HOME", temp.path());

        save_named_api_key("test-named.env", "TEST_NAMED_API_KEY", "sk-live").expect("save key");

        assert_eq!(
            load_api_key_from_env_or_config("TEST_NAMED_API_KEY", "test-named.env").as_deref(),
            Some("sk-live"),
            "the env file must be the source of truth"
        );
        assert!(
            std::env::var_os("TEST_NAMED_API_KEY").is_none(),
            "saving must not poison the process env"
        );
    }

    /// The #1386 scenario end to end: a key pasted in `/login`, then corrected
    /// by editing the env file, must take effect on the next lookup without a
    /// restart.
    #[test]
    fn corrected_env_file_wins_after_a_saved_key() {
        let temp = tempfile::tempdir().expect("tempdir");
        let _guard = EnvGuard::new(&["JCODE_HOME", "TEST_CORRECTED_API_KEY"]);
        jcode_core::env::set_var("JCODE_HOME", temp.path());

        save_named_api_key("test-corrected.env", "TEST_CORRECTED_API_KEY", "sk-wrong")
            .expect("save pasted key");
        let file_path = jcode_storage::app_config_dir()
            .expect("config dir")
            .join("test-corrected.env");
        jcode_storage::upsert_env_file_value(
            &file_path,
            "TEST_CORRECTED_API_KEY",
            Some("sk-corrected"),
        )
        .expect("edit env file");

        assert_eq!(
            load_api_key_from_env_or_config("TEST_CORRECTED_API_KEY", "test-corrected.env")
                .as_deref(),
            Some("sk-corrected"),
            "an edited env file must not be shadowed by the earlier save"
        );
    }

    #[test]
    fn mirror_refuses_secret_shaped_names() {
        // E-P1-3: the mirror writes into the live process env, so a
        // secret saved here shadows later file edits until restart
        // (#1386). Secret-shaped names must fail LOUDLY on this path.
        // FAILS pre-fix (the mirror accepts any safe name).
        let temp = tempfile::tempdir().expect("tempdir");
        let _guard = EnvGuard::new(&[
            "JCODE_HOME",
            "TEST_MIRROR_API_KEY",
            "TEST_MIRROR_SECRET",
            "TEST_MIRROR_TOKEN",
            "JCODE_MIRROR_PLAIN_VALUE",
        ]);
        jcode_core::env::set_var("JCODE_HOME", temp.path());

        for key in [
            "TEST_MIRROR_API_KEY",
            "TEST_MIRROR_SECRET",
            "TEST_MIRROR_TOKEN",
        ] {
            let err = save_env_value_to_env_file(key, "mirror-guard.env", Some("v"))
                .expect_err("secret-shaped name must be refused");
            assert!(
                err.to_string().contains("save_named_api_key"),
                "error must point at the file-only path: {err}"
            );
            // Refused before any write: no file, no env.
            assert!(
                std::env::var_os(key).is_none(),
                "refused save must not touch process env"
            );
        }
        // Clearing is refused too (logout paths must use file-only).
        assert!(
            save_env_value_to_env_file("TEST_MIRROR_API_KEY", "mirror-guard.env", None)
                .is_err(),
            "secret-shaped clear must be refused"
        );
        // Non-secret config values still mirror (the live-read path).
        save_env_value_to_env_file(
            "JCODE_MIRROR_PLAIN_VALUE",
            "mirror-guard.env",
            Some("1"),
        )
        .expect("plain config value mirrors");
        assert_eq!(
            std::env::var("JCODE_MIRROR_PLAIN_VALUE").as_deref(),
            Ok("1")
        );
        save_env_value_to_env_file("JCODE_MIRROR_PLAIN_VALUE", "mirror-guard.env", None)
            .expect("plain clear mirrors");
        assert!(std::env::var_os("JCODE_MIRROR_PLAIN_VALUE").is_none());
    }

    #[test]
    fn sanitize_strips_unicode_invisible_characters() {
        // Zero-width space, BOM, NBSP, en space around the value.
        assert_eq!(
            sanitize_secret_value("\u{200B}sk-key123\u{FEFF}"),
            "sk-key123"
        );
        assert_eq!(sanitize_secret_value("\u{00A0}sk-key\u{2002}"), "sk-key");
        // Quotes plus invisible padding both stripped.
        assert_eq!(
            sanitize_secret_value("\u{FEFF}\"sk-quoted\"\u{200B}"),
            "sk-quoted"
        );
        // Interior characters are preserved.
        assert_eq!(
            sanitize_secret_value("sk-mid\u{200B}dle"),
            "sk-mid\u{200B}dle"
        );
        // Empty after sanitize.
        assert_eq!(sanitize_secret_value("\u{200B}\u{FEFF}"), "");
    }

    #[test]
    fn loads_api_key_with_zero_width_space_from_config_file() {
        let temp = tempfile::tempdir().expect("tempdir");
        let _guard = EnvGuard::new(&["JCODE_HOME", "JCODE_PROVIDER_FOO_API_KEY"]);
        jcode_core::env::set_var("JCODE_HOME", temp.path());

        // Write an env file with a U+200B zero-width space prefixed onto the key,
        // mirroring issue #376's reproduction.
        let config_dir = jcode_storage::app_config_dir().expect("config dir");
        std::fs::create_dir_all(&config_dir).expect("create config dir");
        std::fs::write(
            config_dir.join("provider-foo.env"),
            "JCODE_PROVIDER_FOO_API_KEY=\u{200B}sk-mykey123\n",
        )
        .expect("write env file");

        assert_eq!(
            load_api_key_from_env_or_config("JCODE_PROVIDER_FOO_API_KEY", "provider-foo.env")
                .as_deref(),
            Some("sk-mykey123")
        );
    }

    #[test]
    fn loads_api_key_with_invisible_chars_from_env_var() {
        let temp = tempfile::tempdir().expect("tempdir");
        let _guard = EnvGuard::new(&["JCODE_HOME", "JCODE_PROVIDER_BAR_API_KEY"]);
        jcode_core::env::set_var("JCODE_HOME", temp.path());
        // NBSP + BOM padding around the env-provided key.
        jcode_core::env::set_var("JCODE_PROVIDER_BAR_API_KEY", "\u{00A0}sk-env-key\u{FEFF}");

        assert_eq!(
            load_api_key_from_env_or_config("JCODE_PROVIDER_BAR_API_KEY", "provider-bar.env")
                .as_deref(),
            Some("sk-env-key")
        );
    }

}
