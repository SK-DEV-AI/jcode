#!/usr/bin/env bash
# deploy-custom.sh — blessed deploy path for the custom sync-tip binary.
#
# USER ORDER (absolute, never violate): this script swaps the binary FILE
# only. It must NEVER kill, stop, restart, or signal any daemon process —
# no kill/pkill/killall, no `server stop/start/restart`, no signals, no
# boot-if-down tricks. After a successful swap it prints "new binary ready,
# restart at your convenience" and STOPS. The USER restarts jcode themselves
# when ready. Proven 2026-10-10: agent kill + user reboot + file swap raced
# the fresh daemon, leaving the new PID on a deleted inode and forcing a
# second restart. See docs/DEV-GUIDE.md section 10 and docs/INDEX.md.
#
# What it does (audit lane C-P1-2 + C-P1-3, QUEUED hygiene item 5):
#   1. Takes no args; always deploys current HEAD of sync/v0.90.0.
#      Refuses unless the checkout is ON sync/v0.90.0 and the tree is clean.
#   2. Builds with forced JCODE_BUILD_GIT_HASH so the embedded stamp cannot
#      lag the tip (build.rs deliberately watches no .git inputs, so a bare
#      `cargo build` may embed a PRE-change hash with POST-change code).
#   3. Archives the fresh binary to ~/.jcode/builds/versions/sync-<short>/jcode.
#   4. Swaps via cp-to-custom.new + atomic mv (never cp over the live file:
#      ETXTBSY while the daemon executes that inode; never symlink: the
#      wrapper expects custom to be a FILE).
#   5. Verifies the deployed file's --version contains the short hash.
#   6. Prints a TIMESTAMPED swap line + user-restart reminder, then stops.
set -euo pipefail

EXPECTED_BRANCH="sync/v0.90.0"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
BUILDS_DIR="${HOME}/.jcode/builds"
CUSTOM_BIN="${BUILDS_DIR}/custom"
SWAPPED_AT="${BUILDS_DIR}/custom.swapped-at"
WRAPPER="${HOME}/.local/bin/jcode-custom"

die() { printf 'deploy-custom: ERROR: %s\n' "$*" >&2; exit 1; }
log() { printf 'deploy-custom: %s\n' "$*"; }

[[ $# -eq 0 ]] || die "takes no arguments (always deploys current HEAD of ${EXPECTED_BRANCH})"

# (1) Guards: right branch, clean tree. All git queries run against THIS
# script's checkout (REPO_ROOT), so the result cannot depend on the caller's cwd.
branch="$(git -C "$REPO_ROOT" rev-parse --abbrev-ref HEAD)" || die "not a git checkout: ${REPO_ROOT}"
[[ "$branch" == "$EXPECTED_BRANCH" ]] || die "checkout is on '${branch}', expected '${EXPECTED_BRANCH}' — refusing to deploy from the wrong branch"
[[ -z "$(git -C "$REPO_ROOT" status --porcelain)" ]] || die "worktree dirty — commit or reset first (the stamp records HEAD, so a dirty tree would mislabel the binary)"

HEAD_FULL="$(git -C "$REPO_ROOT" rev-parse HEAD)" || die "cannot resolve HEAD"
HEAD_SHORT="$(git -C "$REPO_ROOT" rev-parse --short HEAD)" || die "cannot resolve short HEAD"
log "deploying HEAD ${HEAD_FULL} (short ${HEAD_SHORT}) from ${REPO_ROOT}"

# (2) Build with a forced full hash. build.rs embeds the env value verbatim
# (env_or_metadata_or_git, build.rs:33-40) and declares rerun-if-env-changed
# on it (build.rs:174), so this both refreshes the stamp and forces the
# metadata rebuild without `cargo clean`. Full (not short) hash: the short
# form is a prefix of it, so the short-hash verify in step 5 still matches.
# Mirrors DEV-GUIDE section 10 exactly: --profile selfdev -p jcode --bin jcode
# --features embeddings is LOAD-BEARING, not optional (2026-10-17, lesson 37).
# Without it crate::embedding resolves to embedding_stub.rs, every embed call
# returns Err, and ensure_embedding is FAIL-OPEN (memory.rs:193-196) — so rows
# are written with no vector, silently, forever. Every custom binary deployed
# before this fix was stubbed: the live one had 0 occurrences of
# "all-MiniLM-L6-v2" and 0 of "model.onnx" while stub markers were present.
# The fork's whole reason to exist is the memory system, whose heaviest
# ranking term is dense (rrf_dense_weight = 3.0), so the product must never
# ship without local embeddings. A stub build also makes backfill_embeddings a
# guaranteed no-op -- verify with the strings check in step 5b.
(
  cd "$REPO_ROOT"
  JCODE_BUILD_GIT_HASH="$HEAD_FULL" cargo build --profile selfdev -p jcode --bin jcode --features embeddings
)
FRESH_BIN="${REPO_ROOT}/target/selfdev/jcode"
[[ -x "$FRESH_BIN" ]] || die "fresh binary missing or not executable: ${FRESH_BIN}"
log "build OK: ${FRESH_BIN}"

# (3) Archive under versions/ (existing convention: sync-<short>/jcode).
ARCHIVE_DIR="${BUILDS_DIR}/versions/sync-${HEAD_SHORT}"
mkdir -p "$ARCHIVE_DIR"
cp "$FRESH_BIN" "${ARCHIVE_DIR}/jcode"
chmod +x "${ARCHIVE_DIR}/jcode"
log "archived to ${ARCHIVE_DIR}/jcode"

# (4) VERIFY THE FRESH BINARY *BEFORE* THE SWAP. Every check that can reject
# this build lives here, while the bad binary is still quarantined at
# target/selfdev/jcode and ~/.jcode/builds/custom is untouched. Both checks are
# offline and work identically on a non-deployed path:
#   - `--version` is answered entirely from the COMPILE-TIME stamp
#     (jcode-build-meta/build.rs embeds JCODE_BUILD_GIT_HASH via env!); it never
#     reads git, never contacts a daemon, never touches a socket.
#   - `strings` reads the file itself.
# Order matters: the earlier revision verified AFTER `mv -f`, so a stub build
# landed in ~/.jcode/builds/custom and was only THEN rejected — the gate
# protected the report, not the live path. scripts/test_deploy_custom_feature_gate.sh
# pins gate-before-swap ordering.
# (4a) Version stamp. A bare-binary --version: no daemon contact, no socket, no
# side effects (deliberately NOT `$WRAPPER --version` unconditionally — the
# wrapper boots a daemon via `serve` when no listener exists, and this script
# must never start, stop, or signal any daemon).
file_version="$("$FRESH_BIN" --version 2>&1)" || die "--version failed on fresh binary ${FRESH_BIN}"
[[ "$file_version" == *"$HEAD_SHORT"* ]] || die "version '${file_version}' does not contain short hash ${HEAD_SHORT} — stamp lagged, refusing to bless this binary"
log "version OK: ${file_version}"

# (4b) GATING FEATURE GATE. The --version stamp above proves the binary is
# built from HEAD, but NOT which FEATURES it was built with — and a stub build
# carries a perfectly correct stamp. This exact gap shipped 2026-10-16/17: the
# version said v0.98.147-dev (e9deddf81) and was nonetheless embedding-less,
# so 85.3% of the corpus silently carried no vector. A missing feature and a
# broken feature are indistinguishable from the data, so assert on the binary
# itself: the real model name MUST be present and the stub marker MUST NOT be.
# Refuse to bless a stubbed binary. (lesson 37)
stub_count="$(strings -a "$FRESH_BIN" 2>/dev/null | grep -c 'Embeddings feature not compiled in this build' || true)"
model_count="$(strings -a "$FRESH_BIN" 2>/dev/null | grep -c 'all-MiniLM-L6-v2' || true)"
if [[ "${model_count:-0}" -eq 0 ]]; then
  die "fresh binary carries NO local embedding model (all-MiniLM-L6-v2 count=0) — built without --features embeddings; memory dense ranking would be silently inert. Refusing to bless. ~/.jcode/builds/custom is UNTOUCHED."
fi
if [[ "${stub_count:-0}" -ne 0 ]]; then
  die "fresh binary contains the embedding STUB marker (count=${stub_count}) despite the real model being present — mixed build, refusing to bless. ~/.jcode/builds/custom is UNTOUCHED."
fi
log "feature gate OK: local embeddings present (model markers=${model_count}, stub markers=0)"

# (5) Atomic swap: copy to a temp name, then rename over the live file.
# rename(2) is atomic and never touches the running inode in place, so the
# live daemon keeps executing the old file while the path flips at once.
# Only a binary that already passed (4a) and (4b) reaches this point.
cp "$FRESH_BIN" "${CUSTOM_BIN}.new"
[[ -f "${CUSTOM_BIN}.new" && ! -L "${CUSTOM_BIN}.new" ]] || die "temp binary is not a regular file: ${CUSTOM_BIN}.new"
mv -f "${CUSTOM_BIN}.new" "$CUSTOM_BIN"
[[ -f "$CUSTOM_BIN" && ! -L "$CUSTOM_BIN" && -x "$CUSTOM_BIN" ]] || die "deployed binary is not an executable regular file: ${CUSTOM_BIN}"
date -u +"%Y-%m-%dT%H:%M:%SZ" > "$SWAPPED_AT"
log "swapped ${CUSTOM_BIN} (swap recorded in ${SWAPPED_AT})"

# (5b) ADVANCE THE CHANNELS onto this build. THE RECURRENCE FIX.
#
# On 2026-10-21 the live daemon was found running UPSTREAM's v0.99.0 release
# instead of this fork: a release install had repointed all three channels
# (~/.jcode/builds/{current,stable,shared-server}/jcode) at versions/0.99.0, and a
# forced reload then exec'd it. The fork's binary was on NO channel, so the
# reload path could not pick it.
#
# The reload path's candidate selection is
# `shared_server_update_candidate` (jcode-build-support/src/paths.rs:471-488):
# for a non-selfdev session it uses `shared-server` ONLY IF the shared-server
# marker EQUALS the stable or current marker
# (`shared_server_channel_is_current_enough`, paths.rs:490-515) -- otherwise it
# SILENTLY FALLS THROUGH to `stable`. And the downgrade guard
# (jcode-app-core/src/server/util.rs:254-263) compares MTIMES ONLY.
#
# So THREE things must hold together, or the channel advance does nothing:
#   (a) the channel SYMLINK must point at this build;
#   (b) the channel MARKER must be the versions/<dir> NAME (`sync-<short>`),
#       because `version_binary_path` (storage_helpers.rs:44-49) resolves
#       `versions/<marker>/jcode` -- NOT a version string;
#   (c) the build must be NEWER by mtime than whatever payload is running, or
#       the guard calls it a downgrade and blocks the reload.
#
# We therefore write the marker as `sync-${HEAD_SHORT}` into ALL THREE channels
# and keep them consistent (shared == stable == current), which satisfies (a),
# (b) and the currency check. (c) holds because this archive was written just
# now, i.e. it is newer than any payload installed before this deploy.
#
# This is ADVISORY but it is the difference between "the reload path can find
# the fork" and "the reload path can only find a release". It never restarts
# anything.
for ch in current stable shared-server; do
  ch_dir="${BUILDS_DIR}/${ch}"
  mkdir -p "$ch_dir"
  ln -sfn "${ARCHIVE_DIR}/jcode" "${ch_dir}/jcode"
  printf 'sync-%s\n' "$HEAD_SHORT" > "${BUILDS_DIR}/${ch}-version"
done
log "channels advanced to sync-${HEAD_SHORT} (current, stable, shared-server) -- the reload path can now find this build"

# Advisory-only wrapper check (never gating, never boots anything): only
# when a listener is already live on the custom socket. A mismatch here
# means the RUNNING daemon predates the file — covered by the restart
# reminder below, not by failing the deploy.
if [[ -x "$WRAPPER" ]]; then
  SOCKET="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/jcode-custom/jcode.sock"
  if python3 -c "import socket,sys; s=socket.socket(socket.AF_UNIX); s.settimeout(2); s.connect(sys.argv[1])" "$SOCKET" 2>/dev/null; then
    log "custom socket live — file verified; if the daemon predates this binary, restart at your convenience (this script never restarts it)"
  else
    log "no live custom daemon on ${SOCKET} — file verified, nothing to compare against"
  fi
else
  log "wrapper missing (${WRAPPER}) — file verified; reinstall the wrapper before relying on jcode-custom"
fi

# (6) Timestamped swap line + user-restart reminder. Then STOP — the user
# restarts the daemon themselves. NEVER add kill/restart/signal logic here.
swap_ts="$(cat "$SWAPPED_AT")"
log "SWAPPED custom at ${swap_ts} UTC -> ${HEAD_SHORT} (${file_version})"
printf 'deploy-custom: new binary ready (%s) — restart jcode at your convenience; this script never restarts the daemon.\n' "$file_version"
