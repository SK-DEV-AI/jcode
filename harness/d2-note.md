# D2 judge-gating — harness note (2026-10-10)

Driver: `harness/d2-select-compare.sh` (new, `d2-` prefixed per task scope).
Experiment REPORT: `exec/fixwave4-d2/REPORT.md`. Pre-registration (written
before any run): `exec/fixwave4-d2/PREREG.md`.

- `adet`: deterministic arm — bench `metrics --config=prod_hybrid` on the
  frozen `phase3/{03-heldout,04-multihop}/blind/corpus-graph.json` ($0 local).
- `ajudge`: judge arm — real Jev `select` per blind query via shipped
  `memory search --semantic` against isolated JCODE_HOMEs seeded with the
  frozen graphs (byte-identical file the bench reads). Needs
  `JCODE_MEMORY_JEV_PROVIDER=proxy` (auto has no credential here); copies the
  proxy key into the scratch config dir (deleted after the run).
  Pool = full active set (11/19 rows, under the 72-cap).
- `score`: stratify by deterministic margin terciles + paired cells.
  Per-query deterministic scores come from the existing `stale_rank` helper
  (build: `dev_cargo.sh build --profile selfdev --features dev-bins,embeddings
  --bin stale_rank`; do NOT use `JCODE_DEV_FEATURE_PROFILE=full` — broken by
  another lane's uncommitted `config_file.rs` diff).

Result: ROUTE — judge +0.50 on confusables, -0.19 on clean, pooled tie +0.01.
Full numbers + routing spec + blocked list in the REPORT.
