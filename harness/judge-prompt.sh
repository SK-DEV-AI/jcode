#!/bin/bash
# judge-prompt.sh — SINGLE SOURCE for the Tier-2 atomic-judge system prompt.
# Source this file; do not execute directly.
# P-H (audit2-judging-substrate): JUDGE_SYSTEM was copy-pasted across
# judge-calibrate.sh, judge-step3.sh, judge-step4.sh, and judge-retry.sh
# (same silent-divergence class as the LISTWISE_SYSTEM seam). All four now
# source this file. Parity is pinned by scripts/check_judge_prompt_parity.sh.
# Zero behavior change: the string below is byte-identical to the prior copies.

JUDGE_SYSTEM="You are a strict factuality grader for a memory-system acceptance harness. Verify short answers against pre-registered atomic facts. You are NOT generous: topical-but-vague answers FAIL. Output JSON only."
