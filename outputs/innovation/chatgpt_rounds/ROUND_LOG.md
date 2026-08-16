# ROUND_LOG — ChatGPT 5-round manuscript polish (SurfHazard / VWBT)

**Primary chat:** https://chatgpt.com/c/6a81f0b5-ee28-83ea-94a1-f7c0108d74d7  
**Polluted attempt (discarded):** https://chatgpt.com/c/6a81f023-9408-83ea-84bb-64805821e75e (cross-project contamination; not used)  
**Repo:** https://github.com/Coucou2016/SurfHazard-VWBT-wave-breaking  
**Baseline HEAD before this turn:** `528427d`

---

## Round 1 — Separation audit

| Field | Value |
|-------|--------|
| Brief | `outputs/innovation/chatgpt_rounds/r01_separation_audit.md` |
| Raw URL | https://raw.githubusercontent.com/Coucou2016/SurfHazard-VWBT-wave-breaking/main/outputs/innovation/chatgpt_rounds/r01_separation_audit.md |
| Chat URL | https://chatgpt.com/c/6a81f0b5-ee28-83ea-94a1-f7c0108d74d7 |
| Focus | Paper vs research-report separation; path/tooling scrub |

### ChatGPT key suggestions
1. Remove Status / Genre / One-sentence argument / Terminology ledger / Number-freeze table from submission manuscript.
2. Replace script paths, PNG/CSV filenames, `accounts/.env` runbook, and Chinese `待补充` with academic wording.
3. Soften “locked / CORE / Approved framing / Paper 2” into primary/fixed/deferred language.
4. Keep numbers frozen; KEEP paths in research report.

### Adopted (local verification)
- All of the above for `paper/manuscript_draft.md` (+ synced `paper/paper.md`). Evidence: local grep after edit finds no `outputs/`, `scripts/`, `accounts/`, `待补充`, Number freeze, or CORE headers in paper.
- Number-freeze ledger remains appropriate for report / this log, not the paper.

### Rejected / deferred
- Wholesale renaming of I1/I2/I3 study labels — **partially deferred** (kept as intentional test labels; CORE removed from headers).
- Regenerating missing forest/paired figures — **deferred** (not a separation issue; still not executed).

### Files changed (R1)
- `paper/manuscript_draft.md`, `paper/paper.md`
- `.gitignore` (allow `chatgpt_rounds/*.md`)
- this log + r01 brief

---

## Round 2 — Style imitation (pending)

See `r02_style_imitation.md`.
