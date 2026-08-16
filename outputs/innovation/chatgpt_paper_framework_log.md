# ChatGPT paper-framework consultation log

No secrets. Text-only pastes. ChatGPT = EXTERNAL ADVISOR only; local executor verifies citations and locks numbers.

## Session

| Field | Value |
|---|---|
| **Chat URL** | https://chatgpt.com/c/6a815c5c-de78-83ea-aefa-d879ace7e887 |
| **Title (UI)** | 数据验证与期刊定位 |
| **Date** | 2026-08-16 |
| **Web search** | ON (initial `WEB:` redirect; later “已搜索 17 个网站”) |
| **Model UI** | 极高 (thinking); first CONTEXT 2 reply aborted (“已停止思考”); CONTINUE prompt completed |

Related prior consult (fusion LOCO, not this framework chat):  
https://chatgpt.com/c/6a809cf8-c3dc-83ea-b4c1-298465accea6 → `chatgpt_consultation_log.md`

## What was asked

1. CONTEXT 1/2 — locked SurfHazard/VWBT numbers; I1–I4 + fusion; journal bounds (CE / EM&S; not Nature/Sci Adv).
2. CONTEXT 2/2 — web-search literature survey; model-paper architecture; section-by-section framework; fusion narrative risks.
3. CONTINUE — after aborted thinking: deliver A/B/C/D in English with real DOIs.

## ChatGPT advice (compressed)

- Genre: **diagnostic / deployment-validity benchmark**, not SOTA rip detector.
- Organizing idea: three mismatches — **domain** (camera LOCO), **construct** (visual vs ξ₀), **scale** (tide-conditioned BHI vs instantaneous rip).
- Model papers: **van der Grinten et al. 2025 CE** (honest ML limits on unseen data); **Shi & Cai 2025 EM&S** (held-out-site extrapolability). Adjacent contrast: **Sáez et al. 2026 CE** (target-domain TL+HITL) vs our **zero-shot LOCO**.
- Primary journal lean: **EM&S** if methods/evaluation lead; **Coastal Engineering** if I2 physics carries; **Comm. Earth Env.** only if I2 is strengthened.
- Fusion framing: mean 58.4% → full camera distribution → Horace 73.5% still below majority → tmmc 17.2%; never elevate leaky 86.8%.
- P0 hygiene: VWBT is **15 cameras / 6 sites**; call analysis a **7-camera LOCO subset**.
- I2 novelty = scale-mismatch falsification, not “tides affect breaking” (Yin et al. 2024 already).

## Local adopt / reject

| Advice | Decision |
|--------|----------|
| Three-mismatch organizing claim | **ADOPTED** → `paper_framework.md` |
| Model papers van der Grinten + Shi & Cai | **ADOPTED** after DOI verification |
| Sáez 2026 as complementary contrast (not style model) | **ADOPTED** |
| EM&S as cleaner primary if methods-led | **ADOPTED** as preferred; CE co-equal if I2-led |
| Comm. Earth Env. deferred | **ADOPTED** |
| Do not claim first multi-site breaking ML | **ADOPTED** |
| 7-cam vs 15-cam wording fix | **ADOPTED** |
| Do not flip RipVIS AUROC 0.41 → 0.59 | **ADOPTED** (already local policy) |
| Cluster-aware I2 permutation before submission | **NOTED** (pre-submission QA; not blocking framework) |
| Elevate fusion / 86.8% | **REJECTED** |
| Nature / Sci Adv | **REJECTED** |
| Fabricated or unverified DOIs into framework | **REJECTED** — see `literature_review.md` flags |

## GitHub code upload (this turn)

- `gh` **not installed**; project has **no `.git`**.
- Upload **blocked on tooling/auth**. Fallback: paste redacted text only (done for ChatGPT).
- User must install/authenticate `gh` (or init git + remote) if ChatGPT needs a public/private code URL later.

## Rate-limit note

Near end of session ChatGPT UI showed temporary “请求过于频繁” restriction on chat-history access; full A/B/C/D answer had already been generated and was captured locally.

## Follow-up (2026-08-16, Workstream A manuscript build)

- No new ChatGPT paste (narrative not stuck).
- Local manuscript + `paper/paper.html` built from `paper_framework.md`.
- Robertson CE 104902 authors **independently verified** via Crossref; Sun 2025 JGR Oceans still omitted.
- Build log: `outputs/innovation/paper_build_notes.md`.
