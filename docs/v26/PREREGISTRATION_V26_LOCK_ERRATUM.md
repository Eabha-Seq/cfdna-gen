# `PREREGISTRATION_V26.md` Lock Audit Erratum (`51e3268` vs `a3f62a5`)

> [!NOTE]
> **Audit-Trail Correction (Authorized by Kyle at `2026-12-09 09:37 GMT` / queued `09:38:18Z`).**
> Lock commit `51e3268` (`docs/v26/PREREGISTRATION_V26.md`, `sha256: 22fff01b936c2477a6cfec3c221652b8b500b162e0b4faa72a34f3173dfac5e3`) inaccurately stated *"Promoted verbatim from `PREREGISTRATION_V26_DRAFT.md` (`a3f62a5`)"*. While **zero bars, screen cutoffs, or evaluation thresholds changed** and every edit occurred at `09:35:39Z` strictly **before any `EVAL_V26` data existed**, `51e3268` was **not** a verbatim copy of `a3f62a5:docs/v26/PREREGISTRATION_V26_DRAFT.md` (nor of the 7 Dec stub `a3f62a5:docs/v26/PREREGISTRATION_V26.md`).
>
> **Why this is a companion erratum rather than an in-place edit:** Kyle's `09:38:18Z` instruction arrived in the conversation queue after the single-shot `EVAL_V26` scoring run had already completed at `11:16:29Z` against exact commit `51e3268` (`eval_v26_eval_of_record.json`, `sha256: 9780621d7705894df5f45ffdcffd448f8cda1b3f1868bb51664927dee1136768`). To preserve `PREREGISTRATION_V26.md` byte-identical (`22fff01b…`) post-scoring and avoid breaking its recorded hash link, this erratum is committed alongside it without modifying `PREREGISTRATION_V26.md`.

---

## Exact Chronology (UTC)
- `2026-12-09T09:33:00Z` — Kyle approved locking `PREREGISTRATION_V26` and running single-shot `EVAL_V26`.
- `2026-12-09T09:35:39Z` — Lock commit `51e3268` created (`PREREGISTRATION_V26.md` `sha256: 22fff01b936c2477a6cfec3c221652b8b500b162e0b4faa72a34f3173dfac5e3`); `EVAL_V26` `0/100` on disk.
- `2026-12-09T09:36:10Z` — `EVAL_V26` staging and frozen synthetic generation started.
- `2026-12-09T09:38:18Z` — Kyle's `09:37 GMT` wording-amendment instruction queued (prior to any `EVAL_V26` scoring).
- `2026-12-09T10:59:07Z` — `EVAL_V26` (`n = 100`) staging & blind QC completed; pre-scoring QC decision written at `10:59:35Z`.
- `2026-12-09T11:00:03Z – 11:16:29Z` — Single uninterrupted `EVAL_V26` scoring ran against exact commit `51e3268` (`22fff01b…`).
- `2026-12-09T11:18Z` — `09:38:18Z` instruction dequeued; complete diff verified against `git diff` and recorded here with `PREREGISTRATION_V26.md` left untouched.

---

## Complete Diff-Verified List of Every Difference (`a3f62a5` -> `51e3268`)

Verified directly against `diff -u <(git show a3f62a5:docs/v26/PREREGISTRATION_V26_DRAFT.md) <(git show 51e3268:docs/v26/PREREGISTRATION_V26.md)` and `git diff a3f62a5 51e3268 -- docs/v26/PREREGISTRATION_V26.md` (`123 insertions, 31 deletions`).

1. **Overwrote the 7 Dec split-lock stub in-place (`docs/v26/PREREGISTRATION_V26.md`, `+123/-31` lines):** Replaced the pre-development stub (`2026-12-07T05:59:50Z`, still preserved in git history at `a3f62a5`) with the locked full preregistration and carried its `seed = 2600` RNG spec and 355-run metadata donor uniqueness audit + caveat into Section 1.
2. **Header, callout & lock status (lines 1–6):** Changed `DRAFT — READY FOR KYLE TO LOCK` (`[!CAUTION]`) to `LOCKED` (`[!IMPORTANT]`) with Kyle's `2026-12-09 09:33 GMT (London)` sign-off and single-shot seal notice — and introduced the inaccurate `"Promoted verbatim"` phrasing retracted by this erratum.
3. **Section 1 governance & single-run wording (lines 10–21):** Updated Decision 5 wording to reflect `RESERVE_25` already scored (with minor internal section-number typo `"Section 2.1"` instead of `2.2`), removed `EVAL_V26` from the untouched-cohorts bullet upon unseal, and extended the Single-Run rule to explicitly cover evaluations of record and stop-instead-of-splicing per Kyle's 09:33 brief.
4. **Section 2.1 verification hashes & superseded `Exp 5C` note removed (lines 25–39):** Added explicit `PREREGISTRATION_V26_DRAFT.md` (`13c0710c…`) and full 64-char manifest/`code_commit_sha` hashes, shortened two parenthetical details in the 60-seed gate cell (`Fresh30 min/med` and the two `< 2%` seed IDs `35023`/`27018`, all preserved in `9e8caa5c…`), and removed the trailing superseded `Exp 5C` historical note to focus the locked doc on the frozen candidate.
5. **Section 2.2 already-scored `RESERVE_25` result table added (lines 41–49):** Added `reserve_25_prescoring_qc_decision.md` (`7500ba3e…`), `reserve_25_eval_of_record.json` (`f73ce675…`), and the `clean_24` / `all_25` / `clean_23` headline summary as required by Step 1 of Kyle's 09:33 brief.
6. **Section 3 extra technical QC check (`AVG_SEEDS_PER_READ:`) & wider cohort reporting (lines 53–59):** Added explicit clean `bwa-mem2` log completion check (matching the audit already enforced on `RESERVE_25`), dropped historical `DEV_V26`/`v2.5` flag-rate examples, and expanded the heading/rule from `Dual Reporting (clean + all)` to `Dual Reporting (all + clean + sensitivity)` requiring all three side-by-side (`|Z_rob| >= 4.0` and `>= 3.5` cutoffs unchanged).
7. **Section 4 real-vs-real prose condensed (lines 67–85):** Added the `m5_real_vs_real_baseline.json` SHA-256 (`75f21916…`) and trimmed two descriptive sub-bullets (per-block `CAL_30 vs DEV` AUCs and raw `45v45/30v60/25v65` split means) while keeping every anchor table number (`SE_HM`, `SE_cv`, `null_p95`, `MDE_80`, `κ_LR`, `κ_RF`, `CG SE`) unchanged.
8. **Section 5 `EVAL_V26` synthetic seed ranges pinned (lines 89–98):** Filled the draft's explicit placeholder (`"EVAL_V26 seeds to be locked at final sign-off"`) with disjoint `latON` draws `310000..310199` through `314000..314199` and `latOFF` `319000..319199`.
9. **Section 5 CV/bootstrap/permutation/diagnostic seeds & real-vs-real check pinned (lines 99–101):** Pinned exact RNG seeds (`CV 26800`, `RF 26800 + draw*100 + fold`, `bootstrap 26850`, `permutation 26860`, `30v100 diagnostic 26870`) for full reproducibility and added the empirical `EVAL_V26 vs CAL_90` real-vs-real cohort check alongside `30v100`.
10. **Section 6.2 status column updated with pre-eval `RESERVE_25` figures (lines 122–136):** Renamed column `Pre-Reserve CAL_90 Status` to `Pre-Eval Status` and appended `RESERVE_25` values (`clean_24`/`all_25` LR, RF, CG, `SD_ratio`, `+2.4B` reserve reads) with **zero changes to any bar or threshold in Section 6.1 or 6.2**.
11. **Section 7 condensed into Lock Sign-Off Record (lines 140–145):** Replaced the 5-item pending decision checklist and `DRAFT` footer with Kyle's lock sign-off record (`2026-12-09 09:33 GMT`), summary of Decisions 1–5, and the immutability rule.
