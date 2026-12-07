# v2.5 Status Log

## 2026-12-07 — Promotion Attempt Closed (`EVAL_97` / `EVAL_100` Spent)

- **Attempt**: `PREREGISTERED_PROMOTION_ATTEMPT_1` (`attempt_number = 1`)
- **Result**: Failed all 8 pre-registered bars (`0/8` unified; `0/6` `PRJNA400134` NextSeq promotion bars, `0/1` `V25-REG`, `0/1` `V25-DEV-FP`).
- **Source**: `docs/v25/v25_promotion_results.json` (completed `2026-12-06T22:56Z`; commit `5b470fe`).
- **Pre-registration**: `docs/v25/preregistration_v25.json` (`prereg_sha = 01ba8433e4843ea6d63deb9a6f20975db087ba81`) — unchanged; no thresholds altered.
- **Holdout status**: **`EVAL_97` / `EVAL_100` is now spent for official claims.** Any future run evaluated on `EVAL_97` or `EVAL_100` **must** be labelled `POST_HOC` and used strictly as a dev reference.
