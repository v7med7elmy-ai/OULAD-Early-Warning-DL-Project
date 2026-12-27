# OULAD Data Contract (Team 1)

Data used: 100% of active students (`SAMPLE_FRAC = 1.0`), `SEED = 42`.

## 1. Label Definition (Binary Classification)
- `y = 0` (**Safe**): `Pass` or `Distinction`
- `y = 1` (**At-Risk**): `Fail` or `Withdrawn`
- Full-train `pos_weight` (`neg / pos`): `1.0875` (recomputed dynamically per `max_week` during Early Warning training)

| Split | Rows (student-course) | Unique Students | At-Risk Ratio |
| :--- | ---: | ---: | ---: |
| `train` | 20,637 | 18,450 | 47.9% |
| `val` | 4,405 | 3,954 | 47.6% |
| `test` | 4,454 | 3,954 | 47.8% |
| **Total** | **29,496** | **26,358** | **47.8%** |

> **Pre-course Withdrawal Removal:** 3,097 registrations where students withdrew on or before day 0 (`date_unregistration <= 0`) were removed from the raw 32,593 rows before splitting.

## 2. Tensors Inside Every `.pt` File
| Key | Shape | Dtype | Description |
| :--- | :--- | :--- | :--- |
| `X_seq` | `[N, 40, 18]` | `float32` | Weekly VLE clicks + weekly assessments + causal cumulative features. |
| `mask` | `[N, 40]` | `bool` | `True` for weeks inside course length; `False` for padded weeks. |
| `X_static` | `[N, 49]` | `float32` | Pre-course demographics & registration features (one-hot + scaled numeric). |
| `y` | `[N]` | `float32` | Binary target (`0.0` or `1.0`), ready for `BCEWithLogitsLoss`. |
| `id_student` | `[N]` | `int64` | Student ID (zero student overlap across splits). |
| `unreg_day` | `[N]` | `float32` | Withdrawal day (`NaN` if never withdrew). **NOT a model input** — used only for Early Warning filtering. |

Row `i` corresponds to the exact same `(code_module, code_presentation, id_student)` record across all six tensors.

## 3. Time Axis & Early Warning Protocol
- **Week 0:** Pre-course activity (`date < 0`).
- **Week `k` (`1..39`):** Course days `7*(k-1)` to `7*k - 1`.
- **Padding vs. Inactivity:** A valid course week with zero clicks has `mask = True`, whereas weeks beyond the course length are zeroed with `mask = False`.
- **Causal Features:** Cumulative clicks and cumulative weighted scores use `np.cumsum`, so week `k` never sees future weeks.
- **Early Warning Filtering:** Calling `get_dataloaders(data_dir, max_week=k)` (`k in {5, 10, 15, 20}`) zeroes and masks all weeks `> k` and drops students who had already withdrawn before day `7 * k`.

## 4. Feature Lists
- **`X_seq` (18 features):**
  `total_clicks`, `active_days`, `distinct_sites`, `clicks_oucontent`, `clicks_forumng`, `clicks_quiz`, `clicks_subpage`, `clicks_homepage`, `clicks_resource`, `clicks_url`, `clicks_ouwiki`, `clicks_other`, `asm_count`, `asm_mean_score`, `asm_weighted_score`, `asm_days_late`, `cum_total_clicks`, `cum_weighted_score`
- **`X_static` (49 features):**
  Numeric (scaled on train only): `num_of_prev_attempts`, `studied_credits`, `date_registration`, `module_presentation_length`
  Binary flags: `reg_date_missing`, `is_october_term`
  One-hot encoded categoricals: `code_module`, `gender`, `region`, `highest_education`, `imd_band`, `age_band`, `disability`

## 5. Excluded Columns (Leakage Prevention)
- `final_result`: Target variable.
- `date_unregistration`: Direct leakage as a feature; stored only as `unreg_day` for Early Warning cohort filtering.
- `Exam` rows in `assessments.csv`: Final exams occur at course end (future information). Only `TMA` and `CMA` are aggregated weekly.

## 6. Preprocessing & Split Rules
- **Split:** `70% / 15% / 15%` grouped by `id_student` and stratified on student-level label (`SEED = 42`). Zero student overlap across `train`, `val`, and `test`.
- **Scaling:** `log1p` applied to skewed click/count sequence columns, followed by `StandardScaler` fit on **train only** (and valid `mask == True` weeks only for `X_seq`). Padded weeks are reset to `0.0` after scaling.
- **Missing Values:** `imd_band -> "Unknown"`, `date_registration -> 0.0` + `reg_date_missing` flag, missing assessment `score -> 0.0`.
