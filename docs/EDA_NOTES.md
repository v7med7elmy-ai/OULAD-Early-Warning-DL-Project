# OULAD Exploratory Data Analysis (Team 1)

## 1. Raw Dataset Overview
| Table | Rows | Columns | Notable Missing Values |
| :--- | ---: | ---: | :--- |
| `courses.csv` | 22 | 3 | None |
| `assessments.csv` | 206 | 6 | `date`: 11 (Final exams) |
| `vle.csv` | 6,364 | 6 | `week_from` / `week_to`: 5,243 |
| `studentInfo.csv` | 32,593 | 12 | `imd_band`: 1,111 |
| `studentRegistration.csv` | 32,593 | 5 | `date_registration`: 45, `date_unregistration`: 22,521 |
| `studentAssessment.csv` | 173,912 | 5 | `score`: 173 |
| `studentVle.csv` (8 shards) | 10,655,280 | 6 | None |

## 2. Key Preprocessing Findings
- **Active Cohort:** After removing `3,097` students who withdrew on or before day `0`, **29,496** student-course registrations remain across **26,358** unique students.
- **Multi-Course Enrollment:** Because students can enroll in multiple modules/presentations, splitting strictly by `id_student` is required to prevent cross-split leakage.
- **Course Horizon:** Longest course presentation is `269` days (~38.4 weeks), motivating a fixed sequence length `MAX_WEEKS = 40` (Week 0 = pre-course activity, Weeks 1–39 = course duration; `95.5%` of timesteps are valid non-padding weeks).
- **Target Balance:** `14,111` At-Risk (`47.8%`) vs. `15,385` Safe (`52.2%`), yielding a well-balanced binary classification task (`pos_weight = 1.0875`).
- **Zero-Click Students:** `975` active student-course records have zero VLE clicks; they are retained with zeroed `X_seq` and valid `mask`.
- **Engagement Separation:** Safe students maintain substantially higher weekly click volumes than At-Risk students from Week 1 onward.

## 3. Generated EDA Figures
All plots are stored in [`../results/eda_plots/`](../results/eda_plots/):
- `final_result.png` — Overall outcome distribution (`Pass`, `Withdrawn`, `Fail`, `Distinction`)
- `weekly_clicks.png` — Mean weekly VLE clicks trajectory (Safe vs. At-Risk)
- `risk_by_code_module.png`, `risk_by_highest_education.png`, `risk_by_imd_band.png`, `risk_by_age_band.png`, `risk_by_gender.png`, `risk_by_disability.png`, `risk_by_region.png`
