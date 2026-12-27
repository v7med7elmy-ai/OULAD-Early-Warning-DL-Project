# OULAD Early Warning System — Deep Learning Student Risk Prediction

An end-to-end, leakage-free **PyTorch Deep Learning** pipeline for early prediction of at-risk students (`Fail` / `Withdrawn` vs. `Pass` / `Distinction`) on 100% of the **Open University Learning Analytics Dataset (OULAD)**, paired with an interactive **Streamlit** student portal (*My Study Space*) for live multi-seed ensemble inference.

---

## Kaggle Notebooks & Artifacts

Large raw CSV files (`10.65M` VLE rows), preprocessed PyTorch tensors (`.pt`), and trained model checkpoints (`120` multi-seed `.pt` files) are hosted on Kaggle:

| Component | Description | Kaggle Link |
| :--- | :--- | :--- |
| **Raw Dataset** | Open University Learning Analytics Dataset (OULAD) | [vjcalling/ouladdata](https://www.kaggle.com/datasets/vjcalling/ouladdata) |
| **Team 1 — Data Engineering** | EDA, weekly VLE & assessment aggregation, leak-free splits & scaling | [Team 1 Notebook](https://www.kaggle.com/code/abdosbky/notebook531ca66678) |
| **Team 2 — Training Engine & Baselines** | Unified PyTorch trainer + 5-seed runs for MLP, GRU, LSTM, Bi-GRU | [Team 2 Vol. 2 Notebook](https://www.kaggle.com/code/vmmaryasser/team-2-r-l-vol2) |
| **Team 3 — Hybrid Models** | Masked `CNNHybrid` (1D-CNN + MLP) & `HybridMLPLSTM` (5-seed runs) | [Team 3 Combined Notebook](https://www.kaggle.com/code/vmmaryasser/team-3-dl) |
| **Interactive GUI** | Streamlit app (*My Study Space*) with live 5-seed ensemble inference | [GUI Notebook](https://www.kaggle.com/code/rokayaalaaa78/guinotebook) |

---

## Leakage-Free Early Warning Design

To ensure clinically honest evaluation at Early Warning horizons (**Weeks 5, 10, 15, and 20**):

1. **Zero Student Overlap:** `70% Train / 15% Val / 15% Test` split strictly grouped by `id_student` and stratified on target (`SEED = 42`).
2. **Pre-Course & Mid-Course Withdrawal Filtering:**
   - Removed `3,097` students who withdrew on or before Day `0`, leaving **29,496** active student-course enrollments (`26,358` unique students; `47.8%` At-Risk).
   - At each Early Warning cutoff `max_week = k`, `OULADDataset` masks all weeks `> k` and excludes students who had already officially withdrawn before day `7 * k` (`unreg_day >= 7 * k`).
3. **Train-Only Scaling & Causal Features:** `log1p` + `StandardScaler` fit exclusively on valid (`mask == True`) training timesteps. Cumulative features use causal `cumsum`; `Exam` rows and `date_unregistration` are excluded from model inputs.
4. **Validation-Only Threshold Selection:** Decision thresholds are tuned for best F1 on `val.pt` only and evaluated once on `test.pt` across **5 random seeds** (`[42, 100, 2024, 7, 99]`).

---

## Final Test Results (Mean ± Std over 5 Seeds)

All models share the exact same data tensors (`X_seq: [N, 40, 18]`, `X_static: [N, 49]`, `mask: [N, 40]`), training engine (`AdamW`, dynamic `pos_weight`, early stopping), and 5 seeds:

| Week | Model | F1 | Recall | Precision | PR-AUC | ROC-AUC |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **5** | Team 2 LSTM (best baseline) | `0.6866 ± 0.0046` | `0.7473 ± 0.0298` | `0.6360 ± 0.0143` | `0.7723 ± 0.0022` | `0.7925 ± 0.0023` |
| **5** | Team 3 CNNHybrid | `0.6855 ± 0.0048` | `0.7425 ± 0.0408` | `0.6386 ± 0.0244` | `0.7694 ± 0.0017` | `0.7898 ± 0.0013` |
| **5** | Team 3 MLPLSTM | **`0.6887 ± 0.0026`** | `0.7555 ± 0.0190` | `0.6332 ± 0.0096` | `0.7722 ± 0.0015` | `0.7923 ± 0.0014` |
| **10** | Team 2 GRU (best baseline) | **`0.7162 ± 0.0031`** | `0.7360 ± 0.0078` | `0.6975 ± 0.0069` | **`0.8168 ± 0.0007`** | **`0.8408 ± 0.0010`** |
| **10** | Team 3 CNNHybrid | `0.7125 ± 0.0055` | `0.7276 ± 0.0304` | `0.6994 ± 0.0194` | `0.8152 ± 0.0013` | `0.8399 ± 0.0015` |
| **10** | Team 3 MLPLSTM | `0.7089 ± 0.0041` | `0.7182 ± 0.0194` | `0.7004 ± 0.0173` | `0.8152 ± 0.0016` | `0.8381 ± 0.0012` |
| **15** | Team 2 LSTM (best baseline) | `0.7372 ± 0.0078` | `0.6976 ± 0.0263` | `0.7826 ± 0.0159` | **`0.8507 ± 0.0015`** | **`0.8750 ± 0.0011`** |
| **15** | Team 3 CNNHybrid | `0.7327 ± 0.0034` | `0.7148 ± 0.0092` | `0.7516 ± 0.0113` | `0.8458 ± 0.0012` | `0.8702 ± 0.0005` |
| **15** | Team 3 MLPLSTM | **`0.7376 ± 0.0055`** | `0.7266 ± 0.0181` | `0.7493 ± 0.0089` | `0.8496 ± 0.0011` | `0.8745 ± 0.0011` |
| **20** | Team 2 LSTM (best baseline) | `0.7759 ± 0.0044` | `0.7513 ± 0.0235` | `0.8033 ± 0.0221` | `0.8824 ± 0.0016` | `0.9026 ± 0.0007` |
| **20** | Team 3 CNNHybrid | **`0.7761 ± 0.0030`** | `0.7543 ± 0.0166` | `0.7998 ± 0.0164` | `0.8788 ± 0.0018` | `0.9012 ± 0.0012` |
| **20** | Team 3 MLPLSTM | `0.7720 ± 0.0074` | `0.7360 ± 0.0239` | `0.8125 ± 0.0168` | **`0.8827 ± 0.0020`** | **`0.9036 ± 0.0017`** |

### Validation Performance Across Early Warning Horizons

![Validation F1, PR-AUC, and ROC-AUC by Week](results/team3_vs_team2_validation.png)

---

## Repository Structure

```text
oulad-early-warning/
├── README.md
├── requirements.txt
├── .gitignore
├── docs/
│   ├── DATA_CONTRACT.md                  # Tensor shapes, dtypes, and split guarantees
│   └── EDA_NOTES.md                      # Dataset audit & exploratory findings
├── shared/
│   ├── config.py                         # Unified seeds, feature dimensions, and paths
│   └── dataset.py                        # PyTorch OULADDataset & Early Warning masking
├── notebooks/
│   ├── 01_data_pipeline.ipynb            # Team 1: Preprocessing & tensor export
│   ├── 02_baselines_engine.ipynb         # Team 2: Training engine & MLP/GRU/LSTM/Bi-GRU
│   └── 03_hybrid_models.ipynb            # Team 3: CNNHybrid & HybridMLPLSTM
├── app/
│   ├── .streamlit/config.toml            # Custom light indigo UI theme
│   ├── roadmap_app.py                    # Main Streamlit app (progress, risk, explorer)
│   ├── risk_page.py                      # PyTorch models & 5-seed ensemble inference
│   └── guinotebook.ipynb                 # Kaggle launcher with Cloudflare Tunnel
└── results/
    ├── eda_plots/                        # 9 EDA charts from Team 1
    ├── team2_all_weeks_individual.csv    # 80 validation runs (Team 2)
    ├── team2_all_weeks_summary.csv       # Mean ± std summary (Team 2)
    ├── team2_baselines_validation.png    # Team 2 baseline curves
    ├── team3_vs_team2_test.csv           # Final test comparison table
    └── team3_vs_team2_validation.png     # All 6 models validation curves
```

---

## Quick Start

### Option A: Run on Kaggle (Recommended)
1. Open the [GUI Notebook](https://www.kaggle.com/code/rokayaalaaa78/guinotebook) and click **Copy & Edit** (requires Kaggle phone verification to enable **Internet On**).
2. Ensure all 4 Kaggle inputs are attached: raw OULAD data + outputs of Team 1, Team 2, and Team 3 notebooks.
3. Run cells in order (`1 -> 2 -> 3 -> 6 -> 4`) and open the printed `trycloudflare.com` URL.

### Option B: Run the Streamlit GUI Locally (No Kaggle Phone Verification Needed)
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Download the raw OULAD CSVs plus the Team 1 (`.pt`), Team 2 (`*_best.pt`, CSVs), and Team 3 (`*_best.pt`, CSVs) outputs from the Kaggle links above into a local `./data/` directory.
3. Launch the app:
   ```bash
   cd app
   streamlit run roadmap_app.py
   ```
   *(Optionally set `OULAD_DATA_DIR=/path/to/your/data` if storing files outside `./data/`.)*
