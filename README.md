<div align="center">

<!-- Custom Animated Hero Banner -->
<img src="assets/animated_hero_banner.svg" alt="OULAD Early Warning System Banner" width="100%"/>

<br/><br/>

<!-- Animated Typing Tagline -->
<a href="#quick-start">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=18&duration=2800&pause=900&color=6366F1&center=true&vCenter=true&width=840&lines=Leakage-Free+Early+Warning+on+10.65M+OULAD+VLE+Interactions;6+Deep+Learning+Architectures+%E2%80%A2+120+Runs+%E2%80%A2+5-Seed+Reproducibility;Test+ROC-AUC+0.7925+(Week+5)+%E2%86%92+0.9036+(Week+20);My+Study+Space%3A+Live+5-Seed+Ensemble+Streamlit+Portal" alt="Typing SVG"/>
</a>

<br/>

<!-- Tech Stack Badges -->
<p>
  <img src="https://img.shields.io/badge/PyTorch-2.1+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/Streamlit-1.38+-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white" alt="Streamlit"/>
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/scikit--learn-1.3+-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn"/>
  <img src="https://img.shields.io/badge/Pandas-2.0+-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="Pandas"/>
  <img src="https://img.shields.io/badge/Kaggle-Notebooks-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white" alt="Kaggle"/>
</p>

<!-- Quick Navigation Bar -->
<p>
  <a href="#overview"><strong>Overview</strong></a> &nbsp;|&nbsp;
  <a href="#system-architecture"><strong>Architecture</strong></a> &nbsp;|&nbsp;
  <a href="#zero-leakage-protocol"><strong>Zero-Leakage</strong></a> &nbsp;|&nbsp;
  <a href="#benchmarks--results"><strong>Benchmarks</strong></a> &nbsp;|&nbsp;
  <a href="#my-study-space-gui"><strong>Streamlit GUI</strong></a> &nbsp;|&nbsp;
  <a href="#kaggle-artifacts"><strong>Kaggle Links</strong></a> &nbsp;|&nbsp;
  <a href="#quick-start"><strong>Quick Start</strong></a>
</p>

<br/>

<!-- Custom Animated KPI Dashboard -->
<img src="assets/animated_kpi_metrics_dashboard.svg" alt="Project KPI Dashboard" width="100%"/>

</div>

<br/>
<img src="assets/divider.svg" alt="divider" width="100%"/>
<br/>

## Overview

Predicting student failure or dropout (`Fail` / `Withdrawn` vs. `Pass` / `Distinction`) in online courses is deceptively easy to get wrong. Many academic pipelines inadvertently leak future information by retaining students who withdrew weeks earlier (whose clickstreams drop to zero) or by fitting scalers across train and test splits.

**OULAD Early Warning System** addresses this with a **strictly leakage-free, multimodal PyTorch pipeline** trained on 100% of the **Open University Learning Analytics Dataset (OULAD)**. The trained checkpoints power ***My Study Space***, an interactive Streamlit portal that runs live **5-Seed Ensemble** inference and week-by-week explainability.

| Engineering Challenge | Implemented Solution |
| :--- | :--- |
| **Hidden Withdrawal Leakage** | Removed `3,097` pre-course withdrawals (day $\le 0$) and dynamically filter out students who withdrew before day $7 \times k$ at every Early Warning horizon $k$. |
| **Cross-Split Student Overlap** | Strictly grouped `70% / 15% / 15%` split by `id_student` (`26,358` unique students) with zero student overlap across `train`, `val`, and `test`. |
| **Padding vs. Inactivity** | Explicit boolean `mask [N, 40]` separates real zero-click weeks (`mask=True`) from post-course padding (`mask=False`), verified with a `0.0` padding-noise sanity check. |
| **Controlled Benchmarking** | All 6 architectures share identical `.pt` tensors, unified `AdamW` training loop, dynamic `pos_weight`, validation-only thresholding, and 5 fixed random seeds. |

<br/>
<img src="assets/divider.svg" alt="divider" width="100%"/>
<br/>

## System Architecture

```mermaid
flowchart LR
    A[(OULAD Raw Data<br/>10.65M VLE Rows<br/>32,593 Enrollments)] --> B[Team 1: Data Pipeline<br/>Weekly VLE + Assessments<br/>Zero-Leakage Masking]
    B -->|X_seq: 40x18<br/>X_static: 49<br/>mask: 40| C[Team 2: Baselines<br/>MLP • GRU • LSTM • Bi-GRU<br/>80 Runs / 5 Seeds]
    B -->|Same Tensors &<br/>Same 5 Seeds| D[Team 3: Hybrids<br/>CNNHybrid • MLPLSTM<br/>40 Runs / 5 Seeds]
    C --> E[Unified Evaluation<br/>Val-Only Thresholding<br/>Weeks 5 • 10 • 15 • 20]
    D --> E
    E --> F[My Study Space GUI<br/>Streamlit Portal<br/>Live 5-Seed Ensemble + XAI]

    style A fill:#1e293b,stroke:#6366f1,stroke-width:2px,color:#f8fafc
    style B fill:#312e81,stroke:#818cf8,stroke-width:2px,color:#f8fafc
    style C fill:#0f172a,stroke:#06b6d4,stroke-width:2px,color:#f8fafc
    style D fill:#0f172a,stroke:#8b5cf6,stroke-width:2px,color:#f8fafc
    style E fill:#1e1b4b,stroke:#38bdf8,stroke-width:2px,color:#f8fafc
    style F fill:#064e3b,stroke:#10b981,stroke-width:2px,color:#f8fafc
```

<br/>
<img src="assets/divider.svg" alt="divider" width="100%"/>
<br/>

## Zero-Leakage Protocol

Every preprocessing step in [`docs/DATA_CONTRACT.md`](docs/DATA_CONTRACT.md) is engineered for honest Early Warning evaluation:

1. **Active Cohort Only:** Removed `3,097` pre-course withdrawals, leaving **29,496** active student-course records (`20,637` Train / `4,405` Val / `4,454` Test; `47.8%` At-Risk).
2. **Temporal Cutoff & Dynamic Filtering:** Calling `get_dataloaders(..., max_week=k)` (`k in {5, 10, 15, 20}`) zeroes and masks all weeks `> k` and excludes students whose `unreg_day < 7 * k`.
3. **Train-Only Scaling & Causal Features:** `log1p` + `StandardScaler` fit exclusively on valid (`mask == True`) training timesteps. Cumulative clicks and weighted scores use causal `cumsum`; `Exam` rows and `date_unregistration` are excluded from model inputs.
4. **Validation-Only Thresholding:** Optimal F1 decision thresholds are tuned strictly on `val.pt` and evaluated once on `test.pt` across **5 fixed seeds** (`[42, 100, 2024, 7, 99]`).

<br/>
<img src="assets/divider.svg" alt="divider" width="100%"/>
<br/>

## Benchmarks & Results

<div align="center">
  <img src="assets/early_warning_horizon_progression.svg" alt="Early Warning Horizon Progression" width="100%"/>
</div>

<br/>

### Executive Summary — Test F1 (Mean ± Std over 5 Seeds)

| Horizon | Best Baseline (Team 2) | Team 3 `CNNHybrid` | Team 3 `MLPLSTM` | Peak Test ROC-AUC |
| :---: | :---: | :---: | :---: | :---: |
| **Week 5** | `0.6866 ± 0.0046` *(LSTM)* | `0.6855 ± 0.0048` | **`0.6887 ± 0.0026`** | `0.7925` |
| **Week 10** | **`0.7162 ± 0.0031`** *(GRU)* | `0.7125 ± 0.0055` | `0.7089 ± 0.0041` | `0.8408` |
| **Week 15** | `0.7372 ± 0.0078` *(LSTM)* | `0.7327 ± 0.0034` | **`0.7376 ± 0.0055`** | `0.8750` |
| **Week 20** | `0.7759 ± 0.0044` *(LSTM)* | **`0.7761 ± 0.0030`** | `0.7720 ± 0.0074` | **`0.9036`** |

<details>
<summary><strong>View Full 5-Seed Test Metrics Table (F1, Recall, Precision, PR-AUC, ROC-AUC)</strong></summary>

<br/>

| Week | Model | F1 | Recall | Precision | PR-AUC | ROC-AUC |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **5** | Team 2 LSTM *(best baseline)* | `0.6866 ± 0.0046` | `0.7473 ± 0.0298` | `0.6360 ± 0.0143` | `0.7723 ± 0.0022` | `0.7925 ± 0.0023` |
| **5** | Team 3 CNNHybrid | `0.6855 ± 0.0048` | `0.7425 ± 0.0408` | `0.6386 ± 0.0244` | `0.7694 ± 0.0017` | `0.7898 ± 0.0013` |
| **5** | Team 3 MLPLSTM | **`0.6887 ± 0.0026`** | `0.7555 ± 0.0190` | `0.6332 ± 0.0096` | `0.7722 ± 0.0015` | `0.7923 ± 0.0014` |
| **10** | Team 2 GRU *(best baseline)* | **`0.7162 ± 0.0031`** | `0.7360 ± 0.0078` | `0.6975 ± 0.0069` | **`0.8168 ± 0.0007`** | **`0.8408 ± 0.0010`** |
| **10** | Team 3 CNNHybrid | `0.7125 ± 0.0055` | `0.7276 ± 0.0304` | `0.6994 ± 0.0194` | `0.8152 ± 0.0013` | `0.8399 ± 0.0015` |
| **10** | Team 3 MLPLSTM | `0.7089 ± 0.0041` | `0.7182 ± 0.0194` | `0.7004 ± 0.0173` | `0.8152 ± 0.0016` | `0.8381 ± 0.0012` |
| **15** | Team 2 LSTM *(best baseline)* | `0.7372 ± 0.0078` | `0.6976 ± 0.0263` | `0.7826 ± 0.0159` | **`0.8507 ± 0.0015`** | **`0.8750 ± 0.0011`** |
| **15** | Team 3 CNNHybrid | `0.7327 ± 0.0034` | `0.7148 ± 0.0092` | `0.7516 ± 0.0113` | `0.8458 ± 0.0012` | `0.8702 ± 0.0005` |
| **15** | Team 3 MLPLSTM | **`0.7376 ± 0.0055`** | `0.7266 ± 0.0181` | `0.7493 ± 0.0089` | `0.8496 ± 0.0011` | `0.8745 ± 0.0011` |
| **20** | Team 2 LSTM *(best baseline)* | `0.7759 ± 0.0044` | `0.7513 ± 0.0235` | `0.8033 ± 0.0221` | `0.8824 ± 0.0016` | `0.9026 ± 0.0007` |
| **20** | Team 3 CNNHybrid | **`0.7761 ± 0.0030`** | `0.7543 ± 0.0166` | `0.7998 ± 0.0164` | `0.8788 ± 0.0018` | `0.9012 ± 0.0012` |
| **20** | Team 3 MLPLSTM | `0.7720 ± 0.0074` | `0.7360 ± 0.0239` | `0.8125 ± 0.0168` | **`0.8827 ± 0.0020`** | **`0.9036 ± 0.0017`** |

</details>

<br/>

### Validation Curves & Exploratory Insights

<div align="center">
  <img src="results/team3_vs_team2_validation.png" alt="Validation F1, PR-AUC, and ROC-AUC by Week" width="96%"/>
  <br/>
  <sub><em>All 6 models evaluated across Weeks 5, 10, 15, and 20 (Mean ± Std over 5 Seeds).</em></sub>
</div>

<details>
<summary><strong>View Key EDA Charts (Weekly Engagement & Target Distribution)</strong></summary>

<br/>
<div align="center">
  <img src="results/eda_plots/weekly_clicks.png" alt="Average Weekly Clicks Safe vs At-Risk" width="48%"/>
  <img src="results/eda_plots/final_result.png" alt="Final Result Distribution" width="44%"/>
</div>

</details>

<br/>
<img src="assets/divider.svg" alt="divider" width="100%"/>
<br/>

## My Study Space GUI

The interactive **Streamlit** portal (`app/roadmap_app.py` + `app/risk_page.py`) connects the trained PyTorch checkpoints to a live student-facing interface:

| Page | Capabilities |
| :--- | :--- |
| **Sign In** | Authenticates any historical `id_student` against OULAD records and lets multi-course students switch modules from the sidebar. |
| **My Progress** | Displays average score, completed assessments, total VLE clicks, score vs. class average bar charts, top 3 strengths, and weekly click activity. |
| **My Risk** | Automatically selects the highest-F1 model for the student's latest available horizon, loads all **5 seeds** for live ensemble inference, and generates actionable study steps. |
| **Early Warning Explorer** | Interactive week slider (`5 / 10 / 15 / 20`), live model selector across all 6 architectures, and **Leave-One-Week-Out Explainability** showing which weeks raised the risk score. |

<br/>
<img src="assets/divider.svg" alt="divider" width="100%"/>
<br/>

## Kaggle Artifacts

Heavy raw CSVs (`10.65M` rows), preprocessed PyTorch tensors (`.pt`), and `120` trained model checkpoints (`*_best.pt`) are hosted on Kaggle:

| Component | Description | Kaggle Link |
| :--- | :--- | :---: |
| **Raw Dataset** | Open University Learning Analytics Dataset (OULAD) | [![Kaggle](https://img.shields.io/badge/Dataset-OULAD-20BEFF?style=flat-square&logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/vjcalling/ouladdata) |
| **Team 1 — Data Engineering** | EDA, weekly VLE & assessment tensors, leak-free splits & scaling | [![Kaggle](https://img.shields.io/badge/Notebook-Team%201-20BEFF?style=flat-square&logo=kaggle&logoColor=white)](https://www.kaggle.com/code/abdosbky/notebook531ca66678) |
| **Team 2 — Baselines Engine** | Unified PyTorch trainer + 5-seed runs (`MLP`, `GRU`, `LSTM`, `Bi-GRU`) | [![Kaggle](https://img.shields.io/badge/Notebook-Team%202-20BEFF?style=flat-square&logo=kaggle&logoColor=white)](https://www.kaggle.com/code/vmmaryasser/team-2-r-l-vol2) |
| **Team 3 — Hybrid Models** | Masked `CNNHybrid` (1D-CNN + MLP) & `HybridMLPLSTM` (5-seed runs) | [![Kaggle](https://img.shields.io/badge/Notebook-Team%203-20BEFF?style=flat-square&logo=kaggle&logoColor=white)](https://www.kaggle.com/code/vmmaryasser/team-3-dl) |
| **Interactive GUI** | Streamlit portal (*My Study Space*) with Cloudflare Tunnel launcher | [![Kaggle](https://img.shields.io/badge/Notebook-GUI-20BEFF?style=flat-square&logo=kaggle&logoColor=white)](https://www.kaggle.com/code/rokayaalaaa78/guinotebook) |

<br/>
<img src="assets/divider.svg" alt="divider" width="100%"/>
<br/>

## Repository Structure

```text
OULAD-Early-Warning-DL-Project/
├── README.md                                  # Project showcase, benchmarks & setup
├── requirements.txt                           # Python dependencies
├── .gitignore                                 # Excludes heavy .pt, .npz, .pkl & raw CSVs
├── assets/
│   ├── animated_hero_banner.svg               # Custom animated SVG hero header
│   ├── animated_kpi_metrics_dashboard.svg     # Custom animated KPI cards
│   ├── early_warning_horizon_progression.svg  # Early Warning ROC-AUC progression chart
│   └── divider.svg                            # Animated geometric section divider
├── docs/
│   ├── DATA_CONTRACT.md                       # Tensor shapes, dtypes & split guarantees
│   └── EDA_NOTES.md                           # Dataset audit & exploratory findings
├── shared/
│   ├── config.py                              # Unified seeds, feature dimensions & paths
│   └── dataset.py                             # PyTorch OULADDataset & Early Warning masking
├── notebooks/
│   ├── 01_data_pipeline.ipynb                 # Team 1: Preprocessing & tensor export
│   ├── 02_baselines_engine.ipynb              # Team 2: Training engine & MLP/GRU/LSTM/Bi-GRU
│   └── 03_hybrid_models.ipynb                 # Team 3: CNNHybrid & HybridMLPLSTM
├── app/
│   ├── .streamlit/config.toml                 # Custom light indigo UI theme
│   ├── roadmap_app.py                         # Main Streamlit portal (progress, risk, explorer)
│   ├── risk_page.py                           # PyTorch models & 5-seed ensemble inference
│   └── guinotebook.ipynb                      # Kaggle launcher with Cloudflare Tunnel
└── results/
    ├── eda_plots/                             # 9 EDA charts from Team 1
    ├── team2_all_weeks_individual.csv         # 80 validation runs (Team 2)
    ├── team2_all_weeks_summary.csv            # Mean ± std summary (Team 2)
    ├── team2_baselines_validation.png         # Team 2 baseline curves
    ├── team3_vs_team2_test.csv                # Final test comparison table
    └── team3_vs_team2_validation.png          # All 6 models validation curves
```

<br/>
<img src="assets/divider.svg" alt="divider" width="100%"/>
<br/>

## Quick Start

### Option A — Run the Streamlit GUI Locally *(Recommended)*

```bash
# 1. Clone the repository
git clone https://github.com/v7med7elmy-ai/OULAD-Early-Warning-DL-Project.git
cd OULAD-Early-Warning-DL-Project

# 2. Install dependencies
pip install -r requirements.txt

# 3. Place OULAD raw CSVs + Team 1/2/3 Kaggle outputs inside ./data/
# 4. Launch My Study Space
cd app
streamlit run roadmap_app.py
```

> **Note:** Set `OULAD_DATA_DIR=/path/to/your/data` if you store the Kaggle artifacts outside `./data/`.

<details>
<summary><strong>Option B — Run Directly on Kaggle (Cloudflare Tunnel)</strong></summary>

1. Open the [GUI Notebook](https://www.kaggle.com/code/rokayaalaaa78/guinotebook) and click **Copy & Edit** (requires Kaggle **Internet On**).
2. Attach all 4 Kaggle inputs: `vjcalling/ouladdata` + outputs of Team 1, Team 2, and Team 3 notebooks.
3. Run cells in order (`1 -> 2 -> 3 -> 6 -> 4`) and open the printed `trycloudflare.com` URL.

</details>

<br/>
<img src="assets/divider.svg" alt="divider" width="100%"/>
<br/>

## Future Improvements

* **Attention-Based Sequence Modeling:** Add a `Bi-GRU + Temporal Attention + MLP` architecture to expose native week-level attention weights alongside perturbation-based explainability.
* **Modality Ablation & Calibration:** Quantify `X_seq`-only vs. `X_static`-only vs. Multimodal fusion gains, paired with MC-Dropout uncertainty estimation and bootstrap confidence intervals.
* **Personalized Study Roadmap:** Populate the `Study roadmap` tab in *My Study Space* with automated weekly recovery plans tailored to missed assessments and inactive weeks.

<br/>

<div align="center">
  <sub>Built with PyTorch &amp; Streamlit on 100% of the Open University Learning Analytics Dataset (OULAD).</sub>
</div>
