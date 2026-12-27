<div align="center">

<img src="assets/oulad-banner.svg" alt="OULAD Early Warning System — Multimodal Student Risk Telemetry" width="100%"/>

<br/>

<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=20&pause=1200&color=14B8A6&center=true&vCenter=true&width=820&lines=Early+at-risk+detection+across+Weeks+5%2C+10%2C+15%2C+and+20;100%25+leakage-free+filtering+on+10.65M+OULAD+click+events;6+PyTorch+architectures+%C2%B7+120+multi-seed+runs+%C2%B7+0.9036+Test+ROC-AUC;Live+5-seed+ensemble+inference+and+weekly+XAI+in+Streamlit" alt="Project highlights"/>

<br/>

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Kaggle](https://img.shields.io/badge/Kaggle-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)

**[Overview](#overview) · [Dataset](#dataset) · [Results](#results) · [The Core Idea](#the-core-idea) · [Ensemble & XAI](#ensemble-and-explainability) · [Run It](#run-it) · [Structure](#project-structure) · [Limitations](#limitations)**

</div>

<img src="assets/oulad-divider.svg" alt="" width="100%"/>

## Overview

Enter a student ID and get back an early academic risk prediction, course engagement analytics, failed or missing assessments, and a week-by-week explanation of what drove the risk score. Every model was built and trained from scratch in **PyTorch** on 100% of the [Open University Learning Analytics Dataset (OULAD)](https://www.kaggle.com/datasets/vjcalling/ouladdata) and deployed inside an interactive **Streamlit** portal (*My Study Space*).

<img src="assets/oulad-pipeline.svg" alt="End-to-end OULAD Deep Learning Pipeline" width="100%"/>

<!-- Save a screenshot of My Study Space as assets/app-preview.png, then remove these comment tags
<img src="assets/app-preview.png" alt="My Study Space Streamlit Dashboard" width="100%"/>
-->

<img src="assets/oulad-divider.svg" alt="" width="100%"/>

## Dataset

All `7` relational OULAD tables (`10,655,280` VLE click logs and `173,912` assessment records) are aggregated into weekly sequential tensors and static pre-course vectors. Before splitting, **`3,097` pre-course withdrawals** (`date_unregistration <= 0`) are removed from the raw `32,593` registrations so the model only learns from active enrollees.

| Split | Student-Course Rows | Unique Students | At-Risk Ratio | Role |
| :--- | ---: | ---: | ---: | :--- |
| **Train** | 20,637 | 18,450 | 47.9% | Weight learning, `StandardScaler` fit, dynamic `pos_weight` |
| **Validation** | 4,405 | 3,954 | 47.6% | Early stopping, checkpoint selection, F1 threshold tuning |
| **Test** | 4,454 | 3,954 | 47.8% | Locked final evaluation (mean +/- std across 5 seeds) |
| **Total** | **29,496** | **26,358** | **47.8%** | **Zero student overlap across splits** |

| Tensor Key | Shape | Dtype | Contents |
| :--- | :--- | :--- | :--- |
| `X_seq` | `[N, 40, 18]` | `float32` | Weekly VLE clicks (9 activity groups), active days, distinct sites, TMA/CMA scores, days late, causal `cumsum` clicks &amp; weighted scores |
| `mask` | `[N, 40]` | `bool` | `True` for valid course weeks (`95.5%`), `False` for padded timesteps |
| `X_static` | `[N, 49]` | `float32` | Demographics, education, IMD band, credits, previous attempts, registration flags, module/term indicators |
| `unreg_day` | `[N]` | `float32` | Official withdrawal day (`NaN` if never withdrew) — **strictly excluded from model inputs**, used only for cohort filtering |

- **Binary Target:** `y = 1` (**At-Risk**: `Fail` or `Withdrawn`, `14,111` rows) vs. `y = 0` (**Safe**: `Pass` or `Distinction`, `15,385` rows).
- **Leakage Exclusion:** `Exam` rows (end-of-course future signal) and `date_unregistration` are removed from all model features.
- **Imbalance Handling:** `BCEWithLogitsLoss` recomputes `pos_weight = neg / pos` dynamically on the active training cohort at each cutoff week (`1.0875` on full train).

<img src="assets/oulad-divider.svg" alt="" width="100%"/>

## Results

Every architecture is evaluated across **4 Early Warning cutoffs** (`Week 5, 10, 15, 20`) and **5 random seeds** (`[42, 100, 2024, 7, 99]`), totaling **120 full training runs**.

<div align="center"><img src="assets/oulad-horizons-chart.svg" alt="Early Warning Test ROC-AUC and F1 Progression from Week 5 to Week 20" width="96%"/></div>

### Final Test Set Comparison (Mean +/- Std over 5 Seeds)

| Week | Model | Params | Test F1 | Test Recall | Test Precision | Test PR-AUC | Test ROC-AUC |
| :---: | :--- | ---: | :---: | :---: | :---: | :---: | :---: |
| **5** | Team 2 LSTM (best baseline) | 28,865 | `0.6866 +/- 0.0046` | `0.7473 +/- 0.0298` | `0.6360 +/- 0.0143` | **`0.7723 +/- 0.0022`** | **`0.7925 +/- 0.0023`** |
| **5** | Team 3 CNNHybrid | 31,745 | `0.6855 +/- 0.0048` | `0.7425 +/- 0.0408` | `0.6386 +/- 0.0244` | `0.7694 +/- 0.0017` | `0.7898 +/- 0.0013` |
| **5** | **Team 3 MLPLSTM** | 37,185 | **`0.6887 +/- 0.0026`** | `0.7555 +/- 0.0190` | `0.6332 +/- 0.0096` | `0.7722 +/- 0.0015` | `0.7923 +/- 0.0014` |
| **10** | **Team 2 GRU (best baseline)** | 23,489 | **`0.7162 +/- 0.0031`** | `0.7360 +/- 0.0078` | `0.6975 +/- 0.0069` | **`0.8168 +/- 0.0007`** | **`0.8408 +/- 0.0010`** |
| **10** | Team 3 CNNHybrid | 31,745 | `0.7125 +/- 0.0055` | `0.7276 +/- 0.0304` | `0.6994 +/- 0.0194` | `0.8152 +/- 0.0013` | `0.8399 +/- 0.0015` |
| **10** | Team 3 MLPLSTM | 37,185 | `0.7089 +/- 0.0041` | `0.7182 +/- 0.0194` | `0.7004 +/- 0.0173` | `0.8152 +/- 0.0016` | `0.8381 +/- 0.0012` |
| **15** | Team 2 LSTM (best baseline) | 28,865 | `0.7372 +/- 0.0078` | `0.6976 +/- 0.0263` | `0.7826 +/- 0.0159` | **`0.8507 +/- 0.0015`** | **`0.8750 +/- 0.0011`** |
| **15** | Team 3 CNNHybrid | 31,745 | `0.7327 +/- 0.0034` | `0.7148 +/- 0.0092` | `0.7516 +/- 0.0113` | `0.8458 +/- 0.0012` | `0.8702 +/- 0.0005` |
| **15** | **Team 3 MLPLSTM** | 37,185 | **`0.7376 +/- 0.0055`** | `0.7266 +/- 0.0181` | `0.7493 +/- 0.0089` | `0.8496 +/- 0.0011` | `0.8745 +/- 0.0011` |
| **20** | Team 2 LSTM (best baseline) | 28,865 | `0.7759 +/- 0.0044` | `0.7513 +/- 0.0235` | `0.8033 +/- 0.0221` | `0.8824 +/- 0.0016` | `0.9026 +/- 0.0007` |
| **20** | **Team 3 CNNHybrid** | 31,745 | **`0.7761 +/- 0.0030`** | `0.7543 +/- 0.0166` | `0.7998 +/- 0.0164` | `0.8788 +/- 0.0018` | `0.9012 +/- 0.0012` |
| **20** | **Team 3 MLPLSTM** | 37,185 | `0.7720 +/- 0.0074` | `0.7360 +/- 0.0239` | `0.8125 +/- 0.0168` | **`0.8827 +/- 0.0020`** | **`0.9036 +/- 0.0017`** |

Models and decision thresholds are selected strictly by **validation** metrics. Notice the tight seed variance (`std <= 0.0023` on Test ROC-AUC) and clean generalization (~`0.012`–`0.018` gap from validation to test).

<div align="center"><img src="assets/oulad-models-chart.svg" alt="All 6 Architectures at Week 20 Validation Comparison" width="96%"/></div>

<details>
<summary><b>Full Validation Benchmark Plot &amp; All 6 Models Breakdown</b></summary>

<br/>

<div align="center">
  <img src="results/team3_vs_team2_validation.png" alt="Validation F1, PR-AUC, and ROC-AUC across all 6 models" width="96%"/>
</div>

| Model | Team | Params | Week 5 Val AUC | Week 10 Val AUC | Week 15 Val AUC | Week 20 Val AUC |
| :--- | :---: | ---: | :---: | :---: | :---: | :---: |
| **MLP** | Team 2 | 98,689 | `0.8012` | `0.8437` | `0.8752` | `0.9087` |
| **GRU** | Team 2 | 23,489 | `0.8071` | `0.8514` | `0.8843` | **`0.9149`** |
| **LSTM** | Team 2 | 28,865 | `0.8065` | **`0.8520`** | `0.8843` | `0.9144` |
| **Bi-GRU** | Team 2 | 43,713 | **`0.8081`** | `0.8504` | **`0.8848`** | `0.9129` |
| **CNNHybrid** | Team 3 | 31,745 | `0.8044` | `0.8489` | `0.8808` | `0.9124` |
| **MLPLSTM** | Team 3 | 37,185 | `0.8064` | `0.8511` | `0.8843` | `0.9134` |

</details>

<img src="assets/oulad-divider.svg" alt="" width="100%"/>

## The Core Idea

Many student-dropout pipelines report inflated ROC-AUC scores because students who withdrew in Week 3 stay in the Week 20 evaluation cohort with zero clicks, turning "early warning" into trivial post-hoc detection.

<img src="assets/oulad-fusion-block.svg" alt="Temporal Cutoff Gate and Dual-Branch Multimodal Fusion" width="100%"/>

Our `OULADDataset(pt_path, max_week=k)` enforces two strict guards at load time:
1. **Temporal Cutoff Masking:** Every timestep `> k` is zeroed in `X_seq` and disabled in `mask`.
2. **Active Cohort Filtering:** Any student with `unreg_day < 7 * k` is dropped from Train, Validation, and Test for horizon `k`.

Both Team 2 recurrent models (`GRU`, `LSTM`, `Bi-GRU`) and Team 3 hybrid models (`CNNHybrid`, `HybridMLPLSTM`) process the variable-length clickstream via `pack_padded_sequence` or masked 1D convolutions + masked max/mean pooling, then fuse the temporal representation with `X_static`. Padding leakage sanity checks inject `10x` Gaussian noise into masked timesteps and verify **`max_abs_diff = 0.0`**.

<details>
<summary><b>Training Recipe &amp; Unified Interface</b></summary>

- **Model Interface:** `forward(x_seq, x_static, mask) -> logits [B]` (raw logits; sigmoid applied only inside loss/inference).
- **Optimizer &amp; Loss:** `AdamW(lr=1e-3, weight_decay=1e-4)` with `BCEWithLogitsLoss(pos_weight=dynamic)`.
- **Schedule &amp; Stopping:** Batch size `128`, up to `15` epochs per run, early stopping patience `5` on `val_loss`, best checkpoint restored automatically.
- **Threshold Tuning:** Grid search over `91` thresholds in `[0.05, 0.95]` maximizing validation F1, then applied unchanged to test predictions.
- **Sanity Verification:** Single-batch overfit check (`dropout=0.0`, 300 iterations) drives loss from `~0.77` down to `0.0001` on both Team 3 hybrids.

</details>

<img src="assets/oulad-divider.svg" alt="" width="100%"/>

## Ensemble and Explainability

Inside **My Study Space** (`app/roadmap_app.py` and `app/risk_page.py`), risk predictions are never made from a single lucky seed. The app loads all `5` best checkpoints for the top-performing validation architecture at the student's active cutoff week and computes the **5-Seed Ensemble Probability**:

```text
p(x) = (1 / 5) * sum_{s in {42, 100, 2024, 7, 99}} sigmoid( model_s(X_seq, X_static, mask) )
```

To explain *why* a student's risk rose or fell, the **Early Warning Explorer** runs **Leave-One-Week-Out Temporal Perturbation** across every valid week `w`:

```text
effect(w) = p(X_seq) - p(X_seq with week w zeroed out)
```

> Positive values (`effect(w) > 0`) indicate weeks whose engagement or assessment activity pushed the risk score higher; negative values indicate protective study weeks. This is a perturbation-based attribution estimate, not a causal claim.

In addition to live model scoring, the portal highlights:
- **My Progress:** Average score, completed assessments, total clicks, score-vs-class-average bar chart, top strengths, and weekly clickstream.
- **My Risk &amp; Next Steps:** Ensemble risk score against the validation threshold, failed assessments (`< 40`), unsubmitted TMAs/CMAs, and inactive study weeks.
- **Early Warning Explorer:** Interactive week slider (`5, 10, 15, 20`), live model selector across all `6` models, weekly attribution chart, and validation quality table.

<img src="assets/oulad-divider.svg" alt="" width="100%"/>

## Run It

```mermaid
sequenceDiagram
    participant S as Student Browser
    participant A as Streamlit (roadmap_app.py)
    participant E as PyTorch Engine (risk_page.py)
    participant D as OULAD Data & Checkpoints
    S->>A: Enter student ID & select course
    A->>D: Read studentInfo, assessments & VLE clicks
    A->>E: Request risk for active cutoff week k
    E->>D: Load 5 best .pt checkpoints + OULADDataset(max_week=k)
    E-->>A: 5-seed ensemble probability + weekly perturbation effects
    A-->>S: Progress charts, risk verdict & actionable study steps
```

### Option 1 — Run Locally (No Kaggle Phone Verification Required)

```bash
git clone https://github.com/v7med7elmy-ai/OULAD-Early-Warning-DL-Project.git
cd OULAD-Early-Warning-DL-Project
pip install -r requirements.txt
```

Download the raw OULAD CSVs and the Kaggle outputs (Team 1 `.pt` tensors, Team 2 &amp; Team 3 `*_best.pt` weights + CSVs) into a local `./data/` directory, then launch:

```bash
cd app
streamlit run roadmap_app.py
```

Open `http://localhost:8501`. *(Optionally set `OULAD_DATA_DIR=/path/to/data` if storing datasets outside `./data/`.)*

### Option 2 — Run Directly on Kaggle (Cloudflare Tunnel)

1. Open the [GUI Notebook](https://www.kaggle.com/code/rokayaalaaa78/guinotebook) and click **Copy &amp; Edit** (enable **Internet On** in Session options).
2. Confirm all 4 inputs are attached: raw OULAD dataset + Team 1, Team 2, and Team 3 notebook outputs.
3. Execute cells `1 -> 2 -> 3 -> 6 -> 4` and open the generated `trycloudflare.com` URL.

<details>
<summary><b>Retrain from Scratch via Kaggle Notebooks</b></summary>

1. Run [Team 1 — Data Pipeline](https://www.kaggle.com/code/abdosbky/notebook531ca66678) with [vjcalling/ouladdata](https://www.kaggle.com/datasets/vjcalling/ouladdata) attached to generate `train.pt`, `val.pt`, `test.pt`, `config.py`, and `dataset.py`.
2. Run [Team 2 — Training Engine &amp; Baselines](https://www.kaggle.com/code/vmmaryasser/team-2-r-l-vol2) with Team 1's output attached to train all `80` baseline runs (`MLP`, `GRU`, `LSTM`, `Bi-GRU`).
3. Run [Team 3 — Hybrid Models](https://www.kaggle.com/code/vmmaryasser/team-3-dl) with Team 1 and Team 2 outputs attached to train all `40` hybrid runs (`CNNHybrid`, `HybridMLPLSTM`) and produce the test comparison tables.

</details>

<img src="assets/oulad-divider.svg" alt="" width="100%"/>

## Project Structure

```text
OULAD-Early-Warning-DL-Project/
├── README.md
├── requirements.txt
├── .gitignore
├── assets/
│   ├── oulad-banner.svg                 # Animated telemetry hero banner
│   ├── oulad-pipeline.svg               # 4-stage system pipeline graphic
│   ├── oulad-horizons-chart.svg         # Week 5-20 test trajectory chart
│   ├── oulad-models-chart.svg           # All 6 architectures benchmark chart
│   ├── oulad-fusion-block.svg           # Leakage gate & multimodal fusion diagram
│   └── oulad-divider.svg                # Animated spinning section divider
├── docs/
│   ├── DATA_CONTRACT.md                 # Tensor schemas, masking & split guarantees
│   └── EDA_NOTES.md                     # Dataset audit & exploratory findings
├── shared/
│   ├── config.py                        # Shared seeds, dims, pos_weight & DATA_ROOT
│   └── dataset.py                       # OULADDataset with temporal cutoff filtering
├── notebooks/
│   ├── 01_data_pipeline.ipynb           # Team 1: Cleaning, EDA & tensor export
│   ├── 02_baselines_engine.ipynb        # Team 2: Training loop & 4 baseline models
│   └── 03_hybrid_models.ipynb           # Team 3: CNNHybrid & HybridMLPLSTM
├── app/
│   ├── .streamlit/config.toml           # Custom light-indigo theme
│   ├── roadmap_app.py                   # 4-page Streamlit portal (My Study Space)
│   ├── risk_page.py                     # PyTorch model builders & 5-seed inference
│   └── guinotebook.ipynb                # Kaggle launcher via Cloudflare Tunnel
└── results/
    ├── eda_plots/                       # 9 EDA figures from Team 1
    ├── team2_all_weeks_individual.csv   # 80 validation runs (Team 2)
    ├── team2_all_weeks_summary.csv      # Mean +/- std summary (Team 2)
    ├── team2_baselines_validation.png   # Team 2 baseline curves
    ├── team3_vs_team2_test.csv          # Locked test comparison table
    └── team3_vs_team2_validation.png    # 6-model validation comparison plot
```

<img src="assets/oulad-divider.svg" alt="" width="100%"/>

## Workstreams and Kaggle Artifacts

| Workstream | Scope &amp; Deliverables | Kaggle Artifact |
| :--- | :--- | :--- |
| **Team 1 — Data Engineering** | 7-table join, pre-course &amp; mid-course withdrawal filtering, student-level split, train-only scaling, `dataset.py`, EDA | [Team 1 Notebook](https://www.kaggle.com/code/abdosbky/notebook531ca66678) |
| **Team 2 — Training Engine &amp; Baselines** | Unified PyTorch trainer, dynamic `pos_weight`, early stopping, 80 runs (`MLP`, `GRU`, `LSTM`, `Bi-GRU`) | [Team 2 Vol. 2 Notebook](https://www.kaggle.com/code/vmmaryasser/team-2-r-l-vol2) |
| **Team 3 — Hybrid Architectures** | Masked `CNNHybrid` &amp; `HybridMLPLSTM`, padding-noise &amp; overfit sanity checks, 40 runs, `.npz` probability exports | [Team 3 Combined Notebook](https://www.kaggle.com/code/vmmaryasser/team-3-dl) |
| **GUI Team — Live Portal** | Interactive *My Study Space* Streamlit portal, 5-seed live ensemble inference, weekly perturbation XAI | [GUI Notebook](https://www.kaggle.com/code/rokayaalaaa78/guinotebook) |

<img src="assets/oulad-divider.svg" alt="" width="100%"/>

## Limitations

- **Multimodal Baselines:** Team 2's `GRU`, `LSTM`, and `Bi-GRU` baselines already concatenate `X_static` with the final hidden state, which is why Team 3's hybrid models land within `-0.0073` to `+0.0021` F1 of Team 2. A dedicated modality ablation (`X_seq`-only vs. `X_static`-only vs. fused) is planned as the next step.
- **BatchNorm on Masked Convolutions:** In `CNNHybrid`, `BatchNorm1d` runs before applying the temporal mask, allowing padded zeros at early horizons (`Week 5`) to affect batch statistics. Switching to `LayerNorm` or masked normalization is a straightforward upgrade.
- **Fixed Hyperparameters &amp; Attention:** Models use fixed defaults (`hidden=64`, `dropout=0.3`, `lr=1e-3`) without automated Optuna search or explicit temporal attention weights.
- **Cold-Start Activity Lookup in GUI:** Querying a new student ID in `roadmap_app.py` scans the raw `10.65M`-row `studentVle*.csv` shards in chunks (~1 minute on first lookup before Streamlit caches the result).

<img src="assets/oulad-divider.svg" alt="" width="100%"/>

## Credits

This project uses the **Open University Learning Analytics Dataset (OULAD)**; raw CSVs and trained `.pt` weights are hosted on Kaggle rather than committed to this repository.

> Kuzilek, J., Hlosta, M., &amp; Zdrahal, Z. *Open University Learning Analytics dataset.* Scientific Data, 4, 170171, 2017. doi:10.1038/sdata.2017.171

<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:312E81,50:4F46E5,100:14B8A6&height=110&section=footer" width="100%" alt=""/>

</div>
