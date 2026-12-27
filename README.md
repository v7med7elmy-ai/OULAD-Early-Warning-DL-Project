<div align="center">

<!-- Animated Wave Header -->
<img src="https://capsule-render.vercel.app/api?type=waving&color=0:4F46E5,50:7C3AED,100:06B6D4&height=230&section=header&text=OULAD%20Early%20Warning&fontSize=54&fontColor=ffffff&animation=fadeIn&fontAlignY=38&desc=Deep%20Learning%20Student%20Risk%20Prediction%20%26%20Live%20Streamlit%20Portal&descAlignY=62&descSize=17" width="100%" />

<!-- Animated Typing Subtitle -->
<a href="https://git.io/typing-svg">
  <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=20&duration=2800&pause=900&color=6366F1&center=true&vCenter=true&width=820&lines=10.65M+VLE+Events+%E2%86%92+Zero-Leakage+PyTorch+Pipeline;6+Deep+Learning+Models+%C3%97+5+Seeds+%3D+120+Checkpoints;Early+Warning+at+Weeks+5+%E2%80%A2+10+%E2%80%A2+15+%E2%80%A2+20+(ROC-AUC+0.9036);Live+5-Seed+Ensemble+Inference+via+Streamlit+Portal" alt="Typing SVG" />
</a>

<br/>

<!-- Tech Stack Badges -->
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)
![Kaggle](https://img.shields.io/badge/Kaggle-20BEFF?style=for-the-badge&logo=kaggle&logoColor=white)

<br/>

<!-- Highlight Metric Badges -->
![Peak ROC-AUC](https://img.shields.io/badge/Peak_Test_ROC--AUC-0.9036-10B981?style=flat-square&logo=chartdotjs&logoColor=white)
![Peak F1](https://img.shields.io/badge/Peak_Test_F1-0.7761-6366F1?style=flat-square&logo=target&logoColor=white)
![Data Scale](https://img.shields.io/badge/Active_Enrollments-29,496-8B5CF6?style=flat-square&logo=databricks&logoColor=white)
![Leakage Free](https://img.shields.io/badge/Data_Leakage-0%25_Guaranteed-06B6D4?style=flat-square&logo=shield&logoColor=white)

</div>

---

## ✨ Overview

An end-to-end, **strictly leakage-free PyTorch Deep Learning** pipeline for **Early Warning prediction of at-risk students** (`Fail` / `Withdrawn` vs. `Pass` / `Distinction`) on 100% of the **Open University Learning Analytics Dataset (OULAD)** — paired with an interactive **Streamlit** portal (*My Study Space*) that runs live **5-Seed Ensemble** inference and weekly explainability.

---

## 🧠 System Architecture

```mermaid
flowchart LR
    A[(OULAD Raw Data<br/>10.65M VLE Rows)] --> B[Team 1: Data Pipeline<br/>Weekly Aggregation &<br/>Leak-Free Masking]
    B --> C[Team 2: Baselines<br/>MLP • GRU • LSTM • Bi-GRU<br/>80 Runs / 5 Seeds]
    B --> D[Team 3: Hybrids<br/>CNNHybrid • MLPLSTM<br/>40 Runs / 5 Seeds]
    C --> E[Unified Evaluation<br/>Val-Only Thresholding<br/>Weeks 5 • 10 • 15 • 20]
    D --> E
    E --> F[🚀 Streamlit GUI<br/>My Study Space<br/>Live 5-Seed Ensemble]
```

---

## 🔗 Kaggle Notebooks & Pretrained Artifacts

> Raw CSVs (`10.65M` rows), preprocessed PyTorch tensors (`.pt`), and `120` trained model checkpoints (`*_best.pt`) are hosted on Kaggle:

| Stage | Component | Description | Link |
| :---: | :--- | :--- | :---: |
| 🗄️ | **Raw Dataset** | Open University Learning Analytics Dataset (OULAD) | [![Kaggle](https://img.shields.io/badge/Dataset-20BEFF?style=flat-square&logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/vjcalling/ouladdata) |
| ⚙️ | **Team 1 — Data Engineering** | EDA, weekly VLE & assessment tensors, leak-free splits & scaling | [![Kaggle](https://img.shields.io/badge/Notebook-20BEFF?style=flat-square&logo=kaggle&logoColor=white)](https://www.kaggle.com/code/abdosbky/notebook531ca66678) |
| 🔥 | **Team 2 — Training Engine** | Unified PyTorch trainer + 5-seed runs (`MLP`, `GRU`, `LSTM`, `Bi-GRU`) | [![Kaggle](https://img.shields.io/badge/Notebook-20BEFF?style=flat-square&logo=kaggle&logoColor=white)](https://www.kaggle.com/code/vmmaryasser/team-2-r-l-vol2) |
| 🧬 | **Team 3 — Hybrid Models** | Masked `CNNHybrid` (1D-CNN + MLP) & `HybridMLPLSTM` (5-seed runs) | [![Kaggle](https://img.shields.io/badge/Notebook-20BEFF?style=flat-square&logo=kaggle&logoColor=white)](https://www.kaggle.com/code/vmmaryasser/team-3-dl) |
| 🖥️ | **Interactive GUI** | Streamlit portal (*My Study Space*) with live 5-seed ensemble inference | [![Kaggle](https://img.shields.io/badge/Notebook-20BEFF?style=flat-square&logo=kaggle&logoColor=white)](https://www.kaggle.com/code/rokayaalaaa78/guinotebook) |

---

## 🛡️ Zero-Leakage Early Warning Protocol

<table>
  <tr>
    <td width="50%">
      <b>🔒 1. Zero Student Overlap</b><br/>
      <code>70% Train / 15% Val / 15% Test</code> split strictly grouped by <code>id_student</code> and stratified on target (<code>SEED = 42</code>).
    </td>
    <td width="50%">
      <b>⏱️ 2. Mid-Course Withdrawal Filtering</b><br/>
      Removed <code>3,097</code> day-0 withdrawals (<code>29,496</code> active rows; <code>47.8%</code> At-Risk). At cutoff <code>max_week = k</code>, weeks <code>&gt; k</code> are masked and students who withdrew before day <code>7*k</code> are dropped.
    </td>
  </tr>
  <tr>
    <td width="50%">
      <b>📐 3. Train-Only Scaling & Causal Features</b><br/>
      <code>log1p</code> + <code>StandardScaler</code> fit exclusively on valid (<code>mask == True</code>) training timesteps. Cumulative features use causal <code>cumsum</code>; <code>Exam</code> rows &amp; <code>date_unregistration</code> are excluded from inputs.
    </td>
    <td width="50%">
      <b>🎯 4. Validation-Only Thresholds</b><br/>
      Decision thresholds are tuned for best F1 on <code>val.pt</code> only and evaluated once on <code>test.pt</code> across <b>5 random seeds</b> (<code>[42, 100, 2024, 7, 99]</code>).
    </td>
  </tr>
</table>

---

## 📊 Final Test Results (Mean ± Std over 5 Seeds)

All 6 models share the exact same tensors (`X_seq: [N, 40, 18]`, `X_static: [N, 49]`, `mask: [N, 40]`), unified `AdamW` training engine with dynamic `pos_weight`, and 5 random seeds:

| Horizon | Best Baseline (Team 2) | Team 3 `CNNHybrid` | Team 3 `MLPLSTM` | Peak ROC-AUC |
| :---: | :---: | :---: | :---: | :---: |
| **Week 5** | `0.6866 ± 0.0046` *(LSTM)* | `0.6855 ± 0.0048` | **`0.6887 ± 0.0026`** | `0.7925` |
| **Week 10** | **`0.7162 ± 0.0031`** *(GRU)* | `0.7125 ± 0.0055` | `0.7089 ± 0.0041` | `0.8408` |
| **Week 15** | `0.7372 ± 0.0078` *(LSTM)* | `0.7327 ± 0.0034` | **`0.7376 ± 0.0055`** | `0.8750` |
| **Week 20** | `0.7759 ± 0.0044` *(LSTM)* | **`0.7761 ± 0.0030`** | `0.7720 ± 0.0074` | **`0.9036`** |

<details>
<summary><b>📈 Click to expand full Test Metrics Table (F1, Recall, Precision, PR-AUC, ROC-AUC)</b></summary>
<br/>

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

</details>

<br/>

<div align="center">
  <img src="results/team3_vs_team2_validation.png" alt="Validation Performance Across Early Warning Horizons" width="95%" />
  <br/>
  <sub><i>Validation F1, PR-AUC, and ROC-AUC across Weeks 5, 10, 15, and 20 (Mean ± Std over 5 Seeds)</i></sub>
</div>

---

## 📁 Repository Structure

```text
oulad-early-warning/
├── 📄 README.md                          # Project overview, benchmarks & setup
├── 📄 requirements.txt                   # Python dependencies
├── 📄 .gitignore                         # Excludes heavy .pt, .npz, .pkl & raw CSVs
├── 📂 docs/
│   ├── DATA_CONTRACT.md                  # Tensor shapes, dtypes & split guarantees
│   └── EDA_NOTES.md                      # Dataset audit & exploratory findings
├── 📂 shared/
│   ├── config.py                         # Unified seeds, feature dimensions & paths
│   └── dataset.py                        # PyTorch OULADDataset & Early Warning masking
├── 📂 notebooks/
│   ├── 01_data_pipeline.ipynb            # Team 1: Preprocessing & tensor export
│   ├── 02_baselines_engine.ipynb         # Team 2: Training engine & MLP/GRU/LSTM/Bi-GRU
│   └── 03_hybrid_models.ipynb            # Team 3: CNNHybrid & HybridMLPLSTM
├── 📂 app/
│   ├── .streamlit/config.toml            # Custom light indigo UI theme
│   ├── roadmap_app.py                    # Main Streamlit portal (progress, risk, explorer)
│   ├── risk_page.py                      # PyTorch models & 5-seed ensemble inference
│   └── guinotebook.ipynb                 # Kaggle launcher with Cloudflare Tunnel
└── 📂 results/
    ├── eda_plots/                        # 9 EDA charts from Team 1
    ├── team2_all_weeks_individual.csv    # 80 validation runs (Team 2)
    ├── team2_all_weeks_summary.csv       # Mean ± std summary (Team 2)
    ├── team2_baselines_validation.png    # Team 2 baseline curves
    ├── team3_vs_team2_test.csv           # Final test comparison table
    └── team3_vs_team2_validation.png     # All 6 models validation curves
```

---

## 🚀 Quick Start

<details open>
<summary><b>Option A — Run Locally (Streamlit GUI, No Kaggle Phone Verification Needed)</b></summary>

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/oulad-early-warning.git
cd oulad-early-warning

# 2. Install dependencies
pip install -r requirements.txt

# 3. Place OULAD raw CSVs + Team 1/2/3 Kaggle outputs inside ./data/
# 4. Launch My Study Space
cd app
streamlit run roadmap_app.py
```
</details>

<details>
<summary><b>Option B — Run on Kaggle with Cloudflare Tunnel</b></summary>

1. Open the [GUI Notebook](https://www.kaggle.com/code/rokayaalaaa78/guinotebook) and click **Copy & Edit** (enable **Internet On**).
2. Attach all 4 Kaggle inputs: `vjcalling/ouladdata` + outputs of Team 1, Team 2, and Team 3 notebooks.
3. Run cells in order (`1 -> 2 -> 3 -> 6 -> 4`) and open the generated `trycloudflare.com` link.

</details>

---

<!-- Animated Wave Footer -->
<div align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:06B6D4,50:7C3AED,100:4F46E5&height=120&section=footer" width="100%" />
</div>
