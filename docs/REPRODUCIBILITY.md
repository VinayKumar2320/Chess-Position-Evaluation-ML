# Reproducibility Guide

## CS-GY 6923: Graduate Machine Learning — Final Project
**"Can Neural Networks Evaluate Chess Without Search? — Investigating the Limits of Static Position Evaluation"**

**Team 4:**  
- Vinay Kumar (`vk2771`)  
- Shalini Gupta (`sg9152`)  
- Eesha Paruchuri (`ep3523`)  

**NYU Tandon School of Engineering | Department of Computer Science & Engineering**

---

### 1. Environment Specifications

| Component | Specification |
| :--- | :--- |
| **Operating System** | macOS 14+ (Apple Silicon M-Series) or Linux (x86_64 / ARM64) |
| **Python Version** | Python 3.10, 3.11, 3.12, or 3.13 |
| **Deep Learning Framework** | PyTorch >= 2.2.0 (CPU, MPS, or CUDA) |
| **Chess Domain Library** | `python-chess` >= 1.11.0 |
| **Report Generation** | `reportlab` >= 5.0.0, `Pillow` >= 10.2.0 |
| **Random Seeds Evaluated** | `[42, 123, 2026, 7, 99]` |

---

### 2. Dependency Setup

Install all required dependencies using `pip`:

```bash
pip install -r requirements.txt
```

If running in a constrained or sandboxed environment with pre-packaged pure-Python libraries in `./deps`:
```bash
export PYTHONPATH=".:./deps:$PYTHONPATH"
export PYTHONNOUSERSITE=1
export MPLCONFIGDIR=/tmp
```

---

### 3. Repository Directory Structure

```
.
├── 01_Dataset_Preparation.ipynb            # Phase 1: FEN parsing, phase classification, balance heuristics
├── 02_Stockfish_Evaluation.ipynb           # Phase 1: Stockfish Depth 8 vs 16 engine evaluations & sigmoid
├── 03_Baseline_Models.ipynb                # Phase 1: Material balance, OLS, and Ridge regression
├── 04_Neural_Network_Models.ipynb          # Phase 1: 18-channel ChessMLP and ChessCNN architectures
├── 05_Experiments_and_Results.ipynb        # Phase 1: Statistical evaluation and error analysis
├── 06_Data_Leakage_Audit.ipynb             # Phase 2: Split integrity, duplicate FEN audit, pawn structures
├── 07_Depth20_And_Clipping_Ablation.ipynb  # Phase 2: Stockfish Depth 20 robustness and clipping checks
├── 08_Learning_Curves_And_Seed_Robustness.ipynb # Phase 2: Multi-seed learning curves and variance analysis
├── 09_Failure_Analysis_And_Ablations.ipynb # Phase 2: 12-channel CNN discovery, phase error analysis
├── 10_Investigation_Summary.ipynb          # Phase 2: Investigation checkpoint synthesis & hypothesis status
├── 11_CNN_Channel_Ablation.ipynb           # Phase 3 (FINAL): Controlled input-channel ablation & diagnostics
│
├── src/                                    # Reusable modular source code
│   ├── __init__.py                         # Exports all key functions and models
│   ├── channel_ablation.py                 # 6-channel config definitions, training loops, paired tests
│   ├── data.py                             # Dataset loading, caching, and preprocessing
│   ├── encoding.py                         # 18-channel spatial tensor encoding (pieces + turn + castling + ep)
│   ├── metrics.py                          # MAE, RMSE, Spearman rank correlation, Wilcoxon tests
│   ├── models.py                           # Flexible ChessMLP and ChessCNN supporting arbitrary channel counts
│   └── visualization.py                    # Learning curve plots, scatter plots, chessboard rendering
│
├── scripts/                                # Standalone execution and generation scripts
│   ├── run_cnn_channel_ablation.py         # Executes 30 CNN runs, 30 MLP runs, paired tests, and figures
│   ├── generate_notebook_11.py             # Generates fully executed Notebook 11
│   ├── generate_final_pdf_report.py        # Generates publication-grade PDF research paper via ReportLab
│   ├── generate_investigation_figures.py   # Checkpoint figure generation
│   ├── run_failure_and_ablations.py        # Checkpoint failure analysis
│   └── run_investigation_experiments.py    # Checkpoint experiments
│
├── data/                                   # Data files and evaluation caches
│   ├── pilot_positions.csv                 # 2,000 raw FEN positions from Lichess Open Database
│   ├── pilot_evaluations.csv               # 1,801 continuous positions with Stockfish 16 depth 8 and 16 evals
│   ├── pilot_evaluations_tensors.npz       # Pre-encoded (1801, 18, 8, 8) float32 board tensors
│   └── depth20_robustness_positions.csv    # 98 positions re-evaluated at Stockfish Depth 20
│
├── final_artifacts/                        # Final experimental outputs (models, tables, figures)
│   ├── models/                             # Trained PyTorch weights (.pt) across all configs and seeds
│   ├── tables/                             # CSV summaries, paired t-tests, and feature prevalence
│   └── figures/                            # Publication-grade PNG figures and chessboard diagrams
│
├── ML_Final_Project_Report.pdf             # Complete 20-section publication-grade PDF research paper
├── ML_Final_Project_Report.md              # Markdown research paper source
├── FINAL_DEMO_SCRIPT.md                    # 7.5-minute spoken presentation script for Team 4
├── FINAL_DEMO_OUTLINE.md                   # Minute-by-minute visual demo outline
├── EXPERIMENTS.md                          # Comprehensive experimental log and registry
├── REPRODUCIBILITY.md                      # This reproducibility guide
├── FINAL_SUBMISSION_CHECKLIST.md           # Submission verification and integrity checklist
├── README.md                               # Project overview and executive summary
└── requirements.txt                        # Complete Python dependencies
```

---

### 4. End-to-End Reproduction Steps

#### Step 1: Execute the Controlled Channel Ablation Pipeline
Run the master ablation script to train 30 CNN models, 30 MLP models, compute paired significance tests, analyze feature sparsity, and generate all final figures:

```bash
PYTHONPATH=.:./deps PYTHONNOUSERSITE=1 python3 scripts/run_cnn_channel_ablation.py
```
*Expected Execution Time:* ~5–8 minutes on modern multi-core CPU.  
*Outputs Generated:*
- `final_artifacts/tables/auxiliary_feature_prevalence.csv`
- `final_artifacts/tables/cnn_channel_ablation_summary.csv`
- `final_artifacts/tables/cnn_channel_ablation_all_runs.csv`
- `final_artifacts/tables/cnn_paired_comparisons.csv`
- `final_artifacts/tables/cnn_cumulative_addition.csv`
- `final_artifacts/tables/mlp_channel_ablation_summary.csv`
- `final_artifacts/tables/mlp_paired_comparisons.csv`
- `final_artifacts/tables/per_position_channel_error_analysis.csv`
- `final_artifacts/figures/fig1_channel_ablation_comparison.png`
- `final_artifacts/figures/fig2_spatial_bias_mechanism.png`
- `final_artifacts/figures/fig3_cumulative_addition.png`
- `final_artifacts/figures/fig4_seed_variance_by_config.png`
- `final_artifacts/figures/fig5_cnn_vs_mlp_channel_interaction.png`
- `final_artifacts/figures/case_study_1.png` through `case_study_4.png`
- `final_artifacts/models/CNN_cfg*.pt` and `final_artifacts/models/MLP_cfg*.pt`

#### Step 2: Generate and Validate Notebook 11
Assemble and execute `11_CNN_Channel_Ablation.ipynb`:

```bash
PYTHONPATH=.:./deps PYTHONNOUSERSITE=1 python3 scripts/generate_notebook_11.py
```

#### Step 3: Compile the Final Academic Research Paper (PDF)
Compile the publication-grade research paper using ReportLab:

```bash
PYTHONPATH=.:./deps PYTHONNOUSERSITE=1 python3 scripts/generate_final_pdf_report.py
```
*Output Generated:* `ML_Final_Project_Report.pdf`.

---

### 5. Deterministic Random Seeds

All stochastic operations (PyTorch weight initializations, data loader shuffling, and train-validation splits) are governed by explicit seeds:
- Default experimental seeds: `[42, 123, 2026, 7, 99]`
- Data splitting seed: `42` (ensuring exact match with the original 1,262 train / 271 val / 268 test split).
- Deterministic flags:
  ```python
  torch.manual_seed(seed)
  np.random.seed(seed)
  random.seed(seed)
  if torch.cuda.is_available():
      torch.cuda.manual_seed_all(seed)
  ```
