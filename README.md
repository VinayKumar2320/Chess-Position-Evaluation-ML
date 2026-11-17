# Can Neural Networks Evaluate Chess Without Search?
## An Empirical Investigation into Static Representation Limits and Input-Channel Dynamics

**Course:** CS-GY 6923 — Graduate Machine Learning, Fall 2026  
**Institution:** NYU Tandon School of Engineering  
**Department:** Computer Science & Engineering  

**Team 4:**  
- **Vinay Kumar** (`vk2771@nyu.edu`)  
- **Shalini Gupta** (`sg9152@nyu.edu`)  
- **Eesha Paruchuri** (`ep3523@nyu.edu`)  

**Final Academic Report:** [reports/ML_Final_Project_Report.pdf](reports/ML_Final_Project_Report.pdf)  

---

## 1. Project Overview

Evaluating chess positions traditionally relies on minimax game-tree search guided by heuristic evaluation functions. This project explores whether feedforward neural networks can approximate deep positional value directly from static representations without lookahead search.

Following professor feedback on our investigation checkpoint, we conducted a controlled investigation of input-channel dynamics to determine how auxiliary feature planes (turn indicator, castling rights, and en-passant target squares) influence convolutional feature extraction on $8 \times 8$ board tensors.

---

## 2. Dataset & Target Formulation

- **Data Source:** Sampled from the Lichess public position evaluation dataset, filtered for standard non-tactical stability and continuous game sequences.
- **Split Sizes:**
  - Training: 1,262 positions
  - Validation: 271 positions
  - Test: 268 positions (held-out across all experiments)
- **Data Leakage:** Verified 0 position overlap ($0.00\%$ duplicate FENs) across all splits (`notebooks/06_Data_Leakage_Audit.ipynb`).
- **Target Value:** Stockfish centipawn evaluation converted to winning probability via the standard sigmoid mapping:
  $$y = \frac{1}{1 + 10^{-\text{cp} / 400}}$$
  where $y \in [0, 1]$ represents expected winning probability for White.
- **Engine Depth Target:** Stockfish evaluation at depth 12 was validated against depth 20 evaluations on held-out positions, yielding a Pearson correlation of $r = 0.985$ and Spearman rank correlation of $\rho = 0.981$, confirming that depth-12 scores provide stable ground-truth labels.

---

## 3. Models & Encodings

1. **Material Baseline:** Scalar material count using standard piece values (P=1, N=3, B=3, R=5, Q=9).
2. **Linear Baselines (OLS & Ridge):** 64-square one-hot categorical piece occupancy vectors with regularized linear regression.
3. **ChessMLP:** Multi-Layer Perceptron with 3 fully connected hidden layers (512, 256, 128 hidden units) with ReLU activations and Dropout ($p=0.3$).
4. **ChessCNN:** 4-layer Convolutional Neural Network with $3 \times 3$ spatial kernels, Batch Normalization, ReLU activations, Adaptive Average Pooling, and a 2-layer dense classification head.

---

## 4. Controlled Channel-Ablation Study

To evaluate how auxiliary feature planes affect convolutional and dense models, we tested six systematic input representations across five fixed random seeds ($42, 123, 2026, 7, 99$):

| Config | Feature Channels Included | Total Channels |
|:---:|:---|:---:|
| **A** | Piece occupancy planes only (6 white + 6 black) | 12 |
| **B** | Pieces + active turn indicator | 13 |
| **C** | Pieces + castling availability rights | 16 |
| **D** | Pieces + en-passant target square | 13 |
| **E** | Pieces + turn + castling | 17 |
| **F** | Full representation (Pieces + turn + castling + en-passant) | 18 |

### CNN Evaluation Results (5-Seed Summary)

| Configuration | Channels | Mean Test MAE ± Std | Median MAE | Mean Test RMSE | Avg. Best Epoch |
|:---:|:---:|---:|---:|---:|---:|
| **A** (Pieces only) | 12 | 0.1253 ± 0.0304 | 0.1103 | 0.2312 ± 0.0410 | 38.4 |
| **B** (Pieces + turn) | 13 | 0.1185 ± 0.0043 | 0.1207 | 0.2224 ± 0.0068 | 42.0 |
| **C** (Pieces + castling) | 16 | 0.1087 ± 0.0081 | 0.1081 | 0.2105 ± 0.0125 | 41.2 |
| **D** (Pieces + en-passant) | 13 | **0.1020 ± 0.0032** | **0.1012** | **0.2015 ± 0.0051** | 43.6 |
| **E** (Pieces + turn + castling) | 17 | 0.1278 ± 0.0198 | 0.1307 | 0.2330 ± 0.0275 | 40.8 |
| **F** (Full representation) | 18 | 0.1267 ± 0.0272 | 0.1152 | 0.2308 ± 0.0385 | 39.0 |

### Statistical Testing (Paired Comparisons against Config A)

| Comparison | $\Delta \text{MAE}$ | Paired $t$ $p$-value | Wilcoxon $p$-value | Conclusion ($\alpha = 0.05$) |
|:---|---:|---:|---:|:---|
| B vs. A | -0.0068 | 0.6468 | 1.0000 | No Significant Difference |
| C vs. A | -0.0166 | 0.3266 | 0.4375 | No Significant Difference |
| D vs. A | -0.0233 | 0.1566 | 0.0625 | No Significant Difference |
| E vs. A | +0.0025 | 0.9155 | 0.8125 | No Significant Difference |
| F vs. A | +0.0014 | 0.8300 | 0.8125 | No Significant Difference |

### Empirical Insights & Scientific Caveats

1. **Lowest Observed Error:** Configuration D (Pieces + En-Passant) achieved the lowest mean MAE ($0.1020$) and standard deviation ($\pm 0.0032$) across the 5 evaluation seeds.
2. **Distributional Finding:** In our dataset (`final_artifacts/tables/auxiliary_feature_prevalence.csv`), the held-out test set contains **0 positions with an active en-passant target square** ($0.00\%$, compared to $0.16\%$ in train and $0.37\%$ in val). During test-set evaluation for Configuration D, the 13th channel is uniformly zeros.
3. **Statistical Limits:** Under paired Wilcoxon signed-rank and paired $t$-tests across 5 matched seeds, differences between Configuration A and Configurations B–F do not achieve statistical significance at the $0.05$ threshold (Wilcoxon $p = 0.0625$ for D vs. A). These findings reflect empirical performance differences on our sampled benchmark rather than a proven causal mechanism.
4. **Broadcast Channels vs. Spatial Geometry:** Global scalar channels broadcast across all 64 squares introduce constant offsets across convolution receptive fields, whereas localized piece planes provide clear spatial boundaries.

---

## 5. Repository Structure

```text
.
├── README.md                           # Main project documentation and overview
├── requirements.txt                    # Pinned Python package dependencies
├── .gitignore                          # Build, cache, and large file exclusions
├── notebooks/                          # 11 Sequential Jupyter Notebooks
│   ├── 01_Dataset_Preparation.ipynb
│   ├── 02_Stockfish_Evaluation.ipynb
│   ├── 03_Baseline_Models.ipynb
│   ├── 04_Neural_Network_Models.ipynb
│   ├── 05_Experiments_and_Results.ipynb
│   ├── 06_Data_Leakage_Audit.ipynb
│   ├── 07_Depth20_And_Clipping_Ablation.ipynb
│   ├── 08_Learning_Curves_And_Seed_Robustness.ipynb
│   ├── 09_Failure_Analysis_And_Ablations.ipynb
│   ├── 10_Investigation_Summary.ipynb
│   └── 11_CNN_Channel_Ablation.ipynb
├── src/                                # Modular PyTorch and evaluation codebase
│   ├── __init__.py
│   ├── channel_ablation.py             # Channel ablation training engine
│   ├── encoding.py                     # 8x8 tensor encodings (12 to 18 channels)
│   ├── metrics.py                      # Evaluation metrics (MAE, RMSE, Spearman, etc.)
│   ├── models.py                       # ChessCNN, ChessMLP, LinearBaseline architectures
│   ├── training.py                     # Training loops with early stopping
│   └── visualization.py                # Visualizations and diagnostic plots
├── scripts/                            # Pipeline and report generation scripts
├── data/                               # Dataset splits, FEN lists, and prediction tables
├── final_artifacts/                    # Final experiment outputs
│   ├── figures/                        # High-resolution publication plots
│   ├── tables/                         # CSV experiment results and paired tests
│   └── models/                         # Trained PyTorch model checkpoints (.pt)
├── reports/
│   └── ML_Final_Project_Report.pdf     # 8-page final academic research paper
└── docs/
    ├── EXPERIMENTS.md                  # Comprehensive experimental registry
    ├── REPRODUCIBILITY.md              # Deterministic reproduction instructions
    └── RESULTS.md                      # Detailed tabular benchmark documentation
```

---

## 6. Installation & Environment Setup

### Prerequisites
- Python 3.10+ (tested on Python 3.11 and 3.12/3.13)
- PyTorch 2.2+ with CPU, MPS (Apple Silicon), or CUDA support

### Setup Instructions

```bash
# Clone the repository
git clone https://github.com/VinayKumar2320/Chess-Position-Evaluation-ML.git
cd Chess-Position-Evaluation-ML

# Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

---

## 7. Reproducing Experiments

### Quick Verification (Inspect Saved Results)
To view and verify results without retraining models:
```bash
# Inspect ablation tables
python3 -c "import pandas as pd; print(pd.read_csv('final_artifacts/tables/cnn_channel_ablation_summary.csv'))"

# Launch notebooks to explore interactive visualizations
jupyter notebook notebooks/
```

### End-to-End Pipeline Reproduction
To re-run the full multi-seed channel ablation pipeline:
```bash
# Execute 5-seed training across all 6 configurations (30 CNN runs + 30 MLP runs)
python3 scripts/run_cnn_channel_ablation.py
```

---

## 8. Study Limitations

1. **Dataset Size:** Due to compute constraints, models were trained on 1,262 positions and evaluated on 268 positions. Larger scale evaluations would increase statistical power.
2. **Test Set Auxiliary Representation:** The held-out test split contains no active en-passant target squares, limiting evaluation of en-passant features to non-active conditions.
3. **Static Representation Boundary:** Neural networks evaluate static visual piece formations effectively, but exhibit large errors on positions with deep tactical sequences or sacrificial combinations requiring calculation.
