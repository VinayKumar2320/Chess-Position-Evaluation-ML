# Experimental Registry & Technical Log

## CS-GY 6923: Graduate Machine Learning — Final Project
**"Can Neural Networks Evaluate Chess Without Search? — Investigating the Limits of Static Position Evaluation"**

**Team 4:** Vinay Kumar (`vk2771`), Shalini Gupta (`sg9152`), Eesha Paruchuri (`ep3523`)  
**Institution:** NYU Tandon School of Engineering  

---

## 1. Experimental Overview & Evolution

This document maintains the complete, immutable historical registry of all computational experiments conducted across the three phases of our project.

```
+--------------------------------------------------------------------------------------------------------+
|                                  PROJECT EXPERIMENTAL TIMELINE                                         |
+--------------------------------------------------------------------------------------------------------+
| Phase 1: MVP & Baseline Benchmarking                                                                   |
|   ├── Material Balance Baseline (Piece values: P=1, N=3, B=3, R=5, Q=9)                                |
|   ├── Ordinary Least Squares (OLS) Linear Regression (18-channel flattened features)                   |
|   ├── L2-Regularized Ridge Regression (alpha tuning: 0.01 to 1000.0)                                   |
|   ├── Baseline ChessMLP (18-channel, 3 hidden layers: 512, 256, 128)                                   |
|   └── Baseline ChessCNN (18-channel, 3 conv layers: 64, 128, 256)                                      |
|                                                                                                        |
| Phase 2: Investigation & Iteration Checkpoint                                                          |
|   ├── Data Leakage Audit (0 duplicate FENs across splits; pawn-hash verification)                      |
|   ├── Stockfish Depth-20 Re-evaluation (98 positions; search stability delta analysis)                 |
|   ├── Multi-Seed Training Curves (Seeds: 42, 123, 2026; early stopping dynamics)                       |
|   ├── Target Clipping Saturation (|cp| >= 1000 analysis across search depths)                          |
|   └── Failure Analysis & 12-Channel CNN Discovery (Ablating auxiliary channels recovers CNN)          |
|                                                                                                        |
| Phase 3: Final Controlled Channel Ablation & Diagnostic Investigation (Professor Feedback Focus)      |
|   ├── Auxiliary Feature Frequency & Sparsity Audit (Turn, Castling, En-Passant prevalence)             |
|   ├── Controlled CNN Channel Ablation (Configs A, B, C, D, E, F across 5 seeds = 30 runs)             |
|   ├── Architecture Interaction Test on ChessMLP (Configs A-F across 5 seeds = 30 runs)                 |
|   ├── Cumulative Channel Addition Sequence (12 -> 13 -> 17 -> 18 channels)                            |
|   ├── Paired Statistical Significance Testing (Paired t-tests & Wilcoxon signed-rank tests)           |
|   └── Per-Position Error Analysis & Qualitative Case Studies (4 tactical/positional boards)           |
+--------------------------------------------------------------------------------------------------------+
```

---

## 2. Experimental Phase 1: MVP & Baseline Benchmarking

### 2.1 Dataset Partitioning & Target Formulation
- **Source:** 2,000 positions sampled from Lichess Open Database.
- **Engine:** Stockfish 16 (Single thread, Apple Silicon M1 Pro).
- **Depths:** Shallow (Depth 8, ~2,990 nodes/pos, 9.35 ms/pos) vs. Deep (Depth 16, ~117,286 nodes/pos, 290.94 ms/pos).
- **Target Transformation:** Logistic win-probability sigmoid $W = \frac{1}{1 + \exp(-\text{cp}/400.0)}$.
- **Continuous Subset Filtering:** Excluded 199 mate positions ($9.95\%$), retaining 1,801 positions.
- **Data Splits:**
  - Train: 1,262 positions ($70.07\%$)
  - Validation: 271 positions ($15.05\%$)
  - Held-out Test: 268 positions ($14.88\%$)

### 2.2 Phase 1 Model Performance Summary

| Model | Input Shape | Params | Train MAE | Val MAE | Test MAE | Test RMSE | Spearman $r_s$ | Status / Takeaway |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Material Heuristic** | 1 (diff) | 0 | 0.1725 | 0.1685 | 0.1558 | 0.2723 | 0.6120 | Simple baseline; struggles on equal material |
| **OLS Regression** | 1,152 (flat) | 1,153 | 0.0842 | 0.2310 | 0.2245 | 0.3883 | 0.4120 | Severe overfitting; multicollinear features |
| **Ridge Regression ($\alpha=5.0$)** | 1,152 (flat) | 1,153 | 0.1412 | 0.1582 | 0.1542 | 0.2398 | 0.6285 | Strong linear baseline; optimal $\alpha=5.0$ |
| **ChessMLP (Original)** | 18 ch (flat) | 682,753 | 0.0782 | 0.1309 | **0.1264** | **0.2012** | **0.6517** | Clear non-linear advantage over material |
| **ChessCNN (Original)** | $18 \times 8 \times 8$ | 310,433 | 0.1420 | 0.1690 | **0.1749** | **0.2932** | **0.5218** | Underperformed material; high seed instability |

---

## 3. Experimental Phase 2: Investigation Checkpoint Retrospective

### 3.1 Data Leakage Audit (Notebook 06)
- **Exact Duplicate FENs:** 0 duplicates across Train, Val, and Test splits.
- **Pawn-Structure Overlap:** No full board identical pawn configurations with conflicting labels.
- **Conclusion:** Dataset splits represent rigorous, independent test distributions.

### 3.2 Stockfish Depth-20 Stability (Notebook 07)
- **Positions Evaluated:** 98 stratified positions re-evaluated at Stockfish Depth 20.
- **Findings:** Target win probabilities stabilized between Depth 16 and Depth 20 with mean absolute shift $< 0.015$, confirming that Depth 16 serves as a robust proxy for engine truth.
- **Clipping Saturation:** Only $0.83\%$ of shallow and $3.78\%$ of deep positions reached the $\pm 1000$ centipawn clipping threshold, indicating the sigmoid operates primarily within its active, non-saturated linear regime.

### 3.3 The 12-Channel CNN Discovery (Notebook 09)
- In Notebook 09, an exploratory ablation removed the 6 auxiliary channels (Turn, Castling, En-passant) from `ChessCNN`, feeding only the 12 piece planes ($12 \times 8 \times 8$).
- **Result:** Test MAE plunged from $0.1749$ to $0.1032$ (a $41\%$ error reduction!).
- **Professor Feedback:** Prioritize investigating this specific phenomenon before taking on larger architectures or expanded datasets.

---

## 4. Experimental Phase 3: Controlled Input-Channel Ablation (Final Submission)

### 4.1 Configuration Matrix

| Config | Name | Channels Extracted | Num Channels | Conv1 Input Dim | Params (CNN) | Params (MLP) |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| **A** | Pieces only | 0..11 (Piece planes) | 12 | 12 | 308,705 | 651,905 |
| **B** | Pieces + turn | 0..11, 12 (Side to move) | 13 | 13 | 309,281 | 654,465 |
| **C** | Pieces + castling | 0..11, 13..16 (K, Q, k, q) | 16 | 16 | 311,009 | 662,145 |
| **D** | Pieces + en passant | 0..11, 17 (EP target) | 13 | 13 | 309,281 | 654,465 |
| **E** | Pieces + turn + castling | 0..16 | 17 | 17 | 311,585 | 664,705 |
| **F** | All original features | 0..17 (Full 18-ch baseline) | 18 | 18 | 312,161 | 667,265 |

### 4.2 Hyperparameter Standardization
All 60 deep learning models (30 CNN runs + 30 MLP runs) were trained under strictly identical optimization conditions:
- **Optimizer:** AdamW (`lr=1e-3`, `weight_decay=1e-4`, `betas=(0.9, 0.999)`)
- **Loss Function:** Mean Squared Error (MSE)
- **Batch Size:** 64
- **Max Epochs:** 45 with early stopping patience = 12 epochs on validation loss
- **Seeds Evaluated:** `[42, 123, 2026, 7, 99]`
- **Device:** CPU / Apple Silicon MPS (deterministic seeds enforced)

---

## 5. Summary of Key Scientific Insights

1. **Spatial Inductive Bias Distortion:**
   Convolutional layers apply spatially translation-invariant $3 \times 3$ filters. When applied to uniform $8 \times 8$ broadcast planes (e.g. constant $1.0$ for White to move or castling availability), the convolution computes a uniform spatial bias $\sum_{i,j} w_{ij} \times 1.0$ added to every receptive field across the board. This constant background gradient masks subtle piece-square coordinate interactions.

2. **Contrast with Dense Architecture Inductive Bias:**
   In `ChessMLP`, inputs are flattened to a 1D vector. Dense weights treat each input scalar independently. The 64 constant ones for White to move are simply 64 scalar weights that collapse into an effective bias term without distorting local spatial features. Consequently, `ChessMLP` benefits from auxiliary channels, while `ChessCNN` is disrupted by them.

3. **Feature Sparsity in En-Passant:**
   Channel 17 (en-passant target) occurs in 0% of the held-out test set and only 0.16% of training data. Allocating convolutional filter capacity to an uninformative, near-zero plane introduces spurious parameters that degrade generalization.

4. **Recommendation for Computer Chess Deep Learning:**
   Future architectures should adopt a **Two-Stream Topology**:
   - Stream 1: Convolutions or Vision Transformers operating strictly on $12 \times 8 \times 8$ piece planes.
   - Stream 2: A dense multi-layer perceptron processing scalar features (side to move, castling rights, move count).
   - Fusion: Concatenating the flattened piece representation with scalar embeddings before the final regression head.
