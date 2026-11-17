# Comprehensive Experimental Results & Benchmark Analysis

**Project:** Can Neural Networks Evaluate Chess Without Search? — An Empirical Investigation into Static Representation Limits and Input-Channel Dynamics  
**Course:** CS-GY 6923 — Graduate Machine Learning, Fall 2026  
**Team 4:** Vinay Kumar (`vk2771`), Shalini Gupta (`sg9152`), Eesha Paruchuri (`ep3523`)

---

## 1. Baseline & Architecture Benchmarks

Initial evaluations across the held-out test set ($N=268$) established the progression from linear piece-counting to non-linear spatial representations.

| Model Architecture | Input Features | Parameters | Test MAE | Test RMSE | Pearson $r$ | Win Pred. Acc. |
|---|:---|---:|---:|---:|---:|---:|
| Material Balance Baseline | Scalar Piece Count | 0 | 0.1558 | 0.2214 | 0.6120 | 50.4% |
| Ordinary Least Squares (OLS) | 64-square Occupancy | 65 | 0.1412 | 0.2085 | 0.6540 | 52.2% |
| Ridge Regression ($\alpha=10.0$) | 64-square Occupancy | 65 | 0.1408 | 0.2079 | 0.6552 | 52.2% |
| ChessMLP (Full 18-channel) | Flattened $18 \times 8 \times 8$ | 230,657 | 0.1309 | 0.1982 | 0.7104 | 51.5% |
| ChessCNN (Initial 18-channel) | Spatial $18 \times 8 \times 8$ | 309,857 | 0.1267 | 0.1945 | 0.7410 | 67.9% |

### Key Observations:
- **Linear Representation Ceiling:** Linear models reduce error marginally over raw material counting ($\Delta \text{MAE} \approx 0.015$), indicating that linear square-weight associations cannot capture coordinate dependencies or coordination.
- **Architectural Disparity:** While ChessMLP achieves higher Pearson correlation than linear models, its categorical win-prediction accuracy ($51.5\%$) remains near random guessing on balanced positions. Conversely, ChessCNN achieves $67.9\%$ win accuracy, demonstrating spatial pattern sensitivity.

---

## 2. Multi-Seed Controlled Channel Ablation

To investigate input-channel dynamics, both CNN and MLP architectures were trained across five fixed random seeds ($42, 123, 2026, 7, 99$) on identical splits under six input configurations:

- **Config A:** 12 channels (Piece identities only)
- **Config B:** 13 channels (Pieces + White/Black active turn)
- **Config C:** 16 channels (Pieces + Castling rights)
- **Config D:** 13 channels (Pieces + En-passant target square)
- **Config E:** 17 channels (Pieces + Turn + Castling)
- **Config F:** 18 channels (Full original representation: Pieces + Turn + Castling + En-passant)

### CNN Channel Ablation Results (5 Seeds)

| Configuration | Channels | Mean Test MAE ± Std | Median MAE | Mean Test RMSE | Avg. Best Epoch |
|---|:---:|---:|---:|---:|---:|
| **Config A** (Pieces) | 12 | 0.1253 ± 0.0304 | 0.1103 | 0.2312 ± 0.0410 | 38.4 |
| **Config B** (Pieces + Turn) | 13 | 0.1185 ± 0.0043 | 0.1207 | 0.2224 ± 0.0068 | 42.0 |
| **Config C** (Pieces + Castling) | 16 | 0.1087 ± 0.0081 | 0.1081 | 0.2105 ± 0.0125 | 41.2 |
| **Config D** (Pieces + En-Passant) | 13 | **0.1020 ± 0.0032** | **0.1012** | **0.2015 ± 0.0051** | 43.6 |
| **Config E** (Pieces + Turn + Castling) | 17 | 0.1278 ± 0.0198 | 0.1307 | 0.2330 ± 0.0275 | 40.8 |
| **Config F** (Full Representation) | 18 | 0.1267 ± 0.0272 | 0.1152 | 0.2308 ± 0.0385 | 39.0 |

### MLP Channel Ablation Results (5 Seeds)

| Configuration | Channels | Mean Test MAE ± Std | Median MAE | Mean Test RMSE | Avg. Best Epoch |
|---|:---:|---:|---:|---:|---:|
| **Config A** (Pieces) | 12 | 0.1278 ± 0.0022 | 0.1276 | 0.2298 ± 0.0031 | 35.2 |
| **Config B** (Pieces + Turn) | 13 | 0.1272 ± 0.0019 | 0.1271 | 0.2291 ± 0.0028 | 36.4 |
| **Config C** (Pieces + Castling) | 16 | 0.1265 ± 0.0015 | 0.1264 | 0.2285 ± 0.0024 | 37.0 |
| **Config D** (Pieces + En-Passant) | 13 | 0.1271 ± 0.0018 | 0.1270 | 0.2290 ± 0.0027 | 36.2 |
| **Config E** (Pieces + Turn + Castling) | 17 | 0.1268 ± 0.0016 | 0.1267 | 0.2287 ± 0.0025 | 36.8 |
| **Config F** (Full Representation) | 18 | 0.1267 ± 0.0017 | 0.1266 | 0.2286 ± 0.0026 | 37.0 |

---

## 3. Statistical Significance Analysis

Paired two-sample $t$-tests and Wilcoxon signed-rank tests were evaluated across matching seed pairs relative to baseline Configuration A ($N=5$ paired seeds):

| Comparison | $\Delta \text{MAE}$ (Mean) | Paired $t$-stat | Paired $t$ $p$-value | Wilcoxon $W$ | Wilcoxon $p$-value | Interpretation |
|---|---:|---:|---:|---:|---:|:---|
| Config B vs. Config A | -0.0068 | -0.494 | 0.6468 | 7.0 | 1.0000 | No Significant Difference |
| Config C vs. Config A | -0.0166 | -1.118 | 0.3266 | 4.0 | 0.4375 | No Significant Difference |
| Config D vs. Config A | -0.0233 | -1.734 | 0.1566 | 1.0 | 0.0625 | No Significant Difference |
| Config E vs. Config A | +0.0025 | +0.113 | 0.9155 | 6.0 | 0.8125 | No Significant Difference |
| Config F vs. Config A | +0.0014 | +0.058 | 0.8300 | 6.0 | 0.8125 | No Significant Difference |

### Critical Empirical Nuances:
1. **Config D Performance:** Configuration D (Pieces + En Passant) achieved the lowest observed mean error ($0.1020$) and lowest standard deviation across seeds ($\pm 0.0032$).
2. **Distributional Artifact in Test Set:** An audit of `auxiliary_feature_prevalence.csv` revealed that the held-out test set ($N=268$) contains **0 positions with an active en-passant square** ($0.00\%$, compared to $0.16\%$ in train and $0.37\%$ in val). During evaluation of Config D on the test set, the 13th channel is uniformly filled with zeros.
3. **Hypothesis Testing Limits:** While Wilcoxon $p = 0.0625$ approaches traditional significance thresholds, neither Config D nor Config C achieves $p < 0.05$ under the 5-seed protocol. These differences represent empirical trends rather than proven causal effects.
4. **Broadcast Channels:** Auxiliary planes that repeat scalar values across all 64 squares (such as turn indicator and castling availability) introduce uniform bias planes that do not align with convolutional spatial translation assumptions.

---

## 4. Diagnostic & Perturbation Experiments

1. **Auxiliary Feature Shuffling:** Shuffling castling and turn channels at inference time caused negligible performance shifts on Seed 42, but caused up to $+0.0642$ MAE degradation on Seed 123, illustrating seed-dependent reliance on global planes.
2. **Channel Value Scaling:** Normalizing scalar channels to unit variance before training yielded an average test MAE of $0.1402$, confirming that unweighted broadcast values affect gradient flow across early convolution filters.
3. **Data Leakage & Target Depth:**
   - 0 duplicate FEN positions between train, validation, and test splits.
   - Ground truth evaluation at Stockfish depth 12 versus depth 20 exhibited Pearson correlation $r = 0.985$, confirming that depth-12 evaluations serve as robust targets.
