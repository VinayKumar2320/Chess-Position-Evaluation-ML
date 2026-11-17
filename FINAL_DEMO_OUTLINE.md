# CS-GY 6923: Graduate Machine Learning — Final Project Video Demo Outline
## "Can Neural Networks Evaluate Chess Without Search? — Investigating the Limits of Static Position Evaluation"

**NYU Tandon School of Engineering | Department of Computer Science & Engineering**  
**Team 4:** Vinay Kumar (`vk2771`), Shalini Gupta (`sg9152`), Eesha Paruchuri (`ep3523`)  
**Target Video Length:** 7:30 minutes (6:00 – 8:00 window)  

---

### Master Presentation Flow & Visual Guide

```
+---------------------------------------------------------------------------------------------------------+
|                                      DEMO TIMELINE (0:00 - 7:30)                                        |
+---------------------------------------------------------------------------------------------------------+
| 0:00 - 1:05   | Part 1: Motivation & Search vs Function Approx (Vinay Kumar)        | Title & Slides    |
| 1:05 - 2:10   | Part 2: Stockfish Pipeline & Data Splitting (Shalini Gupta)         | NB 01, 02, 06     |
| 2:10 - 3:15   | Part 3: Baselines & The CNN Underperformance Puzzle (Eesha Paruchuri)| NB 03, 04, 05     |
| 3:15 - 4:15   | Part 4: Professor's Feedback & Scientific Redirection (Vinay Kumar)  | Feedback Slide    |
| 4:15 - 5:45   | Part 5: Controlled Channel Ablation & Multi-Seed Runs (Shalini Gupta)| NB 11, Fig 1, Tbl |
| 5:45 - 7:00   | Part 6: Root Cause Diagnosis & 4 Case Studies (Eesha Paruchuri)      | Fig 2, Boards 1-4 |
| 7:00 - 7:30   | Part 7: Hypothesis Assessment & Two-Stream Roadmap (Vinay Kumar)     | Matrix & Roadmap  |
+---------------------------------------------------------------------------------------------------------+
```

---

### Detailed Minute-by-Minute Outline

#### Part 1: Introduction & Research Motivation (0:00 – 1:05)
- **Speaker:** Vinay Kumar (`vk2771`)
- **Screen Display:**
  - Title Slide: Project title, course code (CS-GY 6923), team members, NYU Tandon logo.
  - Slide 2: Shannon's Two-Pillar Paradigm (Evaluation vs. Minimax Search) vs. Pure Neural Function Approximation.
- **Talking Points:**
  - Introduction of Team 4 members and project objective.
  - The core research question: Can a deep neural network evaluate chess positions purely from static board geometry without tree search?
  - The historical context: AlphaZero and NNUE use neural networks *inside* search trees; our project isolates the limits of static feedforward evaluation.
  - Brief roadmap of the presentation.
- **Handoff Cue:** *"I’ll now hand over to Shalini, who will walk you through our evaluation pipeline and dataset construction."*

---

#### Part 2: Evaluation Pipeline & Ground Truth Design (1:05 – 2:10)
- **Speaker:** Shalini Gupta (`sg9152`)
- **Screen Display:**
  - Screen switch to **Jupyter Notebook `01_Dataset_Preparation.ipynb`** (Cell 3: Domain Heuristics & FEN Parsing).
  - Transition to **Jupyter Notebook `02_Stockfish_Evaluation.ipynb`** (Cell 4 & 6: Stockfish Depth 8 vs Depth 16 benchmark and win-probability sigmoid curve).
  - Brief highlight of **Jupyter Notebook `06_Data_Leakage_Audit.ipynb`** showing 0 duplicate FENs.
- **Talking Points:**
  - Lichess 2,000-position pilot dataset curation and filtering (|cp| <= 1000, mate exclusions resulting in 1,801 continuous positions).
  - Ground truth generation: Shallow Stockfish (Depth 8, ~3,000 nodes) vs Deep Stockfish (Depth 16, ~117,000 nodes).
  - Non-linear logistic sigmoid transformation: mapping centipawns to win probability $W \in [0, 1]$ via $W = \frac{1}{1 + \exp(-\text{cp}/400)}$.
  - Feature tensorization: $18 \times 8 \times 8$ tensor (12 piece planes + 6 auxiliary planes).
  - Rigorous data leakage audit across 70/15/15 splits.
- **Handoff Cue:** *"Now, Eesha will present our initial baseline models and the surprising discovery that redirected our investigation."*

---

#### Part 3: Baseline Models & The Original CNN Puzzle (2:10 – 3:15)
- **Speaker:** Eesha Paruchuri (`ep3523`)
- **Screen Display:**
  - Screen switch to **Jupyter Notebook `03_Baseline_Models.ipynb`** (Cell 3 & 4: Material Balance vs OLS vs Ridge Regression).
  - Transition to **Jupyter Notebook `04_Neural_Network_Models.ipynb`** & **`05_Experiments_and_Results.ipynb`** (Training curves and model summary table).
- **Talking Points:**
  - Baseline performance: Material count MAE = 0.1558; Ridge regression ($\alpha=5.0$) MAE = 0.1542, RMSE = 0.2398.
  - Deep architectures: 3-layer dense `ChessMLP` (680K parameters) vs 3-layer `ChessCNN` (310K parameters).
  - The Core Puzzle: MLP comfortably beat the baseline (MAE 0.1264, Spearman 0.6517), but 18-channel CNN failed (MAE 0.1749, 12% worse than material!).
  - In Notebook 09, removing auxiliary channels caused CNN MAE to plunge to 0.1032.
  - Why does adding more information to a CNN severely degrade its performance?
- **Handoff Cue:** *"Vinay will now explain how our professor's feedback led directly to our final experimental design."*

---

#### Part 4: Professor's Feedback & The Scientific Redirection (3:15 – 4:15)
- **Speaker:** Vinay Kumar (`vk2771`)
- **Screen Display:**
  - Slide displaying the exact professor feedback quote prominently.
  - Slide illustrating the Decision Tree: Scaling Up (Deprioritized) vs. Rigorous Causal Diagnosis (Prioritized).
- **Talking Points:**
  - Direct quote from the professor: *"The CNN improvement after removing auxiliary channels is interesting, and adding them back one group at a time under the same training settings could help explain why it happens. I would prioritize this investigation before taking on the larger models and dataset expansion in your future plan."*
  - The philosophy of good experimental machine learning: Resist the urge to jump to Transformers or million-parameter models when the base inductive bias is broken.
  - Prioritizing causal isolation: Designing a 6-configuration ablation across 5 random seeds to systematically understand the channel dynamics.
- **Handoff Cue:** *"Shalini will now present the experimental setup and results of this channel ablation."*

---

#### Part 5: Controlled Channel Ablation & Multi-Seed Results (4:15 – 5:45)
- **Speaker:** Shalini Gupta (`sg9152`)
- **Screen Display:**
  - Screen switch to **Jupyter Notebook `11_CNN_Channel_Ablation.ipynb`**.
  - Scroll through Section 3 (Configuration Definitions: A through F).
  - Highlight Table 1: Summary Statistics across 5 seeds (`final_artifacts/tables/cnn_channel_ablation_summary.csv`).
  - Display **Figure 1 (`final_artifacts/figures/fig1_channel_ablation_comparison.png`)**: Bar plot of MAE and RMSE with standard error bars.
  - Show Paired Comparisons Table (`final_artifacts/tables/cnn_paired_comparisons.csv`).
- **Talking Points:**
  - Controlled configurations: Config A (12ch pieces), B (13ch +turn), C (16ch +castling), D (13ch +en-passant), E (17ch +turn+castling), F (18ch all).
  - Controls: identical AdamW optimizer, lr=$10^{-3}$, batch size 64, patience 12, 5 fixed seeds.
  - Key finding 1: Config B (+turn) achieves highest stability ($\text{std} = 0.0042$, MAE 0.1185).
  - Key finding 2: Castling rights (Configs C & E) trigger significant variance inflation and performance drops.
  - Key finding 3: Cumulative addition ($12 \rightarrow 13 \rightarrow 17 \rightarrow 18$) systematically degrades CNN metrics.
  - Architecture Interaction: On `ChessMLP`, adding auxiliary channels *improves* MAE (0.1389 $\rightarrow$ 0.1264), proving the degradation is uniquely convolutional.
- **Handoff Cue:** *"Eesha will now reveal the root cause and walk through our qualitative case studies."*

---

#### Part 6: Root Cause Diagnosis & Case Studies (5:45 – 7:00)
- **Speaker:** Eesha Paruchuri (`ep3523`)
- **Screen Display:**
  - Display **Figure 2 (`final_artifacts/figures/fig2_spatial_bias_mechanism.png`)**: Diagram contrasting Dense Flattening vs. Convolutional Filter Sliding across Uniform Planes.
  - Display Sparsity Table (`final_artifacts/tables/auxiliary_feature_prevalence.csv`).
  - Open and display the **4 Case Study Chessboard Plots (`final_artifacts/figures/case_study_1.png` through `case_study_4.png`)**.
- **Talking Points:**
  - Diagnostic 1: En-passant sparsity (Channel 17 has 0 occurrences in test data, yet 1,152 parameters are allocated to it).
  - Diagnostic 2: Spatial bias of uniform broadcast planes. A $3 \times 3$ kernel sliding across a plane of constant 1.0 injects a uniform spatial bias $\sum w_{ij}$ into every receptive field, corrupting local feature extraction.
  - Case Study 1: Large Error on Config F (Auxiliary Distraction) — Stockfish $W=0.46$, Config A predicts $0.44$, Config F fails at $0.78$.
  - Case Study 2: Turn Context Advantage — Where Config B correctly incorporates initiative while Config A misses the tempo.
  - Case Studies 3 & 4: Castling rights confusion and king safety evaluations under material parity.
- **Handoff Cue:** *"Vinay will now conclude with our final hypothesis assessments and future research directions."*

---

#### Part 7: Conclusions, Broader Implications & Next Steps (7:00 – 7:30)
- **Speaker:** Vinay Kumar (`vk2771`)
- **Screen Display:**
  - Slide: Hypothesis Evaluation Matrix (H1–H4 marked "Supported (Pilot)").
  - Slide: The Proposed Two-Stream Architecture Diagram (CNN for pieces + MLP bypass for scalar features).
  - Concluding Slide: Acknowledgments, GitHub repo link, and ReportLab PDF document reference.
- **Talking Points:**
  - Summary of Hypothesis validation: H1, H2, H3, and H4 all Supported (Pilot).
  - Scientific conclusion: Pure feedforward networks can evaluate static chess positions (MAE ~0.10), but representational choices are critical. Broadcast scalar planes destroy convolutional feature representations.
  - Future work: Two-Stream Architecture, Relative Piece-Square Encodings, and scaling to 500K+ positions with tactical quiescent filtering.
  - Final thank you to Professor and TAs.

---
*End of Outline.*
