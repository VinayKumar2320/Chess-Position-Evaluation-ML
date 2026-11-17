# CS-GY 6923: Graduate Machine Learning — Final Submission Checklist

**Project Title:** Can Neural Networks Evaluate Chess Without Search? — Investigating the Limits of Static Position Evaluation  
**Team 4:** Vinay Kumar (`vk2771`), Shalini Gupta (`sg9152`), Eesha Paruchuri (`ep3523`)  
**Institution:** NYU Tandon School of Engineering  
**Submission Date:** Fall 2026  

---

## 1. Master Deliverable Inventory

| Deliverable | Location | Description | Verification Status |
| :--- | :--- | :--- | :---: |
| **Notebook 01** | `01_Dataset_Preparation.ipynb` | Dataset curation, FEN parsing, heuristic features | [x] COMPLETE |
| **Notebook 02** | `02_Stockfish_Evaluation.ipynb` | Stockfish depth 8 vs 16 evaluations & sigmoid targets | [x] COMPLETE |
| **Notebook 03** | `03_Baseline_Models.ipynb` | Material balance, OLS, and regularized Ridge regression | [x] COMPLETE |
| **Notebook 04** | `04_Neural_Network_Models.ipynb` | Baseline 18-channel ChessMLP and ChessCNN | [x] COMPLETE |
| **Notebook 05** | `05_Experiments_and_Results.ipynb` | Statistical hypothesis testing and baseline results | [x] COMPLETE |
| **Notebook 06** | `06_Data_Leakage_Audit.ipynb` | Verification of 0 duplicate FENs and split isolation | [x] COMPLETE |
| **Notebook 07** | `07_Depth20_And_Clipping_Ablation.ipynb` | Depth 20 robustness and clipping saturation check | [x] COMPLETE |
| **Notebook 08** | `08_Learning_Curves_And_Seed_Robustness.ipynb` | Multi-seed training curves and variance analysis | [x] COMPLETE |
| **Notebook 09** | `09_Failure_Analysis_And_Ablations.ipynb` | Discovery of 12-channel CNN performance recovery | [x] COMPLETE |
| **Notebook 10** | `10_Investigation_Summary.ipynb` | Iteration checkpoint synthesis & hypothesis review | [x] COMPLETE |
| **Notebook 11** | `11_CNN_Channel_Ablation.ipynb` | **FINAL PRIORITY:** Controlled input-channel ablation | [x] COMPLETE |
| **Core Source Module** | `src/channel_ablation.py` | Configs A–F definitions, training loops, paired tests | [x] COMPLETE |
| **Ablation Pipeline** | `scripts/run_cnn_channel_ablation.py` | Executes 60 model runs, statistics, and figures | [x] COMPLETE |
| **Notebook 11 Generator**| `scripts/generate_notebook_11.py` | Assembles and validates executed Notebook 11 | [x] COMPLETE |
| **PDF Report Generator** | `scripts/generate_final_pdf_report.py` | Compiles publication-grade PDF report via ReportLab | [x] COMPLETE |
| **Master Research Paper**| `ML_Final_Project_Report.pdf` | Comprehensive 20-section publication-grade PDF paper | [x] COMPLETE |
| **Research Paper Source**| `ML_Final_Project_Report.md` | Complete Markdown source for research paper | [x] COMPLETE |
| **Recorded Demo Script** | `FINAL_DEMO_SCRIPT.md` | 7.5-minute natural spoken script for Team 4 | [x] COMPLETE |
| **Recorded Demo Outline**| `FINAL_DEMO_OUTLINE.md` | Minute-by-minute visual demo outline & cues | [x] COMPLETE |
| **Project Overview** | `README.md` | Executive summary, reproduction, repository map | [x] COMPLETE |
| **Dependency Specs** | `requirements.txt` | Complete pinned/minimum environment requirements | [x] COMPLETE |
| **Experimental Log** | `EXPERIMENTS.md` | Comprehensive registry of all computational runs | [x] COMPLETE |
| **Reproducibility Guide**| `REPRODUCIBILITY.md` | Detailed step-by-step reproduction instructions | [x] COMPLETE |
| **Submission Package** | `ML_Final_Project_Submission.zip` | Standalone packaged archive of all project artifacts | [x] COMPLETE |

---

## 2. Scientific & Pedagogical Alignment Checklist

- [x] **Professor's Feedback Directly Addressed:**
  - Evaluated Configs A through F (12, 13, 16, 13, 17, 18 channels) isolating pieces, turn, castling, and en-passant.
  - Prioritized causal diagnosis over premature scaling (Transformers, ResNets, larger datasets).
- [x] **Statistical Rigor & Multi-Seed Validation:**
  - All configurations evaluated across 5 fixed random seeds (`[42, 123, 2026, 7, 99]`).
  - Paired t-tests and Wilcoxon signed-rank tests computed against baseline Config A.
- [x] **Diagnostic Investigation of Failure Mechanism:**
  - Feature sparsity evaluated: Identified that Channel 17 (en-passant) is 0% prevalent in test data.
  - Inductive bias contrast established: Tested identical ablation on `ChessMLP`, proving degradation is unique to convolution.
  - Spatial bias mechanism explained: Uniform $8 \times 8$ broadcast planes inject uniform spatial offsets $\sum w_{ij}$ into every convolutional receptive field.
- [x] **Qualitative Case Studies:**
  - 4 distinct chessboard diagrams rendered with piece positions, true evaluations, and model prediction comparisons.
- [x] **Hypothesis Framing Compliance:**
  - Hypotheses labeled strictly as "Supported (Pilot)" rather than definitively proven.
  - Depth-20 evaluation framed as a persistent association rather than establishing absolute causality.
- [x] **Zero Code Redundancy & Preservation:**
  - Existing notebooks `01` through `10` preserved intact.
  - All new functionality modularized in `src/channel_ablation.py`.
