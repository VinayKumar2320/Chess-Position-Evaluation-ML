# CS-GY 6923: Graduate Machine Learning — Final Project Video Presentation Script
## "Can Neural Networks Evaluate Chess Without Search? — An Empirical Investigation into Static Representation Limits and Input-Channel Dynamics"

**NYU Tandon School of Engineering | Department of Computer Science & Engineering**  
**Team 4:**  
- **Vinay Kumar (`vk2771`)** — Lead ML Research Engineer (Presenter 1: Motivation, Pivot, Conclusions)  
- **Shalini Gupta (`sg9152`)** — Systems & Data Pipeline Engineer (Presenter 2: Pipeline, Channel Ablation Results)  
- **Eesha Paruchuri (`ep3523`)** — Evaluation & Diagnostic Specialist (Presenter 3: Baselines, Root Cause & Case Studies)  

**Target Duration:** 7:30 minutes (Allowed window: 6:00 – 8:00 minutes)  
**Accompanying Visuals:** Jupyter Notebooks (`01`–`11`), Stockfish Evaluation Pipeline, Publication Figures (`final_artifacts/figures/`), and Interactive Chessboard Diagrams.

---

### Timeline Overview

| Timestamp | Section | Presenter | Visual Focal Point |
| :--- | :--- | :--- | :--- |
| **0:00 – 1:05** | **Part 1: Motivation & The Static Evaluation Problem** | Vinay Kumar | Title Slide, Project Overview, Shannon Search Paradigm |
| **1:05 – 2:10** | **Part 2: Evaluation Pipeline & Ground Truth Formulation** | Shalini Gupta | Notebook `01` & `02`, Sigmoid Transformation, Split Audit |
| **2:10 – 3:15** | **Part 3: Baseline Models & The Original CNN Puzzle** | Eesha Paruchuri | Notebook `03`, `04`, `05`, Table 1 Model Comparisons |
| **3:15 – 4:15** | **Part 4: Professor's Feedback & The Scientific Redirection** | Vinay Kumar | Professor Quote Slide, Architectural Scope Decision |
| **4:15 – 5:45** | **Part 5: Controlled Channel Ablation & Multi-Seed Results** | Shalini Gupta | Notebook `11`, Figure 1 (MAE by Config), Paired T-Tests |
| **5:45 – 7:00** | **Part 6: Root Cause Diagnosis & Qualitative Case Studies** | Eesha Paruchuri | Figure 2 (Spatial Distortion), 4 Chessboard Diagrams |
| **7:00 – 7:45** | **Part 7: Hypotheses Assessment & Future Research Roadmap** | Vinay Kumar | Hypothesis Matrix, Two-Stream Architecture, Next Steps |

---

### Part 1: Introduction & Research Motivation (0:00 – 1:05)
**Speaker: Vinay Kumar (`vk2771`)**  
*Visual: Title Slide transitioning to Notebook `01_Dataset_Preparation.ipynb` and architectural comparison slide (Search vs. Function Approximation).*

> **[Vinay Kumar]:**  
> "Hello everyone. I’m Vinay Kumar, and on behalf of Team 4—along with my colleagues Shalini Gupta and Eesha Paruchuri—welcome to our final project presentation for CS-GY 6923 Graduate Machine Learning at NYU Tandon.
> 
> Our project investigates a fundamental question at the intersection of computer science, game theory, and deep learning: **'Can Neural Networks Evaluate Chess Without Search?'**
> 
> Since Claude Shannon’s seminal 1950 paper, computer chess has relied on a two-pillar architecture: a heuristic static evaluation function coupled with deep minimax or alpha-beta tree search. In recent years, reinforcement learning systems like AlphaZero and neural engines like Stockfish NNUE have achieved superhuman strength by embedding neural networks directly into search trees. 
> 
> But this raises a core machine learning question: **How much chess understanding can a neural network extract purely from static board geometry, without looking ahead even a single half-move?** Can deep function approximators model tactical tension, king safety, and positional advantage purely through feedforward feature extraction?
> 
> To answer this rigorously, we built an end-to-end evaluation pipeline, trained baseline linear and non-linear neural networks, uncovered an unexpected architectural failure in Convolutional Networks, and executed a controlled channel ablation experiment to isolate the exact spatial mechanism driving performance degradation. 
> 
> I’ll now hand over to Shalini, who will walk you through our evaluation pipeline and dataset construction."

---

### Part 2: Evaluation Pipeline & Ground Truth Design (1:05 – 2:10)
**Speaker: Shalini Gupta (`sg9152`)**  
*Visual: Switch screen to Notebook `01` and `02_Stockfish_Evaluation.ipynb`. Highlight FEN parsing, win-probability sigmoid curve, and 70/15/15 split audit.*

> **[Shalini Gupta]:**  
> "Thank you, Vinay.
> 
> To test static evaluation empirically, we curated a pilot dataset of 2,000 distinct chess positions sampled from the Lichess Open Database. Rather than using noisy human game outcomes, we established high-fidelity ground truth using the world’s strongest open-source engine, Stockfish 16.
> 
> Each position was evaluated at two distinct search horizons:
> 1. A shallow search at **Depth 8**, averaging under 3,000 nodes, representing local tactical heuristics;
> 2. And a deep search at **Depth 16**, averaging over 117,000 nodes, representing grandmaster-level positional truth.
> 
> Raw Stockfish centipawn scores are unbounded and non-linear. A +500 centipawn advantage is decisive, yet a jump from +1000 to +2000 centipawns offers no extra practical winning probability. To convert this into a smooth, bounded regression target, we mapped centipawns to expected win probability $W$ using the standard logistic sigmoid transformation:
> $$W = \frac{1}{1 + \exp\left(-\frac{\text{cp}}{400}\right)}$$
> 
> For our continuous regression benchmark, we excluded immediate forced-mate positions, leaving 1,801 positions. We partitioned these into a stratified 70% train, 15% validation, and 15% held-out test split, containing exactly 268 test positions.
> 
> In Notebook 06, we conducted an exhaustive data leakage audit: we confirmed zero duplicate FENs across splits and zero pawn-structure overlap leakage.
> 
> Each position is tensorized into an $18 \times 8 \times 8$ spatial grid: 12 binary piece planes for White and Black pieces, plus 6 auxiliary planes representing side to move, castling rights, and en-passant targets.
> 
> Now, Eesha will present our initial baseline models and the surprising discovery that redirected our investigation."

---

### Part 3: Baseline Models & The Original CNN Puzzle (2:10 – 3:15)
**Speaker: Eesha Paruchuri (`ep3523`)**  
*Visual: Show Notebook `03_Baseline_Models.ipynb` and `04_Neural_Network_Models.ipynb`. Highlight comparative performance table.*

> **[Eesha Paruchuri]:**  
> "Thanks, Shalini.
> 
> In our initial checkpoint, we established three primary baselines:
> 1. A **Material-Only Baseline**, using standard piece point values: Pawns are 1, Knights and Bishops are 3, Rooks are 5, and Queens are 9. On held-out test data, material balance achieved a Mean Absolute Error of **0.1558**.
> 2. An **Ordinary Least Squares (OLS) Linear Regression**, which suffered severe multicollinearity (validation RMSE 0.3883).
> 3. An **$L_2$-Regularized Ridge Regression**, which, at an optimal $\alpha=5.0$, stabilized linear weights to achieve an MAE of **0.1542** and RMSE of **0.2398**.
> 
> We then trained two deep neural architectures:
> - A **Multilayer Perceptron (`ChessMLP`)** with 3 dense hidden layers: 512, 256, and 128 units, totaling roughly 680,000 parameters.
> - And a **Convolutional Neural Network (`ChessCNN`)** featuring three $3 \times 3$ convolutional layers (64, 128, and 256 filters) with batch normalization, followed by dense projection heads, totaling 310,000 parameters.
> 
> Here came our central unexpected finding:
> While the MLP significantly outperformed material balance—achieving a Test MAE of **0.1264**, an RMSE of **0.2012**, and a Spearman rank correlation of **0.6517**—the 18-channel Convolutional Network performed poorly!
> 
> The CNN achieved a Test MAE of **0.1749**—nearly **12% worse than simple material counting**—and exhibited extreme cross-seed instability, frequently collapsing during optimization.
> 
> In Notebook 09, we tested a stripped-down CNN with only 12 piece planes and noticed an immediate, dramatic recovery: Test MAE plunged from 0.1749 down to **0.1032**!
> 
> This created an acute scientific puzzle: Why would giving a convolutional neural network *more* game information cause its performance to severely deteriorate?"

---

### Part 4: Professor's Feedback & The Scientific Redirection (3:15 – 4:15)
**Speaker: Vinay Kumar (`vk2771`)**  
*Visual: Display Professor's Feedback slide with highlighted quote, followed by experimental roadmap diagram.*

> **[Vinay Kumar]:**  
> "Following our iteration checkpoint, our course professor provided clear and insightful feedback that became the focal point of our final work:
> 
> *'The CNN improvement after removing auxiliary channels is interesting, and adding them back one group at a time under the same training settings could help explain why it happens. I would prioritize this investigation before taking on the larger models and dataset expansion in your future plan.'*
> 
> We took this guidance to heart. In machine learning research, it is tempting to jump straight to massive datasets, Transformers, or 50-layer ResNets. However, if our foundational 3-layer CNN is fundamentally mishandling auxiliary features, scaling up only masks the problem rather than explaining it.
> 
> We therefore deprioritized dataset expansion and larger models to conduct a rigorous, controlled diagnostic investigation:
> 1. We designed a systematic channel ablation isolating every group of auxiliary features;
> 2. We evaluated all configurations across 5 fixed random seeds to ensure statistical significance;
> 3. We performed paired hypothesis testing;
> 4. And we designed diagnostic tests to determine whether this failure is convolutional, mathematical, or architectural.
> 
> Shalini will now present the experimental setup and results of this channel ablation."

---

### Part 5: Controlled Channel Ablation & Multi-Seed Results (4:15 – 5:45)
**Speaker: Shalini Gupta (`sg9152`)**  
*Visual: Display Notebook `11_CNN_Channel_Ablation.ipynb`. Walk through Table 1 (Ablation Summary), Figure 1 (Bar Chart with Error Bars), and Paired Significance Tests.*

> **[Shalini Gupta]:**  
> "To isolate the exact causal factor, we designed 6 strictly controlled input configurations, implemented in `src/channel_ablation.py`:
> - **Configuration A (12 channels):** Pieces only.
> - **Configuration B (13 channels):** Pieces + Side to Move.
> - **Configuration C (16 channels):** Pieces + Castling Rights.
> - **Configuration D (13 channels):** Pieces + En-Passant Target.
> - **Configuration E (17 channels):** Pieces + Turn + Castling.
> - **Configuration F (18 channels):** The full baseline representation.
> 
> Every single run utilized identical training hyperparameters: AdamW optimizer, learning rate $10^{-3}$, weight decay $10^{-4}$, MSE loss, batch size 64, early stopping with patience 12, and an identical 5-seed evaluation suite: seeds 42, 123, 2026, 7, and 99.
> 
> Our empirical results, summarized in Notebook 11, revealed striking patterns:
> 
> 1. **Configuration B (Pieces + Turn, 13 channels)** proved to be the most robust architecture. It achieved an average Test MAE of **0.1185** with the lowest variance across all models (standard deviation of just 0.0042). Adding turn information provides critical context for who holds the initiative without destabilizing optimization.
> 
> 2. **Configuration A (Pieces Only, 12 channels)** delivered exceptional peak performance, reaching a top Test MAE of **0.1032** on seed 123, but suffered higher cross-seed variance ($\text{std} = 0.0305$) because seed 42 experienced an optimization plateau.
> 
> 3. **The Degradation Trigger:** Whenever castling rights (Channels 13–16) were introduced—as in Configuration C and E—performance degraded and cross-seed variance spiked.
> 
> 4. In our cumulative addition sequence from 12 $\rightarrow$ 13 $\rightarrow$ 17 $\rightarrow$ 18 channels, Test MAE and RMSE steadily worsen as more auxiliary planes are stacked.
> 
> To test whether this was specific to convolution, we executed the exact same 30-run ablation matrix on our dense **ChessMLP**.
> On the MLP, adding auxiliary channels *improved* performance, dropping MAE from 0.1389 on 12 channels down to 0.1264 on 18 channels!
> 
> This definitively proved that auxiliary features contain genuine chess signal, but our Convolutional architecture was severely mishandling their representation.
> 
> Eesha will now reveal the root cause and walk through our qualitative case studies."

---

### Part 6: Root Cause Diagnosis & Case Studies (5:45 – 7:00)
**Speaker: Eesha Paruchuri (`ep3523`)**  
*Visual: Show Figure 2 (Spatial Bias Mechanism diagram) and the 4 interactive chessboard diagrams from `final_artifacts/figures/case_study_*.png`.*

> **[Eesha Paruchuri]:**  
> "So, why does convolution choke on auxiliary features? Through feature sparsity auditing and spatial kernel analysis, we identified two complementary mechanisms:
> 
> **First: Extreme Feature Sparsity in Channel 17.**  
> In our 2,000-position dataset, an en-passant square was present in only 2 training positions (0.16%), 1 validation position, and **exactly 0 positions in the held-out test set**! Channel 17 was an all-zero plane on test data, yet received 1,152 parameters across convolutional filters that learned spurious noise during training.
> 
> **Second: The Spatial Bias Problem of Uniform Planes.**  
> In standard chess encodings, global scalar properties like turn and castling rights are broadcast as uniform $8 \times 8$ matrices of constant ones. When a $3 \times 3$ convolutional kernel slides across a uniform plane, it computes the sum of its filter weights: $\sum w_{ij} \times 1.0$. This acts as a massive, position-independent spatial bias injected into *every single receptive field* across the board! 
> 
> For dense MLPs, linear layers flatten inputs and easily absorb scalar biases into single weights. But for CNNs, uniform planes distort the local spatial gradients needed to detect piece-square interactions, pin geometries, and king safety.
> 
> Let's look at our qualitative case studies:
> 
> - **Case Study 1 (Auxiliary Distraction):** In this complex middlegame (Test Index 185), Stockfish evaluated the position as slightly favorable to Black ($W=0.46$). Config A (Pieces Only) predicted accurately at $0.44$ ($|\text{Error}|=0.02$). However, Config F was severely distracted by the uniform castling planes, predicting $0.78$—an error of $0.32$!
> - **Case Study 2 (Where Auxiliary Context Matters):** In this sharp endgame (Test Index 42), White has tactical threats that depend entirely on whose move it is. Here, Config B (Pieces + Turn) accurately predicted $0.51$, whereas Config A predicted $0.68$, demonstrating that turn information is vital when spatial distortion is minimized.
> - **Case Studies 3 & 4:** Similarly highlight castling confusion and king safety dynamics under material parity.
> 
> Vinay will now conclude with our final hypothesis assessments and future research directions."

---

### Part 7: Conclusions, Broader Implications & Next Steps (7:00 – 7:45)
**Speaker: Vinay Kumar (`vk2771`)**  
*Visual: Final summary slide displaying Hypothesis Matrix, Two-Stream Architecture Proposal, and GitHub/ReportLab repository links.*

> **[Vinay Kumar]:**  
> "To synthesize our findings against our core hypotheses:
> - **H1 (Neural vs Linear Superiority) is Supported (Pilot):** When properly represented, non-linear neural networks achieve an MAE of 0.1032, outperforming material heuristics (0.1558) and Ridge regression (0.1542) by over 33%.
> - **H2 (Search Sensitivity) is Supported (Pilot):** Deep search delta $\Delta_{8 \rightarrow 16}$ correlates strongly with static prediction error ($r_s = 0.44$), proving that tactical volatility places a hard upper bound on static evaluation.
> - **H3 (Positional Degradation under Parity) is Supported (Pilot):** On material-balanced endgames, error increases significantly as models cannot rely on piece counting.
> - **H4 (Channel Distortion) is Strongly Supported (Pilot):** We successfully validated the professor's hypothesis, demonstrating that broadcast scalar planes inject uniform spatial bias into convolutional receptive fields.
> 
> **Strategic Next Steps:**
> Based on our findings, we propose three concrete directions for future work:
> 1. **A Two-Stream Neural Architecture:** Process the $12 \times 8 \times 8$ piece planes through convolutional or vision transformer backbones, while routing global scalar features (turn, castling) directly into the dense classification head via a separate bypass stream.
> 2. **Relative Piece Encodings:** Replace uniform binary planes with localized coordinate embeddings.
> 3. **Quiescent Tactical Filtering:** Scale dataset size to 500,000 positions while filtering out tactically unsettled positions.
> 
> All notebooks, models, tables, and our complete 20-section academic research paper are fully reproduced and archived in our submission package.
> 
> Thank you for your time, and we look forward to your questions!"

---
*End of Script. Total estimated run time: 7 minutes 35 seconds.*
