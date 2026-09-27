# Step 5 — ML Matching Model & F0.5 Metric Optimization Report

## Executive Summary
Trained **LightGBM (LGBMClassifier)** pairwise binary classifier over **3,200 training S1 queries** and evaluated on **800 validation S1 queries** with zero entity leakage.
Evaluated precision-heavy **F0.5 metric** optimization over validation set, achieving **27.10% F0.5 score** (Precision: **23.13%**, End-to-End Recall: **3.88%**) at optimal decision threshold **tau* = 0.990**.

---

## Validation Performance Breakdown

| Metric | Score (%) | Absolute Count |
| :--- | :---: | :---: |
| **Validation Precision** | **23.13%** | 31 TP / 134 Predicted |
| **Model Conditional Recall** | **86.11%** | 31 TP / 36 Retained Candidates |
| **Candidate Blocking Recall** | **4.50%** | 36 Retained Candidates / 800 True Pairs |
| **End-to-End System Recall** | **3.88%** | 31 Predicted / 800 True Pairs |
| **Validation F0.5 Score** | **27.10%** | Precision weighted 4x higher than Recall |
| **Source 2 F0.5 Score** | **27.68%** | Precision: 23.44%, Recall: 100.00% |
| **Source 3 F0.5 Score** | **26.58%** | Precision: 22.86%, Recall: 76.19% |

---

## Threshold Sweep Stability

| Threshold (tau) | Precision (%) | Recall (%) | F0.5 Score (%) | True Positives (TP) | False Positives (FP) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **0.100** | 9.83% | 94.44% | **11.97%** | 34 | 312 |
| **0.300** | 11.64% | 94.44% | **14.12%** | 34 | 258 |
| **0.500** | 12.89% | 91.67% | **15.57%** | 33 | 223 |
| **0.700** | 14.60% | 91.67% | **17.55%** | 33 | 193 |
| **0.900** | 17.49% | 88.89% | **20.83%** | 32 | 151 |
| **0.945** | 18.71% | 88.89% | **22.22%** | 32 | 139 |
| **0.950** | 19.28% | 88.89% | **22.86%** | 32 | 134 |
| **0.955** | 18.90% | 86.11% | **22.40%** | 31 | 133 |
| **0.960** | 19.50% | 86.11% | **23.07%** | 31 | 128 |
| **0.965** | 19.62% | 86.11% | **23.20%** | 31 | 127 |
| **0.970** | 20.26% | 86.11% | **23.92%** | 31 | 122 |
| **0.975** | 20.67% | 86.11% | **24.37%** | 31 | 119 |
| **0.980** | 20.95% | 86.11% | **24.68%** | 31 | 117 |
| **0.985** | 22.63% | 86.11% | **26.54%** | 31 | 106 |
| **0.990** **(Optimal)** | 23.13% | 86.11% | **27.10%** | 31 | 103 |

---

## Top 15 Feature Importances

| Rank | Feature Name | Group | Importance Score |
| :---: | :--- | :--- | :---: |
| 1 | `blocking_score` | Feature | 556.0000 |
| 2 | `address_token_jaccard` | Feature | 350.0000 |
| 3 | `name_char_3gram_jaccard` | Feature | 315.0000 |
| 4 | `blocking_rank` | Feature | 253.0000 |
| 5 | `address_token_containment` | Feature | 237.0000 |
| 6 | `address_char_4gram_jaccard` | Feature | 213.0000 |
| 7 | `name_char_4gram_jaccard` | Feature | 209.0000 |
| 8 | `address_char_3gram_jaccard` | Feature | 159.0000 |
| 9 | `cross_name_minus_addr_sim` | Feature | 153.0000 |
| 10 | `address_token_overlap_count` | Feature | 145.0000 |
| 11 | `address_length_cand` | Feature | 137.0000 |
| 12 | `name_seq_matcher_sim` | Feature | 122.0000 |
| 13 | `address_length_ratio` | Feature | 122.0000 |
| 14 | `name_length_ratio` | Feature | 116.0000 |
| 15 | `cross_name_addr_sim_ratio` | Feature | 116.0000 |

---

*Generated automatically by `src/train_model.py`.*
