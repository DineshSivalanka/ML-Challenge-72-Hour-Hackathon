# Step 4 — Pairwise Feature Engineering Report

## Executive Summary
This document documents the pairwise feature extraction pipeline built for **Amazon ML Challenge 2026 — Business Entity Resolution**.
Evaluated over **3,000 S1 query entities** generating **598,873 candidate pairs** (**4 positive ground-truth pairs**, **598,869 negative pairs**).

---

## Pipeline Overview & Efficiency
- **Total Features Created**: 72
- **Total Candidate Pairs Extracted**: 598,873
- **Positive Pairs ($y=1$)**: 4 (0.00%)
- **Negative Pairs ($y=0$)**: 598,869 (100.00%)
- **Feature Extraction Speed**: 847.19s (706.9 pairs/sec)
- **Peak RAM Memory**: 0.00 MB
- **Quality Check**: 0 NaN / 0 Inf values

---

## Discriminative Feature Separation (Positive vs Negative Mean)

| Feature Name | Group | Pos Mean | Neg Mean | Separation (|Pos - Neg|) | Description |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `blocking_rank` | Rank | 1.2500 | 50.4581 | **49.2081** | Candidate rank position within query candidate list (1..K) |
| `address_length_s1` | Quality | 43.2500 | 49.9179 | **6.6679** | Length of normalized Source 1 address |
| `cross_name_addr_sim_ratio` | Cross | 19.2925 | 15.3373 | **3.9552** | Ratio of Name Jaccard to Address Jaccard |
| `address_token_overlap_count` | Address | 4.7500 | 0.9356 | **3.8144** | Number of overlapping address tokens |
| `address_length_cand` | Quality | 38.7500 | 41.0977 | **2.3477** | Length of normalized candidate address |
| `name_length_s1` | Quality | 23.2500 | 25.4498 | **2.1998** | Length of normalized Source 1 name |
| `num_blocking_passes` | Source | 3.7500 | 1.7931 | **1.9569** | Total number of blocking passes retrieving candidate |
| `name_length_cand` | Quality | 22.2500 | 24.0002 | **1.7502** | Length of normalized candidate name |
| `address_numeric_token_overlap` | Address | 1.2500 | 0.0354 | **1.2146** | Count of overlapping numeric tokens in addresses |
| `name_token_overlap_count` | Name | 2.0000 | 0.8937 | **1.1063** | Number of overlapping informative name tokens |
| `address_token_count_s1` | Quality | 7.5000 | 8.5177 | **1.0177** | Number of tokens in Source 1 address |
| `name_prefix_similarity` | Name | 1.0000 | 0.1731 | **0.8269** | 1 if 4-character name prefixes match exactly |
| `pass3_hit` | Source | 1.0000 | 0.1731 | **0.8269** | 1 if retrieved by Pass 3 (Prefix Signature) |
| `name_first_token_match` | Name | 1.0000 | 0.1962 | **0.8038** | 1 if first informative token matches exactly |
| `cross_country_match_and_addr_match` | Cross | 0.7500 | 0.0002 | **0.7498** | 1 if country match AND address Jaccard > 0.7 |
| `name_char_4gram_jaccard` | Name | 0.8251 | 0.1616 | **0.6636** | Jaccard similarity of character 4-grams in normalized name |
| `name_char_3gram_jaccard` | Name | 0.8471 | 0.1942 | **0.6529** | Jaccard similarity of character 3-grams in normalized name |
| `address_token_containment` | Address | 0.7083 | 0.1332 | **0.5751** | Overlap count divided by min address token length |
| `name_edit_similarity` | Name | 0.9018 | 0.3646 | **0.5372** | Normalized Levenshtein edit similarity of normalized names |
| `address_char_3gram_jaccard` | Address | 0.5459 | 0.0531 | **0.4929** | Jaccard similarity of character 3-grams in address |
| `address_house_number_match` | Address | 0.5000 | 0.0076 | **0.4924** | 1 if extracted house/building number matches exactly |
| `candidate_rank_within_source` | Rank | 0.9975 | 0.5054 | **0.4921** | Normalized candidate rank (1.0 - (rank-1)/K) |
| `cross_country_match_and_name_match` | Cross | 0.5000 | 0.0119 | **0.4881** | 1 if country match AND name Jaccard > 0.7 |
| `pass5_hit` | Source | 0.7500 | 0.2690 | **0.4810** | 1 if retrieved by Pass 5 (Geo Token + Initial) |
| `address_token_jaccard` | Address | 0.5446 | 0.0671 | **0.4775** | Jaccard similarity of address tokens |
| `address_char_4gram_jaccard` | Address | 0.5059 | 0.0370 | **0.4690** | Jaccard similarity of character 4-grams in address |
| `name_seq_matcher_sim` | Name | 0.9419 | 0.4856 | **0.4562** | SequenceMatcher alignment similarity ratio of names |
| `address_street_token_agreement` | Address | 0.7500 | 0.2957 | **0.4543** | 1 if street name tokens overlap |
| `blocking_score` | Rank | 0.5829 | 0.1343 | **0.4486** | Pre-computed candidate blocking similarity score |
| `name_token_jaccard` | Name | 0.5833 | 0.2455 | **0.3378** | Jaccard similarity of informative name tokens |

---

## Major Similarity Feature Distributions

| Feature | Pos Mean | Neg Mean | Pos Median | Neg Median |
| :--- | :---: | :---: | :---: | :---: |
| `name_char_3gram_jaccard` | 0.8471 | 0.1942 | 0.8667 | 0.1667 |
| `name_edit_similarity` | 0.9018 | 0.3646 | 0.9286 | 0.3421 |
| `address_char_3gram_jaccard` | 0.5459 | 0.0531 | 0.7072 | 0.0370 |
| `address_token_jaccard` | 0.5446 | 0.0671 | 0.7143 | 0.0526 |
| `name_token_jaccard` | 0.5833 | 0.2455 | 0.5417 | 0.2500 |
| `cross_exact_name_but_addr_low` | 0.0000 | 0.0083 | 0.0000 | 0.0000 |
| `country_exact_match` | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

---

## Feature Schema & Recommendations
- **Retained Features (61)**: Recommended for downstream LightGBM / XGBoost classification in Step 5.
- **Removed Features (11)**: Zero/near-zero variance features removed.

*Generated automatically by `src/run_feature_benchmark.py`.*
