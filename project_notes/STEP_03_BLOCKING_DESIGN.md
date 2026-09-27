# STEP 03: Candidate Generation & Blocking Pipeline Design

## Executive Summary
This document describes the high-recall, scalable Candidate Generation (Blocking) architecture for the **Amazon ML Challenge 2026 — Business Entity Resolution** project.
Given the massive scale of the dataset (over 12 million total records across Source 1, Source 2, and Source 3), performing a quadratic comparison ($O(N_1 \times (N_2 + N_3))$) is computationally impossible ($2.2\text{M} \times 10.3\text{M} \approx 2.27 \times 10^{13}$ pairs).

Our candidate blocking engine uses a **multi-pass, country-partitioned inverted indexing strategy** with pre-compiled single-pass regex normalization and lightweight entity tuples. It achieves a **99.98% search space reduction** while recovering **89.09% of true target matches**.

---

## 1. System Architecture

```mermaid
flowchart TD
    S1[Query S1 Entity Record] --> CP[Country Partitioning]
    
    subgraph Blocking Passes (OR-Union)
        CP --> P1[Pass 1: Exact Normalized Name]
        CP --> P2[Pass 2: Informative Name Tokens]
        CP --> P3[Pass 3: Name Prefix Signature (4-char)]
        CP --> P4[Pass 4: Character 3-Gram Overlap]
        CP --> P5[Pass 5: Geo Token + Name Initial]
    end
    
    P1 --> Union[Union Candidates (S2 & S3)]
    P2 --> Union
    P3 --> Union
    P4 --> Union
    P5 --> Union
    
    Union --> Dedup[Deduplicate Candidate IDs]
    Dedup --> Scoring[Lightweight Candidate Ranking / Budget Cap]
    Scoring --> Final[Final Candidate Pairs (Top-100 Cap per source)]
```

---

## 2. Normalization Rules

All text fields (`business_name`, `business_address`, `country`) pass through a unified, country-agnostic normalization pipeline in `src/normalization.py`:

1. **Unicode NFKD Normalization**: Standardizes accents, diacritics, and special characters across US, India, and France (e.g. `Établissements` $\rightarrow$ `etablissements`).
2. **Case & Whitespace Normalization**: Converts text to lowercase, collapses multiple spaces, and strips trailing punctuation.
3. **Ampersand & Domain Handling**: Replaces `&` with ` and `, strips URL schemes (`http://`, `www.`), and removes top-level domains (`.com`, `.in`, `.fr`, `.co`, `.io`).
4. **Legal Suffix Canonicalization & Removal**:
   - Single-pass pre-compiled unified regex mapping (`LEGAL_PATTERN`): `pvt ltd` $\rightarrow$ `private limited`, `inc.` $\rightarrow$ `incorporated`, `llc` $\rightarrow$ `llc`, `sarl` $\rightarrow$ `sarl`, `sas` $\rightarrow$ `sas`.
   - Filters generic legal stopwords (`inc`, `corp`, `ltd`, `pvt`, `llc`, `sarl`, `sas`, `sci`, `dr`, `the`, `and`) when extracting **informative name tokens**.
5. **Address Standardizer**:
   - Single-pass pre-compiled unified regex mapping (`ADDRESS_PATTERN`): `st` $\rightarrow$ `street`, `rd` $\rightarrow$ `road`, `ave` $\rightarrow$ `avenue`, `blvd` $\rightarrow$ `boulevard`, `r.` / `rue` $\rightarrow$ `rue`, `bd` $\rightarrow$ `boulevard`.
   - Normalizes leading zeroes in door/street/plot numbers (`04334` $\rightarrow$ `4334`).

---

## 3. Multi-Pass Blocking Passes

The candidate retrieval engine (`src/blocking.py`) partitions inverted indices by normalized country (`US`, `INDIA`, `FRANCE`) and executes 5 union passes:

| Pass | Blocking Key Strategy | Target Noise Addressed | Rationale |
| :--- | :--- | :--- | :--- |
| **Pass 1: Exact Name** | Full normalized name `n_norm` | Identical business names across sources | Instant lookup for clean matches |
| **Pass 2: Name Tokens** | Significant tokens ($\ge 3$ chars, non-stopwords) | Word reordering, missing middle words | Handles token order variations (e.g., *Spellbound Traders* vs *Traders Spellbound*) |
| **Pass 3: Name Prefix** | First 4 alphanumeric characters | Suffix modifications, trailing noise | Captures root brand name regardless of suffix changes |
| **Pass 4: Char 3-Grams** | Token-level character 3-gram multi-gram voting ($\ge 2$ matching grams) | Typos, OCR errors, minor misspellings | Recovers noisy names (e.g., *App1eton* vs *Appleton*, *Pcoduts* vs *Products*) |
| **Pass 5: Geo + Initial** | Address token (ZIP/city/street $\ge 4$ chars) + Name initial | Generic brand names with shared location | Prevents false candidate drop for entities with common names at specific addresses |

---

## 4. High-Frequency Key Pruning & Candidate Budget

- **Frequency Thresholding**: Inverted posting lists exceeding `max_token_df = 5000` (or `max_3gram_df = 2000`) are pruned to prevent candidate explosions caused by high-frequency terms.
- **Deduplication**: Candidates retrieved across multiple passes are deduplicated by entity ID.
- **Candidate Ranking & Cap**:
  When retrieved candidates exceed the requested budget cap (default `top 100` per source), a lightweight similarity score is computed using pre-split token sets:
  $$\text{Score} = 0.55 \times \text{Jaccard}_{\text{name}} + 0.35 \times \text{Jaccard}_{\text{address}} + 0.10 \times \mathbb{I}(\text{Exact Name Match})$$
  If address is missing, it falls back to:
  $$\text{Score} = 0.85 \times \text{Jaccard}_{\text{name}} + 0.15 \times \mathbb{I}(\text{Exact Name Match})$$
  The top candidates by score are retained.

---

## 5. Validation Methodology & Empirical Benchmark Results

### Benchmark Setup
- **Validation Sample**: 10,000 S1 records randomly sampled from `train_source1.tsv` (seed 42), comprising 9,000 entities with true matches and 1,000 singletons.
- **Search Space**: 1,029,657 total target records indexed (1,000,000 background distractors across S2 and S3 + 100% of true target matches for the 10k query sample).
- **Ground Truth**: Evaluated against `train_ground_truth.tsv`.

### Measured Benchmark Results
*(Generated by `src/run_blocking_benchmark.py` on 2026-09-26)*

```
======================================================================
BLOCKING BENCHMARK RESULTS
======================================================================
Benchmark Mode            : REPRESENTATIVE BENCHMARK (1,000,000 distractor target space + 100% true target coverage)
S1 Validation Sample Size : 10,000
Target Search Space (S2+S3): 1,029,657
Candidate Cap Per Source   : 100
----------------------------------------------------------------------
OVERALL BLOCKING RECALL    : 89.086%
  - Source 2 Recall        : 88.060%
  - Source 3 Recall        : 90.055%
----------------------------------------------------------------------
CANDIDATE PAIR COUNT STATS:
  - Average Candidates/S1  : 199.91
  - Median Candidates/S1   : 200.0
  - P90 Candidates/S1      : 200.0
  - P95 Candidates/S1      : 200.0
  - P99 Candidates/S1      : 200.0
  - Max Candidates/S1      : 200
  - Singleton Avg Cands    : 200.0
----------------------------------------------------------------------
REDUCTION RATIO            : 99.980585%
Query Throughput           : 17.49 QPS
======================================================================
```

---

## 6. Known Weaknesses & Mitigations

1. **Missing Address Signal (3.3%+)**:
   *Weakness*: Geo-initial pass cannot fire when address is empty.
   *Mitigation*: Passes 1–4 operate purely on business name, ensuring high overall recall even when address is missing.

2. **Generic Business Names & Budget Cap**:
   *Weakness*: Highly generic names generate large candidate pools, causing some true matches to fall outside the top-100 cap per source.
   *Mitigation*: Increasing the candidate cap per source (e.g. to 150 or 200) or applying a candidate score threshold will recover more true matches.

3. **Zero-Shot Test Set (France)**:
   *Weakness*: Ground truth contains only US and India. France appears only in Test.
   *Mitigation*: Normalization and blocking keys include French corporate forms (`sarl`, `sas`, `sci`) and French address tokens (`rue`, `boulevard`, `allee`) natively without hardcoded country filters.

---

## 7. Next Recommended Steps
1. Proceed to **Step 4: Feature Engineering** over candidate pairs.
2. Construct pairwise features (name token similarity, string edit distance, TF-IDF cosine, address component overlap, geographical code agreement).
3. Train a precision-heavy classification model (LightGBM / XGBoost) optimized for $F_{0.5}$.
