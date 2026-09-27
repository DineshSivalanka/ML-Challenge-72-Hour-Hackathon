# Amazon ML Challenge 2026 — Step 01: Dataset Inspection Report

**Date:** September 26, 2026  
**Problem:** Business Entity Resolution (Multi-Source Entity Matching)  
**Objective:** Inspect project layout, dataset dimensions, file formats, columns, data types, missing values, ground truth distributions, and competition requirements.

---

## 1. Directory Structure

The workspace layout and file structure is confirmed as follows:

```
d:\dinesh\AMAZON\AmazonMLChallenge2026\
├── project_notes/
│   └── STEP_01_DATASET_INSPECTION.md
└── student_resource/
    ├── Documentation_template.md
    ├── README.md
    ├── dataset/
    │   ├── train/
    │   │   ├── train_ground_truth.tsv
    │   │   ├── train_source1.tsv
    │   │   ├── train_source2.tsv
    │   │   └── train_source3.tsv
    │   └── test/
    │       ├── test_source1.tsv
    │       ├── test_source2.tsv
    │       └── test_source3.tsv
    └── utils/
        └── validate_submission.py
```

*Note: All expected challenge files are present. No missing files were detected.*

---

## 2. Dataset Files Summary & Statistics

All data files use **Tab-Separated Values (`.tsv`)** format.

| Dataset Split | File Name | File Size | Row Count (excl. Header) | Columns | Missing Values |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Train** | `train_source1.tsv` | 200.34 MB (210,069,713 B) | 2,206,821 | `entity_id`, `business_name`, `business_address`, `country` | 0 |
| **Train** | `train_source2.tsv` | 466.63 MB (489,301,488 B) | 5,034,616 | `entity_id`, `business_name`, `business_address`, `country` | `business_address`: 168,967 (3.36%) |
| **Train** | `train_source3.tsv` | 480.37 MB (503,705,637 B) | 5,285,603 | `entity_id`, `business_name`, `business_address`, `country` | `business_address`: 175,916 (3.33%) |
| **Train** | `train_ground_truth.tsv` | 121.13 MB (127,015,583 B) | 2,206,821 | `source1_entity_id`, `matched_entity_ids` | `matched_entity_ids`: 123,247 (5.58% singletons) |
| **Test** | `test_source1.tsv` | 166.91 MB (175,022,086 B) | 1,732,544 | `entity_id`, `business_name`, `business_address`, `country` | 0 |
| **Test** | `test_source2.tsv` | 485.86 MB (509,456,422 B) | 4,887,273 | `entity_id`, `business_name`, `business_address`, `country` | `business_address`: 129,408 (2.65%) |
| **Test** | `test_source3.tsv` | 482.56 MB (506,002,772 B) | 5,082,316 | `entity_id`, `business_name`, `business_address`, `country` | `business_address`: 136,098 (2.68%) |

**Total Records Across All Sources:**
- **Training Set:** 12,527,040 source records + 2,206,821 ground truth mappings
- **Test Set:** 11,702,133 source records
- **Total Workspace Data:** ~2.43 GB

---

## 3. Detailed File Inspection & Sample Rows

### 3.1 `train_source1.tsv`
- **Columns & Types:** `entity_id` (str), `business_name` (str), `business_address` (str), `country` (str)
- **Countries:** US (1,323,633 / 60.0%), India (883,188 / 40.0%)
- **Missing Values:** None (100% complete)
- **First 5 Rows:**
  1. `['S1-925783039', "Orelee's Barbershop", '1795 Westchester Drive, High Point, NC', 'US']`
  2. `['S1-773889195', 'Prime Money', '17560 Ellis Road, Tahlequah, OK', 'US']`
  3. `['S1-377745466', 'B+ Retail Inc', '1712 Montebello Avenue, Phoenix, AZ', 'US']`
  4. `['S1-133037285', 'Christ Chapel', '2100 Cameron Drive, Unit APARTMENT G, Dundalk, MD', 'US']`
  5. `['S1-755362802', 'Prabhav Business Center', '797, Lake Town Block A, Kolkata, Howrah, West Bengal', 'India']`

### 3.2 `train_source2.tsv`
- **Columns & Types:** `entity_id` (str), `business_name` (str), `business_address` (str), `country` (str)
- **Countries:** US (3,016,817 / 59.9%), India (2,017,799 / 40.1%)
- **Missing Values:** `business_address` missing in 168,967 rows (3.36%)
- **First 5 Rows:**
  1. `['S2-166376419', 'राम मार्केटिंग प्राइवेट लिमिटेड', 'KH NO. -570/13, NEW DELHI, WEST DELHI, Delhi', 'India']`
  2. `['S2-764573417', '-- Holloway Peak Inc Seafood', '105 ELM ST, MORGANTON, NC', 'US']`
  3. `['S2-639257739', 'आदित्य प्रॉपर्टीज एलएलपी', 'G-3/571, GULMOHAR COLONY, BHOPAL, Madhya Pradesh', 'India']`
  4. `['S2-163963287', 'Summit Inc', 'GREENSBORO, NC, 19 1/2 STARDUST TRAIL', 'US']`
  5. `['S2-49942811', 'Delta Tetlecommunication Inc', '914 PIERPONT AVE, CLEVELAND, OH', 'US']`

### 3.3 `train_source3.tsv`
- **Columns & Types:** `entity_id` (str), `business_name` (str), `business_address` (str), `country` (str)
- **Countries:** US (3,170,056 / 60.0%), India (2,115,547 / 40.0%)
- **Missing Values:** `business_address` missing in 175,916 rows (3.33%)
- **First 5 Rows:**
  1. `['S3-202863386', 'wilfordhancock.com', 'Mack Rd, Haltom City, Texas', 'US']`
  2. `['S3-859268022', 'International South Consultants Private Ltd', '', 'India']`
  3. `['S3-22467283', 'LLC Moncada Léarning Center', '5780 Fawn Ct, Fort Worth, Texas', 'US']`
  4. `['S3-671162755', "Moyna's Coffee", '1 Ivanhoe Ave, PO Box 6009, Cincinnati, Ohio', 'US']`
  5. `['S3-960981775', 'Pvt. EFS Print Ventures Ltd.', 'Door No 183, 41St Cross, 22Nd Main 9Th Block Jayanagar, Bengaluru Urban, Bangalore, ಕರ್ನಾಟಕ', 'India']`

### 3.4 `train_ground_truth.tsv`
- **Columns & Types:** `source1_entity_id` (str), `matched_entity_ids` (str, comma-separated S2/S3 IDs)
- **Row Count:** 2,206,821 (exactly matches `train_source1.tsv`)
- **Structure Breakdown:**
  - **Singletons (0 matches):** 123,247 entities (5.58%)
  - **Entities with >= 1 match:** 2,083,574 entities (94.42%)
  - **Total Matched Links:** 7,638,365 pairs (3,693,619 S2 records + 3,944,746 S3 records)
  - **Match Distribution:**
    - 3 matches: 530,841 (24.05%)
    - 4 matches: 484,115 (21.94%)
    - 2 matches: 375,212 (17.00%)
    - 5 matches: 321,957 (14.59%)
    - 6 matches: 164,868 (7.47%)
    - 0 matches: 123,247 (5.58%)
    - 1 match: 119,157 (5.40%)
    - 7 matches: 63,968 (2.90%)
    - 8 matches: 18,680 (0.85%)
    - 9+ matches: 4,776 (0.22%)
- **First 5 Rows:**
  1. `['S1-965667', 'S2-681193310,S2-743505751,S3-775321672,S3-11291185,S3-860443364']`
  2. `['S1-55344266', 'S2-249013014,S2-197070651,S3-478195123,S3-384364074']`
  3. `['S1-343815751', 'S2-790675320,S2-479876582,S3-878454467']`
  4. `['S1-656753428', 'S2-153058913,S2-24659151,S3-679606215']`
  5. `['S1-102811957', 'S2-478959098,S2-553508714,S2-625774905,S3-728090388,S3-928796641,S3-449308785']`

### 3.5 `test_source1.tsv`
- **Columns & Types:** `entity_id` (str), `business_name` (str), `business_address` (str), `country` (str)
- **Row Count:** 1,732,544
- **Countries:** India: 809,986 (46.8%), US: 663,106 (38.3%), France: 259,452 (15.0%)
- **Missing Values:** None
- **First 5 Rows:**
  1. `['S1-714132312', 'Zephay Labs Inc', '2621 Cotten Road, Tyler, TX', 'US']`
  2. `['S1-106407869', 'Vision Partners Corp', 'IA, Iowa City, 1064 Newton Rd, Unit 11', 'US']`
  3. `['S1-156285671', '<< Team Ecole', '175 Boulevard du Président Franklin Roosevelt, Bordeaux, Nouvelle-Aquitaine', 'France']`
  4. `['S1-689823050', 'Red Perfect Trading', 'Mirzapur, Ews 12, Uttar Pradesh, Mirzapursadar, Awas Vikas Colony', 'India']`
  5. `['S1-921369899', 'ZNB Club SARL', 'Nouvelle-Aquitaine, La Teste-de-Buch, 5 bis Rue Pierre Dignac', 'France']`

### 3.6 `test_source2.tsv`
- **Columns & Types:** `entity_id` (str), `business_name` (str), `business_address` (str), `country` (str)
- **Row Count:** 4,887,273
- **Countries:** India: 2,312,565 (47.3%), US: 1,871,330 (38.3%), France: 703,378 (14.4%)
- **Missing Values:** `business_address` missing in 129,408 rows (2.65%)
- **First 5 Rows:**
  1. `['S2-192345572', 'Brahma Infosoft', 'COIMATORE COLONY, HUNSUR TQMYSORE DIST., Karnataka', 'India']`
  2. `['S2-566025912', 'Marina Ecole France Sarl', '63 R. DE DIEPPE, LILLE, Hauts-de-France', 'France']`
  3. `['S2-158121477', 'SCI Ptit Àmicale', '18 RUE JEN ZAY, Dunkerque, Nord', 'France']`
  4. `['S2-89663826', 'Apex Summit', '67 KENTUCKY ST, SALYERSVILLE, KY', 'US']`
  5. `['S2-884102769', 'Fresh Truist', '8264 FILLY COURT, ROANOKE COUNTY, VA', 'US']`

### 3.7 `test_source3.tsv`
- **Columns & Types:** `entity_id` (str), `business_name` (str), `business_address` (str), `country` (str)
- **Row Count:** 5,082,316
- **Countries:** India: 2,405,000 (47.3%), US: 1,945,701 (38.3%), France: 731,615 (14.4%)
- **Missing Values:** `business_address` missing in 136,098 rows (2.68%)
- **First 5 Rows:**
  1. `['S3-462677478', 'मॉडर्न फाइनेंस', 'No 10 Enkay Square, 448A, Udyog Vihar Phase V, Gurugram, Gurgaon, HR', 'India']`
  2. `['S3-374810425', 'Shri Sai Infratech Co', '3/115, East Delhi, DL', 'India']`
  3. `['S3-198586129', 'Fractales Amis Groupe S.A.S', '23 Rue Icmre, La Teste-de-buch, Gironde', 'France']`
  4. `['S3-10300249', 'Shri Supreme Consulting Private  (Limited)', 'H.no 910 A 3503, Mumbai, महाराष्ट्र', 'India']`
  5. `['S3-604980231', 'Prime Realty Ventures Public Limited', 'G.t. Karnal Road, Industrial Area, New Delhi, null, A-68, दिल्ली', 'India']`

---

## 4. Key Problem & Rule Insights from Documentation

1. **Task Definition:**
   - Source 1 is the reference dataset.
   - For every Source 1 entity in the test set (1,732,544 entities), find all matching records from Source 2 and Source 3.
   - An entity may have 0 matches (singleton), 1 match, or multiple matches across S2 and S3.

2. **Required Submission Outputs:**
   - `output/matching_results.tsv`: `source1_entity_id\tmatched_entity_ids` (scored on leaderboard).
   - `output/candidate_pairs.tsv`: `source1_entity_id\tcandidate_entity_ids` (blocking/candidate set fed into final classifier).
   - Final zip submission package includes `output/`, `code/business_entity_resolution/` (reproducible `src/`, `README.md`, `requirements.txt`), and `Documentation_template.md`.

3. **Evaluation Metric:**
   - **Macro-averaged $F_{0.5}$ score** across all Source 1 entities:
     $$F_{0.5} = \frac{1.25 \times \text{Precision} \times \text{Recall}}{0.25 \times \text{Precision} + \text{Recall}}$$
   - Precision is weighted 2× more than recall. False merges (linking two different entities) are penalised twice as severely as missed links.
   - Singletons (no true matches) score 1.0 if predicted empty, and 0.0 if any match is predicted.

4. **Critical Constraints & Strict Rules:**
   - **No external data/lookups:** Commercial APIs, Google maps, open address datasets, external databases, or internet lookup tools are strictly prohibited and result in disqualification.
   - **Model license & size:** MIT / Apache 2.0 open source, max 8 Billion parameters.
   - **Format rules:** TSV format with single tab delimiter, comma-separated entity IDs, no duplicates within an ID list, no self-referencing S1 IDs.
   - **Unseen Test Country (France):** France represents ~14.5% of the test set but 0% of the training set. Blocking and normalization pipelines must be country-agnostic or dynamically adapt to French naming conventions (SARL, SAS, SCI, École, etc.) without crashing or failing on unseen countries.
   - **Multilingual / Multilingual Scripts:** Devanagari (Hindi/Marathi), Kannada, and French accents (é, à, etc.) are present in the dataset names and addresses. UTF-8 handling and multilingual tokenization are essential.
