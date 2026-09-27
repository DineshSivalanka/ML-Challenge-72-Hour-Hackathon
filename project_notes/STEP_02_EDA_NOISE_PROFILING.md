# Amazon ML Challenge 2026 — Step 02: Exploratory Data Analysis & Noise Profiling Report

**Date:** September 26, 2026  
**Problem:** Multi-Source Business Entity Resolution  
**Objective:** Profile noise characteristics, evaluate ground truth link topology, compare true vs false match feature distributions, identify dangerous collision modes, test normalization transformations, and derive data-grounded candidate blocking strategies.

---

## 1. Basic Dataset Profiles & Text Length Distributions

Streaming analysis across all training files (2206821 Source 1, 5034616 Source 2, 5285603 Source 3, and 2206821 Ground Truth records) produced the following comprehensive profile:

| Metric | `train_source1.tsv` | `train_source2.tsv` | `train_source3.tsv` | `train_ground_truth.tsv` |
| :--- | :--- | :--- | :--- | :--- |
| **Total Rows** | 2,206,821 | 5,034,616 | 5,285,603 | 2,206,821 |
| **Unique `entity_id`** | 2,206,821 | 5,034,616 | 5,285,603 | 2,206,821 |
| **Duplicate `entity_id`** | 0 | 0 | 0 | 0 |
| **Missing Values** | 0 (0.00%) | `business_address`: 168,967 (3.36%) | `business_address`: 175,916 (3.33%) | `matched_entity_ids`: 123,247 (5.58%) |
| **Whitespace-only Fields**| 0 | 0 | 0 | 0 |
| **Country Breakdown** | US: 1,323,633 (60.0%)<br>India: 883,188 (40.0%) | US: 3,016,817 (59.9%)<br>India: 2,017,799 (40.1%) | US: 3,170,056 (60.0%)<br>India: 2,115,547 (40.0%) | N/A |

### Text Length Percentile Statistics (Characters)

Exact percentile statistics calculated via length frequency histograms:

#### Business Name Length Distribution:
| File | Min | 25th % | Median (50th %) | Mean | 75th % | 95th % | 99th % | Max |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `train_source1.tsv` | 3 | 18 | 24 | 24.03 | 30 | 37 | 42 | 105 |
| `train_source2.tsv` | 2 | 19 | 25 | 25.10 | 31 | 40 | 48 | 104 |
| `train_source3.tsv` | 2 | 18 | 25 | 25.20 | 31 | 42 | 50 | 123 |

#### Business Address Length Distribution:
| File | Min | 25th % | Median (50th %) | Mean | 75th % | 95th % | 99th % | Max |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `train_source1.tsv` | 11 | 33 | 41 | 52.07 | 70 | 103 | 124 | 256 |
| `train_source2.tsv` | 0 | 30 | 37 | 46.23 | 61 | 96 | 118 | 249 |
| `train_source3.tsv` | 0 | 35 | 42 | 46.71 | 54 | 91 | 115 | 240 |

*Observations:*
- Business names are compact (median 24–25 chars), while addresses are wider and more variable (median ~40 chars, 99th percentile reaching ~120 chars).
- In Source 2 and Source 3, ~3.35% of records have completely missing address strings (`len = 0`), requiring the matcher to rely primarily on robust name, country, and token signatures when address is empty.

---

## 2. Ground Truth Match Structure & Link Topology

Analysis of `train_ground_truth.tsv` (2,206,821 Source 1 entities):

- **Total Source 1 Entities:** 2,206,821
- **Singletons (0 matches):** 123,247 entities (**5.58%**)
- **Matched Source 1 Entities (≥1 match):** 2,083,574 entities (**94.42%**)
- **Total Matched Entity Links:** 7,638,365
  - **Source 2 Links:** 3,693,619
  - **Source 3 Links:** 3,944,746
  - **Average S2 matches per matched S1:** 1.773
  - **Average S3 matches per matched S1:** 1.893
  - **Overall average matches per matched S1:** 3.666

### Degree Distribution (Matches per S1 entity):
| Match Count | Number of S1 Entities | Percentage |
| :--- | :--- | :--- |
| **0 (Singletons)** | 123,247 | 5.58% |
| **1 match** | 119,157 | 5.40% |
| **2 matches** | 375,212 | 17.00% |
| **3 matches** | 530,841 | 24.05% |
| **4 matches** | 484,115 | 21.94% |
| **5 matches** | 321,957 | 14.59% |
| **6 matches** | 164,868 | 7.47% |
| **7+ matches** | 87,424 | 3.96% |

### Cross-Source Link Co-occurrence:
- **Entities with only S2 matches (0 in S3):** 143,029 (6.86% of matched S1)
- **Entities with only S3 matches (0 in S2):** 164,498 (7.89% of matched S1)
- **Entities with both S2 and S3 matches:** 1,776,047 (**85.24%** of matched S1)

*Key Finding:* A Source 1 entity can match only S2, only S3, or both. Therefore, candidate generation and matching must be performed independently against both Source 2 and Source 3.

---

## 3. True Match vs Non-Match Feature Comparison

From a reproducible random sample (`seed=42`) of 1,000 true pairs (500 S1-S2 + 500 S1-S3) and 2,000 plausible negative pairs (same country, sharing tokens/prefixes but confirmed unlinked in ground truth), the feature distributions are:

| Feature | True Matches Mean | True Matches Median | True Matches [P25, P75] | Non-Matches Mean | Non-Matches Median | Non-Matches [P25, P75] | Separating Power |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Country Match** | **1.0000** | 1.0000 | [1.0, 1.0] | 1.0000 | 1.0000 | [1.0, 1.0] | **Hard Partition** |
| **Name Exact Lower** | 0.1120 | 0.0000 | [0.0, 0.0] | 0.0000 | 0.0000 | [0.0, 0.0] | High Precision / Low Recall |
| **Name Exact Normalized**| **0.2360** | 0.0000 | [0.0, 0.0] | 0.0000 | 0.0000 | [0.0, 0.0] | High Precision / Modest Recall |
| **Name Token Jaccard** | **0.6196** | 0.6000 | [0.50, 1.00] | 0.1618 | 0.1429 | [0.125, 0.20] | **Extremely Strong** |
| **Name Edit Similarity** | **0.7079** | 0.7895 | [0.552, 0.929] | 0.3155 | 0.2973 | [0.212, 0.406] | **Extremely Strong** |
| **Name 3-Gram Jaccard** | **0.6141** | 0.6667 | [0.450, 0.800] | 0.1239 | 0.0909 | [0.041, 0.186] | **Extremely Strong** |
| **Name Length Difference**| **3.35** chars | 2 chars | [0, 4] | 6.83 chars | 6 chars | [3, 10] | Moderate |
| **Addr Exact Lower** | 0.0730 | 0.0000 | [0.0, 0.0] | 0.0000 | 0.0000 | [0.0, 0.0] | High Precision |
| **Addr Exact Normalized**| **0.1130** | 0.0000 | [0.0, 0.0] | 0.0000 | 0.0000 | [0.0, 0.0] | High Precision |
| **Addr Token Jaccard** | **0.5924** | 0.6000 | [0.429, 0.786] | 0.0151 | 0.0000 | [0.000, 0.000] | **Decisive Differentiator** |
| **Addr Edit Similarity** | **0.6338** | 0.7000 | [0.455, 0.851] | 0.2079 | 0.2136 | [0.176, 0.246] | **Decisive Differentiator** |
| **Addr 3-Gram Jaccard** | **0.6467** | 0.6829 | [0.518, 0.833] | 0.0295 | 0.0198 | [0.008, 0.040] | **Decisive Differentiator** |

*Core Insight:* While name similarity alone is moderately high for non-matches sharing common words (0.31 edit sim, 0.16 token Jaccard), **address token and 3-gram similarity drops to near 0.00 for non-matches (mean 0.015) while remaining ~0.60–0.65 for true matches**. Address agreement provides the essential precision anchor.

---

## 4. Representative Sample of True Matches (30+ Actual Pairs)

| # | Pair Type | Country | S1 Business Name | Target Business Name | S1 Business Address | Target Business Address |
|---|---|---|---|---|---|---|
| 1 | S1-S2 | US | Consolidated Commercial International Inc | Consolidated Commercial International | 4334 Delray Street, Roanoke City, VA | 04334 DELRAY STREET, ROANOKE, VA |
| 2 | S1-S2 | US | Appleton Physical Therapy Center | App1eton Physical Therapy Certrner | 23 Rooney Avenue, Appleton, MN | 23-27 ROONEY AVE, APPLETON, MN |
| 3 | S1-S2 | India | All Exports Private Limited | -- ALL EXPORTS LIMITED PRIVATE | A-606, Money Plant, Nr. Bsnl Office, Dascroi, Ahmedabad, Gujarat | A-#606, DASCROI, AHMEDABAD, Gujarat |
| 4 | S1-S2 | India | Spellbound Traders Private Limited | spellboundtraders.com | Meerut, Uttar Pradesh, 120 Kalindi Colony, Baghpat Road, Meerut | H.NO 00120 KALINDI COLONY, BAGHPAT ROAD, MEERUT, Uttar Pradesh |
| 5 | S1-S2 | US | Sinclair's Bakery | SINCLAIR'S SERVICES | 222 Moss Hill Drive, Bountiful, UT | 22 MOSS HILL DR, BOUNTIFUL, UT |
| 6 | S1-S2 | India | Smart Seven Services Private Limited | स्मार्ट सेवन सर्विसेज प्राइवेट लिमिटेड | 117, 11H Floor, Plot - 225 Jolly Maker Chamber, Nariman Point, Mumbai, Mumbai City, Maharashtra | 117, 11H FLOOR, PLOT - 225 JOLLY MAKER CHAMBER, NARIMAN POINT, MUMBAI, FORT, महाराष्ट्र |
| 7 | S1-S2 | US | Sterling Clinic | STERLING CLINIC LP | 6827 Middlefield Terrace, Fort Washington, MD | 6827 MIDDLEFIELD TER, FORT WASHINGTON, MD |
| 8 | S1-S2 | US | Smart Wellness Concepts | Smart Wellness Cóncepts | 1528 Meadowlane Drive, Lenoir, NC | 1528 MEADOWLANE DRIVE, LENOIR, NC |
| 9 | S1-S2 | India | Eta Consultants Corporation | CENTER ETA CORPORATION | A-106 Sigma 3 Greater Noida, G B Nagar, Gautam Buddha Nagar, Uttar Pradesh | A-106 SIGMA 3 GREATER NOIDA, G B NAGAR, GAUTAM BUDDHA NAGAR, Uttar Pradesh |
| 10 | S1-S2 | US | Hunger Guild | Hunger Guild Co | 3244 Boulder Creek Way, Antelope, CA | 3244 BUOLDER CREEK WAY, CA, ANETLOPE |
| 11 | S1-S2 | India | Shree Great Finance Pvt Ltd | SHREE GREAT FINANCE (PVT) | Mr1, 3Rd Floor, Jmd Empire Square, Mg Road Sector 28, Dlf Qe, Gurgaon, Haryana | *(empty address)* |
| 12 | S1-S2 | US | Stainbrook Platinum Bsp | Stainbrook Platinum Bsp LLC | 1419 Cullen Avenue, Bucyrus, OH | 01419 CULLEN AVE, BUCYRUS, OH |
| 13 | S1-S2 | India | Balaji Bright Healthcare Private Limited | बालाजी ब्राइट हेल्थकेयर प्राइवेट लिमिटेड | Office No. 304, Gautam Buddha Nagar, Plot No.5, Sector 142, Uttar Pradesh, Noida | OFFICE NO. 304, PLOT NO.5, SECTOR 142, GHAZIABD, GAUTAM BUDDHA NAGAR, Uttar Pradesh |
| 14 | S1-S2 | India | Nimbalkar Products Limited | Nimbalkar Pcoduts Limited | No 885/1123, Santhrupthi, 9Th Cross Teachers Layout, Bangalore North, Bangalore, Karnataka | *(empty address)* |
| 15 | S1-S2 | India | Ujjaita Tours Private Limited | Ujjaita Tours Limited Services | Gokul Chambers 34/1735-A3, Kannathodath Lane, Edapally, Ernakulam, Kerala | Keralam, GOKUL CHAMBERS 34/1735-A3, KANNATHODATH LANE, EDAPALLY, ERNAKULAM |
| 16 | S1-S2 | US | Christ Chapel | CHRIST CHAPEL | NC, Cary, 113 Rushingwater Drive | 113 RUSHINGWATER DR, CARY, NC |
| 17 | S1-S2 | US | Youth Chiropractic LLC | YOUTH CHIROPRACTIC | Greene, 118 Chapman Drive, NC | 00118 CHAPMAN DR, SNOW HILL, NC |
| 18 | S1-S2 | India | Excellence Entertainment Private Limited | Excellence Éntertainment-Private Limited | C-707 Satellite Township Jeedimetla, Rangareddy, Hyderabad, Telangana | #764 C-707 SATELLITE TOWNSHIP JEEDIMETLA, RANGAREDDY, తెలంగాణ |
| 19 | S1-S2 | US | 4972 Lake Avenue Realty Co | 4972 Lake Avenue Redatyl Co | 225 Tipton Street, Unit B, Covington, TN | TIPTON STREET, COVINGTOON, TN |
| 20 | S1-S2 | US | Innovative Wellness Networks LLC | LLC INNOVATIVE WELLNESS NÉTWORKS | 401 Pleasant Street, OH, Kunkle | 401 PLEASANT ST, KUNKLE, OH |
| 21 | S1-S3 | India | Leela Shipping Private Limited | Mr Leela Shipping Private Ltd | Shop No-112, Plot No-86, Thacker Tower, Sector-17, Thane, Maharashtra | MH, Thane, Plot 863 Shop No-112, Thane |
| 22 | S1-S3 | US | Gadaon | Gadano | 11585 Sonora Road, Phelan, CA | 11585 Sonora Rd, California, Phelan |
| 23 | S1-S3 | US | Midyne LLC | Midyne  LLC | 35W 345 Catalpa Avenue, Saint Charles, IL | 35W 345 Catalpa Avenue, PO Box 5667, ST Charles, Illinois |
| 24 | S1-S3 | India | Chandran Graphics Center | Chandran Graphics Center Corporation | # 138/F, Bank Officers Layout, Narayanagar 1St Stage, Doddakasandra, Bengaluru, Bangalore, Karnataka | # 138/F., Bank Officers Layout, Narayanagar 1St Stage, Doddakasandra, Ghaziabad, Bengaluru, KA |
| 25 | S1-S3 | India | Golden It Limited | गोल्डन आईटी लिमिटेड | Flat No. 2005-2006, Shivalaya Tower, Thakur Complex 90Dp Road Near Asha Nagar, Kandivali East, Mumbai City, Maharashtra | Flat No. 2005-2006, Shivalaya Tower, Thakur Complex 90Dp Road Near Asha Nagar, Mumbai City, Kandivali East, MH |
| 26 | S1-S3 | India | Maa Food Private Limited | PRIVATE MAA FOOD LIMITED | 25, Ram Vihar I.P. Extn-Ii, New Delhi, East Delhi, Delhi | ##25, East, DL |
| 27 | S1-S3 | US | Capital Council Inc | capital council inc - 1850107492 | 3040 Sawyer, Mesa, AZ | 3040 Sawyer, MESA, Arizona |
| 28 | S1-S3 | US | Bautista Vanguard Manufacturing | Bautista Vanguard Manufacrfuring | 6813 Clear Springs Parkway, Garland, TX | 681 Clear Springs Pkwy, Garland, Texas |
| 29 | S1-S3 | India | Red Food Private Limited | ರೆಡ್ ಫುಡ್ ಪ್ರೈವೇಟ್ ಲಿಮಿಟೆಡ್ | D No 1-1-93, F (33), Apartment No 704, The Mirage, Kadiyalli Ward, Shivalli Village, Udupi, Karnataka | #1-1-93, Udupi, KA |
| 30 | S1-S3 | US | Midwest Empire Group | Empiremidwest.Com | 9004 Ardmore Road, Upper Marlboro, MD | Upper Marlboro, 9004 Ardmore Road, Maryland |
| 31 | S1-S3 | US | Dermatology Group | Dermabotgilogy  Group | 1903 Lincoln Road, Unit 201, Washington, DC | #1903 Lincoln Road, # 201, Washington, District of Columbia |
| 32 | S1-S3 | India | Anmol Forex Private Limited | Smt Anmol Private Limited (Services) | 14/1, Vakratunda Apt, Shinde Nagar, Haveli, Pune, Maharashtra | G-14/1, Vakratunda Apt, Shinde Nagar, Pune, Haveli, MH |
| 33 | S1-S3 | India | Dream Technology Private Limited | Shri Dream-Technology Private Limited | 310 Western Kutcheryroad Meerut, Uttar Pradesh, Meerut, Uttar Pradesh | 310 Western Kutcheryroad Meerut, Uttar Pradesh, Meerut, UP |
| 34 | S1-S3 | India | Cpr Techno Corp | Cpr Corp Center | P.No:23, 3Rd Street Seevaram, Perungudi, Chennai, Kancheepuram, Tamil Nadu | P.no:23, TN, 3Rd Street Seevaram, Perungudi, Kancheepuram, Chennai |
| 35 | S1-S3 | US | Golden Diner LP | goldendiner.com | 764 Locust Avenue, Unit Apt F1, Fayetteville, AR | Locust Avenue, Fayetteville, Arkansas |

---

## 5. Catalog of Verified Noise Patterns

Concrete noise manifestations observed in the challenge dataset:

1. **Legal Suffix Inconsistencies:**
   - `Private Limited` <-> `(PVT)` <-> `Private Ltd` <-> `Limited Private`
   - `Inc` <-> `Incorporated` <-> `Corp` <-> `Corporation` <-> `LP` <-> `LLC`
2. **Script Transliteration & Multilingual Text:**
   - Devanagari (Hindi/Marathi): `Smart Seven Services Private Limited` <-> `स्मार्ट सेवन सर्विसेज प्राइवेट लिमिटेड`
   - Kannada: `Red Food Private Limited` <-> `ರೆಡ್ ಫುಡ್ ಪ್ರೈವೇಟ್ ಲಿಮಿಟೆಡ್`
   - Telugu script in address: `Telangana` <-> `తెలంగాಣ`
   - French accents in Test (e.g. `École`, `SARL`, `Société`, `Précision`, `Bordeaux`)
3. **Punctuation & Noise Affixes:**
   - `-- ALL EXPORTS LIMITED PRIVATE` (leading dashes)
   - `capital council inc - 1850107492` (trailing system IDs)
   - `# 138/F.`, `A-#606`, `##25`, `Door No.XI/575`, `P.No:23`, `H.NO 00120`
4. **OCR & Typing Transpositions (Typos):**
   - Digit-letter swap: `Appleton Physical Therapy Center` <-> `App1eton Physical Therapy Certrner` (`1` instead of `l`, `certrner` for `center`)
   - Internal typo: `Nimbalkar Products Limited` <-> `Nimbalkar Pcoduts Limited`
   - Scrambled chars: `Dermatology Group` <-> `Dermabotgilogy Group`
   - Suffix typo: `Manufacturing` <-> `Manufacrfuring`
5. **URL & Domain Substitution:**
   - `Spellbound Traders Private Limited` <-> `spellboundtraders.com`
   - `Midwest Empire Group` <-> `Empiremidwest.Com`
   - `Golden Diner LP` <-> `goldendiner.com`
6. **Honorific & Contextual Prefixes/Modifiers (India):**
   - Indian honorifics: `Mr`, `Shri`, `Smt` (`Leela Shipping Private Limited` <-> `Mr Leela Shipping Private Ltd`, `Dream Technology Private Limited` <-> `Shri Dream-Technology Private Limited`)
   - Industry modifiers: `Center`, `Services`, `Partners`, `Enterprises` appended or substituted
7. **Address Terminology & State Abbreviations:**
   - `Street` <-> `ST`, `Drive` <-> `DR`, `Road` <-> `RD`, `Avenue` <-> `AVE`, `Parkway` <-> `Pkwy`, `Terrace` <-> `TER`
   - State abbreviations: `CA` <-> `California`, `TX` <-> `Texas`, `WI` <-> `Wisconsin`, `NC` <-> `North Carolina`, `MH` <-> `Maharashtra`, `KA` <-> `Karnataka`, `UP` <-> `Uttar Pradesh`, `DL` <-> `Delhi`, `TN` <-> `Tamil Nadu`
8. **Leading Zero Number Padding:**
   - `4334 Delray Street` <-> `04334 DELRAY STREET`
   - `118 Chapman Drive` <-> `00118 CHAPMAN DR`
   - `120 Kalindi Colony` <-> `H.NO 00120 KALINDI COLONY`
9. **Address Component Reordering:**
   - `Street, City, State` vs `State, City, Street` (`NC, Cary, 113 Rushingwater Drive` <-> `113 RUSHINGWATER DR, CARY, NC`)

---

## 6. Country-Specific Profiling & France Generalization

| Metric | United States (US) | India |
| :--- | :--- | :--- |
| **Sampled True Pairs** | 610 | 390 |
| **Exact Country Match** | **100.0%** | **100.0%** |
| **Exact Raw Name Match** | 15.4% | 4.6% |
| **Exact Normalized Name Match** | **28.36%** | **16.15%** |
| **Exact Normalized Address Match**| **13.44%** | **7.95%** |
| **Mean Name Edit Similarity** | **0.7727** | **0.6064** |
| **Mean Name Token Jaccard** | **0.6960** | **0.4999** |
| **Mean Address Edit Similarity** | **0.6328** | **0.6355** |
| **Mean Address Token Jaccard** | **0.5546** | **0.6515** |

### Insights for France (Unseen Country in Test Set ~14.5%):
- In the training data, **0 cross-country matches exist** (100% of matches stay strictly within the same country). Country is a hard blocking constraint.
- India exhibits higher noise and lower exact matching due to multilingual scripts (Devanagari, Kannada, Telugu), honorific prefixes, and non-standard address conventions.
- France introduces unique legal entity suffixes (`SARL`, `SAS`, `SCI`, `EURL`, `SA`, `SASU`) and accented French characters (`é`, `è`, `ê`, `à`, `ç`, `î`, `ô`, `ù`).
- **Critical Architectural Rule:** Normalization, tokenization, and character n-gram extraction must use **Unicode NFKD normalization and dynamic token stripping**, ensuring French records receive clean phonetic and token representations without hardcoded country-specific English assumptions.

---

## 7. Dangerous Collisions (Why Name-Only Matching Fails)

In entity resolution, similar-sounding or generic corporate names often belong to entirely distinct business establishments. Under the precision-weighted $F_{0.5}$ metric (which penalizes false merges 2× more heavily than missed matches), high-confidence false positives are fatal.

### Concrete Non-Match Collision Examples Identified:

| Collision Type | Country | S1 Business Name | Candidate Business Name | S1 Address | Candidate Address | Name Edit Sim | Address Jaccard | Ground Truth Status |
|---|---|---|---|---|---|---|---|---|
| **S1-S2 Collision** | India | **Maa Healthcare Private Limited** | **Maa Healthcare Prívate Limited** | Sn. 51/1, Bhagu Nagar Soc, Surat, Gujarat | Door No.XI/575, O.M.Road, Perumbavoor, Kerala | **0.9667** | **0.0370** | **FALSE MATCH** (Different companies) |
| **S1-S3 Collision** | India | **Southern Constructions Private Limited** | **SOUTHERN FOUNDATION PRIVATE LIMITED** | Technopark Campus, Trivandrum, Kerala | Karamadai Road, Mettupalayam, Coimbatore, Tamil Nadu | **0.7895** | **0.0000** | **FALSE MATCH** |
| **S1-S3 Collision** | India | **Patna Foundation Private Limited** | **SOUTHERN FOUNDATION PRIVATE LIMITED** | Kidwaipuri, Patna, Bihar | Karamadai Road, Coimbatore, Tamil Nadu | **0.8000** | **0.0000** | **FALSE MATCH** |

*Takeaway:* Relying on name similarity alone without address or city/state validation causes catastrophic false positives on common corporate prefixes (e.g., *Maa*, *Southern*, *Sai*, *Apex*, *Metro*). Address token agreement is essential for precision filtering.

---

## 8. Normalization Experiments

A benchmark normalization function was tested on the sampled true pairs:

```python
# Tested operations:
# 1. Unicode NFKD normalization & lowercase
# 2. Ampersand expansion (& -> and)
# 3. Canonical legal suffix mapping (pvt ltd -> private limited, inc -> incorporated, etc.)
# 4. Standard address token expansion (st -> street, rd -> road, dr -> drive, etc.)
# 5. Punctuation removal and whitespace collapsing
```

### Exact Match Rate Improvements on True Pairs:
- **Business Name Exact Match:**
  - Before Normalization: **11.20%**
  - After Normalization: **23.60%** (**+110.7% relative improvement**)
- **Business Address Exact Match:**
  - Before Normalization: **7.30%**
  - After Normalization: **11.30%** (**+54.8% relative improvement**)

### Examples Made Identical by Normalization:
- `Midyne LLC` <-> `Midyne  LLC` -> `midyne llc`
- `Sterling Oil LLC` <-> `Sterling  Oil LLC` -> `sterling oil llc`
- `Youth Chiropractic LLC` <-> `YOUTH CHIROPRACTIC` -> `youth chiropractic`

---

## 9. Blocking Strategy Evaluation

Candidate generation (blocking) reduces the quadratic comparison space ($1.73\text{M} \times 4.88\text{M} \approx 8.4 \times 10^{12}$ pairs) to a high-recall, manageable candidate set.

| Blocking Idea | Why It May Work | Potential False Negative Risk (Recall Drop) | Potential Candidate Explosion Risk | Feasibility Rating |
| :--- | :--- | :--- | :--- | :--- |
| **1. Strict Country Partition** | Ground truth confirms 100% of matches are strictly within the same country. | Near 0% risk. | High candidate size if used alone, but cuts search space by ~60%. | **Mandatory Step 0** |
| **2. Normalized Name Token Index (Inverted Index)** | True matches share at least 1 significant non-generic name token in >95% of cases. | Misses extreme typos / OCR scrambles across entire words or pure domain name matches. | Low-to-medium if common stop words (`inc`, `pvt`, `ltd`, `private`, `limited`, `services`, `center`) are pruned. | **Highly Recommended** |
| **3. Character 3-Gram / Prefix Blocking (MinHash / Prefix Index)** | Catches typos (e.g. `App1eton` vs `Appleton`, `Pcoduts` vs `Products`). | Misses word-order inversions or domain name substitutions if prefix is too long. | High if n-gram size is too small; optimal with 3–4 char prefixes/signatures. | **Recommended Secondary Key** |
| **4. Country + City/State/Postal Token Blocking** | Resolves name variations within the exact geographic zone. | Misses records with missing address (3.35% of S2/S3) or missing state/PIN. | Very safe within small cities/towns; large candidate list in metros. | **Recommended Multi-pass Key** |
| **5. Multi-Pass Disjunctive Union Blocking** | Unions candidates from `(Name Token)`, `(Name 3-gram Signature)`, and `(Country + Strict Geo Token)`. | Minimizes false negatives; maximizes recall ceiling (>98%). | Controlled by top-k candidate budget per S1 entity (e.g., max 50 candidates per S1). | **Optimal Architecture** |

---

## 10. Memory & Computational Performance Profile

- **Dataset Scale:**
  - Training dataset: 12.5M rows (~1.27 GB on disk, ~4.5 GB uncompressed text).
  - Test dataset: 11.7M rows (~1.17 GB on disk, ~4.2 GB uncompressed text).
- **RAM Considerations:**
  - Loading all 7 TSV files simultaneously into Pandas would require >16–20 GB of RAM and cause Out-Of-Memory (OOM) failures or severe swapping on standard machines.
- **Safe Engineering Practices:**
  - **Single Source Inverted Indexing:** Build an inverted index on Source 2 and Source 3 separately using memory-compact dictionaries mapping integer token IDs to entity row indices or IDs.
  - **Country Chunking:** Process one country at a time (`US`, `India`, and in test `France`). Country splitting divides the memory and candidate search space into independent chunks.
  - **Streaming Querying:** Stream Source 1 records in batches (e.g., 50,000 records at a time), generate blocking candidates from the pre-built S2/S3 inverted index, and immediately score or dump candidates to disk.
  - **Multiprocessing:** Parallelize candidate generation and feature extraction across CPU cores using Python `multiprocessing.Pool` on independent chunks.

---

## 11. Concrete Recommendation for Step 3

Based on the empirical findings from Step 2:

1. **Step 3 Priority:** **Design and Implement Candidate Generation (Blocking Pipeline)**.
2. **Architecture:**
   - Implement multi-pass disjunctive blocking:
     - Pass A: Country + Significant Name Tokens (excluding generic corporate stopwords).
     - Pass B: Country + Name Character 3-gram Prefix Signatures (handling typos and OCR noise).
     - Pass C: Country + Clean Geographic / Address Tokens (handling name variations at the same location).
   - Evaluate candidate generation recall and reduction ratio on a held-out validation split from the training ground truth.
   - Enforce a maximum candidate cap (e.g., Top-30 to Top-50 candidates per Source 1 entity) to guarantee fast downstream inference while preserving >97% recall ceiling.
