"""Pairwise feature engineering module for Business Entity Resolution.

Computes 72 high-precision numerical features for (Source 1, Candidate Source 2 / Source 3) entity pairs.
Optimized for multi-million candidate pair evaluation with zero NaN/Inf leakage.
"""

import re
import difflib
import numpy as np
from src.normalization import (
    normalize_country,
    normalize_business_name,
    normalize_business_address,
    extract_tokens,
    extract_informative_name_tokens,
    extract_char_ngrams,
    extract_prefix_signature,
    LEGAL_STOPWORDS,
)

# Regex helpers for postal code and house number extraction
POSTAL_CODE_RE = re.compile(r"\b\d{5,6}\b")
HOUSE_NUM_RE = re.compile(r"\b(?:h\.?no\.?|d\.?no\.?|apt\.?|ste\.?|unit|plot)?\s*(\d+[a-z]?)\b", re.IGNORECASE)
DOMAIN_RE = re.compile(r"\b(?:https?://|www\.|[a-z0-9_-]+\.(?:com|org|net|in|fr|co|io))\b", re.IGNORECASE)


def fast_levenshtein_distance(s1: str, s2: str) -> int:
    """Fast dynamic programming Levenshtein distance."""
    if s1 == s2:
        return 0
    len1, len2 = len(s1), len(s2)
    if len1 == 0:
        return len2
    if len2 == 0:
        return len1
    if len1 > len2:
        s1, s2 = s2, s1
        len1, len2 = len2, len1
    row = list(range(len1 + 1))
    for i, c2 in enumerate(s2):
        new_row = [i + 1] * (len1 + 1)
        for j, c1 in enumerate(s1):
            cost = 0 if c1 == c2 else 1
            new_row[j + 1] = min(row[j + 1] + 1, new_row[j] + 1, row[j] + cost)
        row = new_row
    return row[len1]


def fast_edit_similarity(s1: str, s2: str) -> float:
    """Normalized edit similarity in range [0.0, 1.0]."""
    if not s1 and not s2:
        return 1.0
    if not s1 or not s2:
        return 0.0
    max_len = max(len(s1), len(s2))
    if max_len == 0:
        return 1.0
    if abs(len(s1) - len(s2)) / max_len > 0.8:
        return 0.0
    dist = fast_levenshtein_distance(s1, s2)
    return max(0.0, float(1.0 - (dist / max_len)))


class PrecomputedEntityAttributes:
    """Container holding precomputed entity attributes to avoid redundant feature calculation."""

    __slots__ = (
        "raw_name", "raw_addr", "country",
        "norm_name", "norm_addr",
        "all_name_toks_list", "all_name_toks_set",
        "inf_name_toks_list", "inf_name_toks_set",
        "addr_toks_list", "addr_toks_set",
        "name_3grams", "name_4grams",
        "addr_3grams", "addr_4grams",
        "prefix_4", "prefix_1",
        "postal_code", "house_number",
        "first_inf_tok", "stripped_name",
        "has_digits_name", "has_digits_addr",
        "is_domain_like", "is_missing_addr"
    )

    def __init__(self, raw_name: str, raw_addr: str, raw_country: str):
        self.raw_name = raw_name or ""
        self.raw_addr = raw_addr or ""
        self.country = normalize_country(raw_country)
        self.norm_name = normalize_business_name(raw_name)
        self.norm_addr = normalize_business_address(raw_addr)
        
        self.all_name_toks_list = extract_tokens(self.norm_name)
        self.all_name_toks_set = set(self.all_name_toks_list)
        
        self.inf_name_toks_list = extract_informative_name_tokens(self.norm_name)
        self.inf_name_toks_set = set(self.inf_name_toks_list)
        
        self.addr_toks_list = extract_tokens(self.norm_addr)
        self.addr_toks_set = set(self.addr_toks_list)
        
        self.name_3grams = set(extract_char_ngrams(self.norm_name, 3))
        self.name_4grams = set(extract_char_ngrams(self.norm_name, 4))
        self.addr_3grams = set(extract_char_ngrams(self.norm_addr, 3))
        self.addr_4grams = set(extract_char_ngrams(self.norm_addr, 4))
        
        self.prefix_4 = extract_prefix_signature(self.norm_name, length=4)
        self.prefix_1 = extract_prefix_signature(self.norm_name, length=1)
        
        # Extracted postal code & house number
        post_match = POSTAL_CODE_RE.search(self.raw_addr)
        self.postal_code = post_match.group(0) if post_match else ""
        
        house_match = HOUSE_NUM_RE.search(self.norm_addr)
        self.house_number = house_match.group(1) if house_match else ""
        
        self.first_inf_tok = self.inf_name_toks_list[0] if self.inf_name_toks_list else ""
        
        # Legal suffix stripped name
        non_legal = [t for t in self.all_name_toks_list if t not in LEGAL_STOPWORDS]
        self.stripped_name = " ".join(non_legal) if non_legal else self.norm_name
        
        self.has_digits_name = float(any(c.isdigit() for c in self.norm_name))
        self.has_digits_addr = float(any(c.isdigit() for c in self.norm_addr))
        self.is_domain_like = float(bool(DOMAIN_RE.search(self.raw_name)))
        self.is_missing_addr = float(not self.norm_addr or self.norm_addr == "unknown")


# List of feature metadata definitions (Name, Group, Description)
FEATURE_DEFINITIONS = [
    # A. Country Features (3)
    ("country_exact_match", "Country", "1 if both entities have identical known country codes"),
    ("country_missing_either", "Country", "1 if either entity country is UNKNOWN"),
    ("country_mismatch", "Country", "1 if both entity countries are known but unequal"),
    
    # B. Business Name Features (15)
    ("name_exact_norm", "Name", "1 if normalized business names match exactly"),
    ("name_equality", "Name", "1 if raw business names match exactly"),
    ("name_token_jaccard", "Name", "Jaccard similarity of informative name tokens"),
    ("name_token_overlap_count", "Name", "Number of overlapping informative name tokens"),
    ("name_token_containment", "Name", "Overlap count divided by min informative token length"),
    ("name_char_3gram_jaccard", "Name", "Jaccard similarity of character 3-grams in normalized name"),
    ("name_char_4gram_jaccard", "Name", "Jaccard similarity of character 4-grams in normalized name"),
    ("name_edit_similarity", "Name", "Normalized Levenshtein edit similarity of normalized names"),
    ("name_seq_matcher_sim", "Name", "SequenceMatcher alignment similarity ratio of names"),
    ("name_prefix_similarity", "Name", "1 if 4-character name prefixes match exactly"),
    ("name_length_ratio", "Name", "Ratio of min(len1, len2) to max(len1, len2) of names"),
    ("name_token_count_diff", "Name", "Absolute difference in informative token counts"),
    ("name_first_token_match", "Name", "1 if first informative token matches exactly"),
    ("name_informative_token_agreement", "Name", "Fraction of Source 1 informative tokens present in candidate"),
    ("name_legal_suffix_stripped_equal", "Name", "1 if names match after stripping legal suffixes"),
    
    # C. Business Address Features (16)
    ("address_exact_norm", "Address", "1 if normalized addresses match exactly"),
    ("address_token_jaccard", "Address", "Jaccard similarity of address tokens"),
    ("address_token_overlap_count", "Address", "Number of overlapping address tokens"),
    ("address_token_containment", "Address", "Overlap count divided by min address token length"),
    ("address_char_3gram_jaccard", "Address", "Jaccard similarity of character 3-grams in address"),
    ("address_char_4gram_jaccard", "Address", "Jaccard similarity of character 4-grams in address"),
    ("address_edit_similarity", "Address", "Normalized Levenshtein edit similarity of addresses"),
    ("address_length_ratio", "Address", "Ratio of min(len1, len2) to max(len1, len2) of addresses"),
    ("address_numeric_token_overlap", "Address", "Count of overlapping numeric tokens in addresses"),
    ("address_postal_code_match", "Address", "1 if extracted postal code matches exactly"),
    ("address_house_number_match", "Address", "1 if extracted house/building number matches exactly"),
    ("address_city_token_agreement", "Address", "1 if last address token matches"),
    ("address_street_token_agreement", "Address", "1 if street name tokens overlap"),
    ("address_missing_s1", "Address", "1 if Source 1 address is missing/empty"),
    ("address_missing_cand", "Address", "1 if Candidate address is missing/empty"),
    ("address_missing_either", "Address", "1 if either entity address is missing/empty"),
    
    # D. Cross-Field Features (8)
    ("cross_name_exact_and_addr_exact", "Cross", "1 if both exact name and exact address match"),
    ("cross_high_name_and_high_addr", "Cross", "1 if name Jaccard > 0.7 AND address Jaccard > 0.7"),
    ("cross_name_minus_addr_sim", "Cross", "Name Jaccard minus Address Jaccard"),
    ("cross_name_addr_sim_ratio", "Cross", "Ratio of Name Jaccard to Address Jaccard"),
    ("cross_country_match_and_name_match", "Cross", "1 if country match AND name Jaccard > 0.7"),
    ("cross_country_match_and_addr_match", "Cross", "1 if country match AND address Jaccard > 0.7"),
    ("cross_exact_name_but_addr_low", "Cross", "1 if name similarity > 0.8 but address similarity < 0.2 (False Positive Risk)"),
    ("cross_generic_name_risk", "Cross", "1 if name consists solely of high-frequency generic tokens"),
    
    # E. Source Features (8)
    ("candidate_is_s2", "Source", "1 if candidate entity is from Source 2"),
    ("candidate_is_s3", "Source", "1 if candidate entity is from Source 3"),
    ("num_blocking_passes", "Source", "Total number of blocking passes retrieving candidate"),
    ("pass1_hit", "Source", "1 if retrieved by Pass 1 (Exact Name)"),
    ("pass2_hit", "Source", "1 if retrieved by Pass 2 (Informative Tokens)"),
    ("pass3_hit", "Source", "1 if retrieved by Pass 3 (Prefix Signature)"),
    ("pass4_hit", "Source", "1 if retrieved by Pass 4 (3-Gram Overlap)"),
    ("pass5_hit", "Source", "1 if retrieved by Pass 5 (Geo Token + Initial)"),
    
    # F. Blocking / Rank Features (6)
    ("blocking_rank", "Rank", "Candidate rank position within query candidate list (1..K)"),
    ("blocking_score", "Rank", "Pre-computed candidate blocking similarity score"),
    ("blocking_name_component", "Rank", "0.45 * name token Jaccard"),
    ("blocking_address_component", "Rank", "0.45 * address token Jaccard"),
    ("blocking_exact_name_bonus", "Rank", "0.10 * exact name match bonus"),
    ("candidate_rank_within_source", "Rank", "Normalized candidate rank (1.0 - (rank-1)/K)"),
    
    # G. Quality Features (16)
    ("name_missing_s1", "Quality", "1 if Source 1 name is missing"),
    ("name_length_s1", "Quality", "Length of normalized Source 1 name"),
    ("name_length_cand", "Quality", "Length of normalized candidate name"),
    ("address_length_s1", "Quality", "Length of normalized Source 1 address"),
    ("address_length_cand", "Quality", "Length of normalized candidate address"),
    ("name_token_count_s1", "Quality", "Number of tokens in Source 1 name"),
    ("name_token_count_cand", "Quality", "Number of tokens in candidate name"),
    ("address_token_count_s1", "Quality", "Number of tokens in Source 1 address"),
    ("address_token_count_cand", "Quality", "Number of tokens in candidate address"),
    ("name_has_digits_s1", "Quality", "1 if Source 1 name contains digits"),
    ("name_has_digits_cand", "Quality", "1 if candidate name contains digits"),
    ("address_has_digits_s1", "Quality", "1 if Source 1 address contains digits"),
    ("address_has_digits_cand", "Quality", "1 if candidate address contains digits"),
    ("name_is_domain_like", "Quality", "1 if name contains domain pattern (.com, www.)"),
    ("address_has_postal_code", "Quality", "1 if address contains 5-6 digit postal code"),
    ("address_has_house_number", "Quality", "1 if address contains house/building number"),
]

FEATURE_NAMES = [def_tuple[0] for def_tuple in FEATURE_DEFINITIONS]


def compute_pairwise_features(
    s1_attrs: PrecomputedEntityAttributes,
    cand_attrs: PrecomputedEntityAttributes,
    cand_id: str,
    rank: int,
    pass_hits: dict[int, set[str]],
    blocking_score: float,
    max_k: int = 100
) -> dict[str, float]:
    """Compute all 72 pairwise features for an (S1, Candidate) pair."""
    
    feats = {}
    
    # --- A. COUNTRY FEATURES ---
    c1, c2 = s1_attrs.country, cand_attrs.country
    missing_c = float(c1 == "UNKNOWN" or c2 == "UNKNOWN")
    feats["country_exact_match"] = float(c1 == c2 and not missing_c)
    feats["country_missing_either"] = missing_c
    feats["country_mismatch"] = float(c1 != c2 and not missing_c)
    
    # --- B. BUSINESS NAME FEATURES ---
    n1, n2 = s1_attrs.norm_name, cand_attrs.norm_name
    feats["name_exact_norm"] = float(n1 == n2 and bool(n1))
    feats["name_equality"] = float(s1_attrs.raw_name == cand_attrs.raw_name and bool(s1_attrs.raw_name))
    
    toks1, toks2 = s1_attrs.inf_name_toks_set, cand_attrs.inf_name_toks_set
    inter_toks = len(toks1 & toks2)
    union_toks = len(toks1 | toks2)
    name_jacc = float(inter_toks / union_toks) if union_toks > 0 else 0.0
    feats["name_token_jaccard"] = name_jacc
    feats["name_token_overlap_count"] = float(inter_toks)
    
    min_toks = min(len(toks1), len(toks2))
    feats["name_token_containment"] = float(inter_toks / min_toks) if min_toks > 0 else 0.0
    
    g3_1, g3_2 = s1_attrs.name_3grams, cand_attrs.name_3grams
    inter_g3 = len(g3_1 & g3_2)
    union_g3 = len(g3_1 | g3_2)
    feats["name_char_3gram_jaccard"] = float(inter_g3 / union_g3) if union_g3 > 0 else 0.0
    
    g4_1, g4_2 = s1_attrs.name_4grams, cand_attrs.name_4grams
    inter_g4 = len(g4_1 & g4_2)
    union_g4 = len(g4_1 | g4_2)
    feats["name_char_4gram_jaccard"] = float(inter_g4 / union_g4) if union_g4 > 0 else 0.0
    
    feats["name_edit_similarity"] = fast_edit_similarity(n1, n2)
    feats["name_seq_matcher_sim"] = float(difflib.SequenceMatcher(None, n1, n2).ratio()) if (n1 and n2) else 0.0
    feats["name_prefix_similarity"] = float(s1_attrs.prefix_4 == cand_attrs.prefix_4 and bool(s1_attrs.prefix_4))
    
    max_len_n = max(len(n1), len(n2))
    min_len_n = min(len(n1), len(n2))
    feats["name_length_ratio"] = float(min_len_n / max_len_n) if max_len_n > 0 else 0.0
    feats["name_token_count_diff"] = float(abs(len(toks1) - len(toks2)))
    feats["name_first_token_match"] = float(s1_attrs.first_inf_tok == cand_attrs.first_inf_tok and bool(s1_attrs.first_inf_tok))
    feats["name_informative_token_agreement"] = float(inter_toks / len(toks1)) if toks1 else 0.0
    feats["name_legal_suffix_stripped_equal"] = float(s1_attrs.stripped_name == cand_attrs.stripped_name and bool(s1_attrs.stripped_name))
    
    # --- C. BUSINESS ADDRESS FEATURES ---
    a1, a2 = s1_attrs.norm_addr, cand_attrs.norm_addr
    missing_a1 = s1_attrs.is_missing_addr
    missing_a2 = cand_attrs.is_missing_addr
    missing_a_either = float(missing_a1 or missing_a2)
    
    feats["address_exact_norm"] = float(a1 == a2 and not missing_a_either)
    
    atok1, atok2 = s1_attrs.addr_toks_set, cand_attrs.addr_toks_set
    inter_atok = len(atok1 & atok2)
    union_atok = len(atok1 | atok2)
    addr_jacc = float(inter_atok / union_atok) if union_atok > 0 and not missing_a_either else 0.0
    feats["address_token_jaccard"] = addr_jacc
    feats["address_token_overlap_count"] = float(inter_atok) if not missing_a_either else 0.0
    
    min_atok = min(len(atok1), len(atok2))
    feats["address_token_containment"] = float(inter_atok / min_atok) if min_atok > 0 and not missing_a_either else 0.0
    
    ag3_1, ag3_2 = s1_attrs.addr_3grams, cand_attrs.addr_3grams
    union_ag3 = len(ag3_1 | ag3_2)
    feats["address_char_3gram_jaccard"] = float(len(ag3_1 & ag3_2) / union_ag3) if union_ag3 > 0 and not missing_a_either else 0.0
    
    ag4_1, ag4_2 = s1_attrs.addr_4grams, cand_attrs.addr_4grams
    union_ag4 = len(ag4_1 | ag4_2)
    feats["address_char_4gram_jaccard"] = float(len(ag4_1 & ag4_2) / union_ag4) if union_ag4 > 0 and not missing_a_either else 0.0
    
    feats["address_edit_similarity"] = fast_edit_similarity(a1, a2) if not missing_a_either else 0.0
    max_len_a = max(len(a1), len(a2))
    min_len_a = min(len(a1), len(a2))
    feats["address_length_ratio"] = float(min_len_a / max_len_a) if max_len_a > 0 and not missing_a_either else 0.0
    
    num_toks1 = {t for t in atok1 if t.isdigit()}
    num_toks2 = {t for t in atok2 if t.isdigit()}
    feats["address_numeric_token_overlap"] = float(len(num_toks1 & num_toks2)) if not missing_a_either else 0.0
    
    p1, p2 = s1_attrs.postal_code, cand_attrs.postal_code
    feats["address_postal_code_match"] = float(p1 == p2 and bool(p1))
    
    h1, h2 = s1_attrs.house_number, cand_attrs.house_number
    feats["address_house_number_match"] = float(h1 == h2 and bool(h1))
    
    last1 = s1_attrs.addr_toks_list[-1] if s1_attrs.addr_toks_list else ""
    last2 = cand_attrs.addr_toks_list[-1] if cand_attrs.addr_toks_list else ""
    feats["address_city_token_agreement"] = float(last1 == last2 and bool(last1) and not missing_a_either)
    
    street_toks1 = {t for t in atok1 if t in {"street", "road", "avenue", "drive", "boulevard", "lane", "court", "rue", "route"}}
    street_toks2 = {t for t in atok2 if t in {"street", "road", "avenue", "drive", "boulevard", "lane", "court", "rue", "route"}}
    feats["address_street_token_agreement"] = float(bool(street_toks1 & street_toks2) and not missing_a_either)
    
    feats["address_missing_s1"] = missing_a1
    feats["address_missing_cand"] = missing_a2
    feats["address_missing_either"] = missing_a_either
    
    # --- D. CROSS-FIELD FEATURES ---
    feats["cross_name_exact_and_addr_exact"] = float(feats["name_exact_norm"] == 1.0 and feats["address_exact_norm"] == 1.0)
    feats["cross_high_name_and_high_addr"] = float(name_jacc > 0.7 and addr_jacc > 0.7)
    feats["cross_name_minus_addr_sim"] = float(name_jacc - addr_jacc)
    feats["cross_name_addr_sim_ratio"] = float(min(name_jacc / (addr_jacc + 0.01), 10.0))
    feats["cross_country_match_and_name_match"] = float(feats["country_exact_match"] == 1.0 and name_jacc > 0.7)
    feats["cross_country_match_and_addr_match"] = float(feats["country_exact_match"] == 1.0 and addr_jacc > 0.7)
    
    # Dangerous False Positive Risk Flag (high name sim, low addr sim)
    feats["cross_exact_name_but_addr_low"] = float(
        (feats["name_exact_norm"] == 1.0 or name_jacc > 0.8) and addr_jacc < 0.2 and not missing_a_either
    )
    
    # Generic Name Risk
    feats["cross_generic_name_risk"] = float(len(toks1) == 0 or all(t in LEGAL_STOPWORDS for t in s1_attrs.all_name_toks_list))
    
    # --- E. SOURCE FEATURES ---
    is_s2 = float(cand_id.startswith("S2-"))
    is_s3 = float(cand_id.startswith("S3-"))
    feats["candidate_is_s2"] = is_s2
    feats["candidate_is_s3"] = is_s3
    
    p1_hit = float(cand_id in pass_hits.get(1, set()))
    p2_hit = float(cand_id in pass_hits.get(2, set()))
    p3_hit = float(cand_id in pass_hits.get(3, set()))
    p4_hit = float(cand_id in pass_hits.get(4, set()))
    p5_hit = float(cand_id in pass_hits.get(5, set()))
    
    feats["pass1_hit"] = p1_hit
    feats["pass2_hit"] = p2_hit
    feats["pass3_hit"] = p3_hit
    feats["pass4_hit"] = p4_hit
    feats["pass5_hit"] = p5_hit
    feats["num_blocking_passes"] = p1_hit + p2_hit + p3_hit + p4_hit + p5_hit
    
    # --- F. BLOCKING / RANK FEATURES ---
    feats["blocking_rank"] = float(rank)
    feats["blocking_score"] = float(blocking_score)
    feats["blocking_name_component"] = float(0.45 * name_jacc)
    feats["blocking_address_component"] = float(0.45 * addr_jacc)
    feats["blocking_exact_name_bonus"] = float(0.10 * feats["name_exact_norm"])
    feats["candidate_rank_within_source"] = float(1.0 - ((rank - 1) / max_k))
    
    # --- G. QUALITY FEATURES ---
    feats["name_missing_s1"] = float(not n1)
    feats["name_length_s1"] = float(len(n1))
    feats["name_length_cand"] = float(len(n2))
    feats["address_length_s1"] = float(len(a1))
    feats["address_length_cand"] = float(len(a2))
    
    feats["name_token_count_s1"] = float(len(s1_attrs.all_name_toks_list))
    feats["name_token_count_cand"] = float(len(cand_attrs.all_name_toks_list))
    feats["address_token_count_s1"] = float(len(s1_attrs.addr_toks_list))
    feats["address_token_count_cand"] = float(len(cand_attrs.addr_toks_list))
    
    feats["name_has_digits_s1"] = s1_attrs.has_digits_name
    feats["name_has_digits_cand"] = cand_attrs.has_digits_name
    feats["address_has_digits_s1"] = s1_attrs.has_digits_addr
    feats["address_has_digits_cand"] = cand_attrs.has_digits_addr
    
    feats["name_is_domain_like"] = s1_attrs.is_domain_like
    feats["address_has_postal_code"] = float(bool(s1_attrs.postal_code))
    feats["address_has_house_number"] = float(bool(s1_attrs.house_number))
    
    return feats
