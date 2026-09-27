"""High-recall multi-pass candidate generation (blocking) and ranking engine."""
import re
from collections import defaultdict
from src.normalization import (
    normalize_country,
    normalize_business_name,
    normalize_business_address,
    extract_tokens,
    extract_informative_name_tokens,
    extract_char_ngrams,
    extract_prefix_signature,
)


def fast_jaccard(tokens1: set[str], tokens2: set[str]) -> float:
    """Fast Jaccard similarity between two token sets."""
    if not tokens1 and not tokens2:
        return 1.0
    if not tokens1 or not tokens2:
        return 0.0
    intersection = len(tokens1 & tokens2)
    return intersection / (len(tokens1) + len(tokens2) - intersection)


def fast_char_overlap(s1: str, s2: str) -> float:
    """Fast character 3-gram Jaccard similarity."""
    if not s1 and not s2:
        return 1.0
    if not s1 or not s2:
        return 0.0
    g1 = set(extract_char_ngrams(s1, 3))
    g2 = set(extract_char_ngrams(s2, 3))
    if not g1 or not g2:
        return 0.0
    return len(g1 & g2) / (len(g1 | g2))


class TargetSourceIndex:
    """Inverted index built over a single target source (Source 2 or Source 3)."""

    def __init__(self, source_name: str, max_token_df: int = 5000, max_3gram_df: int = 2000):
        self.source_name = source_name
        self.max_token_df = max_token_df
        self.max_3gram_df = max_3gram_df
        
        # Inverted index structures partitioned by country
        # country -> dict[key, list[entity_idx]]
        self.exact_name_index = defaultdict(lambda: defaultdict(list))
        self.name_token_index = defaultdict(lambda: defaultdict(list))
        self.name_prefix_index = defaultdict(lambda: defaultdict(list))
        self.name_3gram_index = defaultdict(lambda: defaultdict(list))
        self.geo_initial_index = defaultdict(lambda: defaultdict(list))
        
        # Entity storage: lightweight 3-tuples (entity_id, norm_name, norm_addr)
        self.entities = []
        self.id_to_idx = {}

    def add_record(self, entity_id: str, raw_name: str, raw_addr: str, raw_country: str) -> int:
        idx = len(self.entities)
        c = normalize_country(raw_country)
        n_norm = normalize_business_name(raw_name)
        a_norm = normalize_business_address(raw_addr)
        
        n_toks = set(extract_informative_name_tokens(n_norm))
        a_toks = set(extract_tokens(a_norm))
        
        self.entities.append((entity_id, n_norm, a_norm))
        self.id_to_idx[entity_id] = idx
        
        # 1. Exact Name Index
        if n_norm:
            self.exact_name_index[c][n_norm].append(idx)
            
        # 2. Informative Name Token Index
        for tok in n_toks:
            if len(tok) >= 3:
                self.name_token_index[c][tok].append(idx)
                
        # 3. Name Prefix Signature (first 4 characters)
        prefix = extract_prefix_signature(n_norm, length=4)
        if len(prefix) >= 3:
            self.name_prefix_index[c][prefix].append(idx)
            
        # 4. Character 3-Gram Index (from informative name tokens)
        grams = set()
        for tok in n_toks:
            if len(tok) >= 4:
                grams.update(extract_char_ngrams(tok, n=3))
        for g in grams:
            if len(g) == 3:
                self.name_3gram_index[c][g].append(idx)
            
        # 5. Geo Token + Name Initial Index
        initial = prefix[:1] if prefix else ""
        if initial:
            # Index on significant address tokens (digits / zip or tokens with len >= 4)
            for atok in a_toks:
                if len(atok) >= 4 or (atok.isdigit() and len(atok) >= 3):
                    geo_key = f"{atok}_{initial}"
                    self.geo_initial_index[c][geo_key].append(idx)
                    
        return idx

    def prune_high_frequency_keys(self):
        """Prune inverted list posting lists exceeding max_token_df to prevent candidate explosions."""
        for c in list(self.name_token_index.keys()):
            pruned = {k: v for k, v in self.name_token_index[c].items() if len(v) <= self.max_token_df}
            self.name_token_index[c] = pruned
            
        for c in list(self.name_prefix_index.keys()):
            pruned = {k: v for k, v in self.name_prefix_index[c].items() if len(v) <= self.max_token_df}
            self.name_prefix_index[c] = pruned

        for c in list(self.name_3gram_index.keys()):
            pruned = {k: v for k, v in self.name_3gram_index[c].items() if len(v) <= self.max_3gram_df}
            self.name_3gram_index[c] = pruned
            
        for c in list(self.geo_initial_index.keys()):
            pruned = {k: v for k, v in self.geo_initial_index[c].items() if len(v) <= self.max_token_df}
            self.geo_initial_index[c] = pruned

    def query_candidates(
        self,
        raw_name: str,
        raw_addr: str,
        raw_country: str,
        use_exact: bool = True,
        use_tokens: bool = True,
        use_prefix: bool = True,
        use_3gram: bool = True,
        use_geo: bool = True,
        budget: int = None,
        ranking_weights: tuple[float, float, float] = (0.55, 0.35, 0.10)
    ) -> list[str]:
        """Generate and optionally rank candidate entity IDs for a query record."""
        c = normalize_country(raw_country)
        n_norm = normalize_business_name(raw_name)
        a_norm = normalize_business_address(raw_addr)
        
        n_toks = set(extract_informative_name_tokens(n_norm))
        a_toks = set(extract_tokens(a_norm))
        
        candidate_indices = set()
        
        # Pass 1: Exact Name
        if use_exact and n_norm in self.exact_name_index[c]:
            candidate_indices.update(self.exact_name_index[c][n_norm])
            
        # Pass 2: Informative Name Tokens
        if use_tokens:
            for tok in n_toks:
                if len(tok) >= 3 and tok in self.name_token_index[c]:
                    posting = self.name_token_index[c][tok]
                    candidate_indices.update(posting[:1000] if len(posting) > 1000 else posting)
                    
        # Pass 3: Name Prefix Signature
        if use_prefix:
            prefix = extract_prefix_signature(n_norm, length=4)
            if len(prefix) >= 3 and prefix in self.name_prefix_index[c]:
                posting = self.name_prefix_index[c][prefix]
                candidate_indices.update(posting[:1000] if len(posting) > 1000 else posting)
                
        # Pass 4: Character 3-Gram Overlap (multi-gram vote)
        if use_3gram and n_toks:
            q_grams = set()
            for tok in n_toks:
                if len(tok) >= 4:
                    q_grams.update(extract_char_ngrams(tok, n=3))
            if q_grams:
                gram_counts = defaultdict(int)
                min_grams_req = 2 if len(q_grams) >= 3 else 1
                for g in q_grams:
                    if g in self.name_3gram_index[c]:
                        posting = self.name_3gram_index[c][g]
                        for idx in (posting[:500] if len(posting) > 500 else posting):
                            gram_counts[idx] += 1
                for idx, count in gram_counts.items():
                    if count >= min_grams_req:
                        candidate_indices.add(idx)

        # Pass 5: Geo Token + Initial
        if use_geo and a_toks:
            initial = extract_prefix_signature(n_norm, length=1)
            if initial:
                for atok in a_toks:
                    if len(atok) >= 4 or (atok.isdigit() and len(atok) >= 3):
                        geo_key = f"{atok}_{initial}"
                        if geo_key in self.geo_initial_index[c]:
                            candidate_indices.update(self.geo_initial_index[c][geo_key])
                            
        if not candidate_indices:
            return []
            
        # If no budget cap is requested, return all unique candidates
        if budget is None or len(candidate_indices) <= budget:
            return [self.entities[idx][0] for idx in candidate_indices]
            
        # Candidate Ranking: lightweight similarity scoring
        w_name, w_addr, w_exact = ranking_weights
        scored_candidates = []
        for idx in candidate_indices:
            cand_id, cand_n_norm, cand_a_norm = self.entities[idx]
            cand_n_toks = set(cand_n_norm.split()) if cand_n_norm else set()
            
            # Name token jaccard
            name_jacc = fast_jaccard(n_toks, cand_n_toks)
            
            # Address token jaccard (if address available)
            if a_toks and cand_a_norm:
                cand_a_toks = set(cand_a_norm.split())
                addr_jacc = fast_jaccard(a_toks, cand_a_toks)
                # Weighted score
                score = (w_name * name_jacc) + (w_addr * addr_jacc) + (w_exact * (1.0 if cand_n_norm == n_norm else 0.0))
            else:
                denom = (w_name + w_exact) if (w_name + w_exact) > 0 else 1.0
                score = ((w_name / denom) * name_jacc) + ((w_exact / denom) * (1.0 if cand_n_norm == n_norm else 0.0))
                
            scored_candidates.append((score, cand_id))
            
        # Sort descending by score and pick top budget
        scored_candidates.sort(key=lambda x: x[0], reverse=True)
        return [cand_id for _, cand_id in scored_candidates[:budget]]

    def query_candidates_with_diagnostics(
        self,
        raw_name: str,
        raw_addr: str,
        raw_country: str,
        budget: int = 100,
        ranking_weights: tuple[float, float, float] = (0.55, 0.35, 0.10)
    ) -> tuple[list[str], dict[int, set[str]], set[str], dict[str, float]]:
        """Generate candidates with detailed pass-by-pass attribution and pre-cap candidate tracking."""
        c = normalize_country(raw_country)
        n_norm = normalize_business_name(raw_name)
        a_norm = normalize_business_address(raw_addr)
        
        n_toks = set(extract_informative_name_tokens(n_norm))
        a_toks = set(extract_tokens(a_norm))
        
        pass_hits = {1: set(), 2: set(), 3: set(), 4: set(), 5: set()}
        
        # Pass 1: Exact Name
        if n_norm in self.exact_name_index[c]:
            for idx in self.exact_name_index[c][n_norm]:
                pass_hits[1].add(self.entities[idx][0])
                
        # Pass 2: Informative Name Tokens
        for tok in n_toks:
            if len(tok) >= 3 and tok in self.name_token_index[c]:
                posting = self.name_token_index[c][tok]
                for idx in (posting[:1000] if len(posting) > 1000 else posting):
                    pass_hits[2].add(self.entities[idx][0])
                    
        # Pass 3: Name Prefix Signature
        prefix = extract_prefix_signature(n_norm, length=4)
        if len(prefix) >= 3 and prefix in self.name_prefix_index[c]:
            posting = self.name_prefix_index[c][prefix]
            for idx in (posting[:1000] if len(posting) > 1000 else posting):
                pass_hits[3].add(self.entities[idx][0])
                
        # Pass 4: Character 3-Gram Overlap
        if n_toks:
            q_grams = set()
            for tok in n_toks:
                if len(tok) >= 4:
                    q_grams.update(extract_char_ngrams(tok, n=3))
            if q_grams:
                gram_counts = defaultdict(int)
                min_grams_req = 2 if len(q_grams) >= 3 else 1
                for g in q_grams:
                    if g in self.name_3gram_index[c]:
                        posting = self.name_3gram_index[c][g]
                        for idx in (posting[:500] if len(posting) > 500 else posting):
                            gram_counts[idx] += 1
                for idx, count in gram_counts.items():
                    if count >= min_grams_req:
                        pass_hits[4].add(self.entities[idx][0])

        # Pass 5: Geo Token + Initial
        if a_toks:
            initial = extract_prefix_signature(n_norm, length=1)
            if initial:
                for atok in a_toks:
                    if len(atok) >= 4 or (atok.isdigit() and len(atok) >= 3):
                        geo_key = f"{atok}_{initial}"
                        if geo_key in self.geo_initial_index[c]:
                            for idx in self.geo_initial_index[c][geo_key]:
                                pass_hits[5].add(self.entities[idx][0])

        pre_cap_candidates = pass_hits[1] | pass_hits[2] | pass_hits[3] | pass_hits[4] | pass_hits[5]
        
        if not pre_cap_candidates:
            return [], pass_hits, set(), {}
            
        w_name, w_addr, w_exact = ranking_weights
        scored_candidates = []
        scores_map = {}
        
        for cand_id in pre_cap_candidates:
            idx = self.id_to_idx[cand_id]
            _, cand_n_norm, cand_a_norm = self.entities[idx]
            cand_n_toks = set(cand_n_norm.split()) if cand_n_norm else set()
            
            name_jacc = fast_jaccard(n_toks, cand_n_toks)
            
            if a_toks and cand_a_norm:
                cand_a_toks = set(cand_a_norm.split())
                addr_jacc = fast_jaccard(a_toks, cand_a_toks)
                score = (w_name * name_jacc) + (w_addr * addr_jacc) + (w_exact * (1.0 if cand_n_norm == n_norm else 0.0))
            else:
                denom = (w_name + w_exact) if (w_name + w_exact) > 0 else 1.0
                score = ((w_name / denom) * name_jacc) + ((w_exact / denom) * (1.0 if cand_n_norm == n_norm else 0.0))
                
            scores_map[cand_id] = score
            scored_candidates.append((score, cand_id))
            
        scored_candidates.sort(key=lambda x: x[0], reverse=True)
        ranked_ids = [cand_id for _, cand_id in scored_candidates[:budget]] if budget else [cand_id for _, cand_id in scored_candidates]
        
        return ranked_ids, pass_hits, pre_cap_candidates, scores_map



