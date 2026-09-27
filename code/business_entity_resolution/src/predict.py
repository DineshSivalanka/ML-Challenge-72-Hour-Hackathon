"""End-to-End Test Set Inference Script for Business Entity Resolution Challenge.

Generates:
  1. output/candidate_pairs.tsv
  2. output/matching_results.tsv
"""

import os
import sys
import time
import json
import numpy as np
import pandas as pd
from collections import defaultdict
from typing import Dict, List, Set, Tuple

# Ensure project root is in python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.config import (
    TEST_SOURCE1_PATH,
    TEST_SOURCE2_PATH,
    TEST_SOURCE3_PATH,
    OUTPUT_DIR,
    PROJECT_NOTES_DIR,
    SEED,
)
from src.blocking import TargetSourceIndex
from src.features import (
    PrecomputedEntityAttributes,
    compute_pairwise_features,
    FEATURE_NAMES,
)
from src.model import EntityMatcherModel


def run_step_6_inference():
    """Execute end-to-end candidate generation, feature extraction, and ML scoring on test set."""
    print("=" * 80)
    print("AMAZON ML CHALLENGE 2026 — STEP 6: END-TO-END INFERENCE & SUBMISSION GENERATION")
    print("=" * 80)
    
    start_total_time = time.time()
    
    # 1. Load Trained Model
    model_path = os.path.join(OUTPUT_DIR, "model_v1.pkl")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at {model_path}. Run train_model.py first.")
        
    print(f"[1/5] Loading trained EntityMatcherModel from {model_path}...")
    model = EntityMatcherModel.load(model_path)
    tau = model.optimal_threshold
    print(f"Model loaded successfully. Optimal Decision Threshold (tau*): {tau:.3f}")
    
    # 2. Ingest Test Target Source Records (Source 2 & Source 3) and build Inverted Index
    print("[2/5] Ingesting Test Target Search Space (Source 2 & Source 3)...")
    
    t_idx_start = time.time()
    index_s2 = TargetSourceIndex("Source2_Test", max_token_df=50000, max_3gram_df=25000)
    index_s3 = TargetSourceIndex("Source3_Test", max_token_df=50000, max_3gram_df=25000)
    
    entity_attr_registry = {}
    
    s2_count = 0
    with open(TEST_SOURCE2_PATH, "r", encoding="utf-8", errors="replace") as f:
        f.readline()
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 3:
                rid = parts[0].strip()
                name = parts[1].strip()
                addr = parts[2].strip()
                ctry = parts[3].strip() if len(parts) > 3 else "UNKNOWN"
                index_s2.add_record(rid, name, addr, ctry)
                entity_attr_registry[rid] = PrecomputedEntityAttributes(name, addr, ctry)
                s2_count += 1
                
    s3_count = 0
    with open(TEST_SOURCE3_PATH, "r", encoding="utf-8", errors="replace") as f:
        f.readline()
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 3:
                rid = parts[0].strip()
                name = parts[1].strip()
                addr = parts[2].strip()
                ctry = parts[3].strip() if len(parts) > 3 else "UNKNOWN"
                index_s3.add_record(rid, name, addr, ctry)
                entity_attr_registry[rid] = PrecomputedEntityAttributes(name, addr, ctry)
                s3_count += 1
                
    index_s2.prune_high_frequency_keys()
    index_s3.prune_high_frequency_keys()
    index_time = time.time() - t_idx_start
    print(f"Index built in {index_time:.2f}s: {s2_count:,} Source 2 target entities, {s3_count:,} Source 3 target entities.")
    
    # 3. Load Test Source 1 Queries
    print("[3/5] Loading Test Source 1 Query Records...")
    test_queries = []
    with open(TEST_SOURCE1_PATH, "r", encoding="utf-8", errors="replace") as f:
        f.readline()
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 3:
                rid = parts[0].strip()
                name = parts[1].strip()
                addr = parts[2].strip()
                ctry = parts[3].strip() if len(parts) > 3 else "UNKNOWN"
                test_queries.append({
                    "id": rid,
                    "name": name,
                    "address": addr,
                    "country": ctry
                })
                entity_attr_registry[rid] = PrecomputedEntityAttributes(name, addr, ctry)
                
    total_test_queries = len(test_queries)
    print(f"Loaded {total_test_queries:,} Source 1 query entities.")
    
    # 4. Candidate Generation, Feature Extraction & Batch ML Inference
    print("[4/5] Executing Candidate Generation & ML Matching Inference on Test Set...")
    ranking_weights_b = (0.45, 0.45, 0.10)
    cap_s2 = 100
    cap_s3 = 100
    
    candidate_pairs_map: Dict[str, List[str]] = {}
    matched_results_map: Dict[str, List[str]] = {}
    
    batch_size = 2000
    n_batches = (total_test_queries + batch_size - 1) // batch_size
    
    total_candidates_count = 0
    total_matches_count = 0
    queries_with_candidates = 0
    queries_with_matches = 0
    
    inf_start_time = time.time()
    
    for b_idx in range(n_batches):
        b_queries = test_queries[b_idx * batch_size : (b_idx + 1) * batch_size]
        
        batch_pairs_data = []
        batch_meta = []  # tuples of (qid, cid)
        
        for q in b_queries:
            qid = q["id"]
            q_attrs = entity_attr_registry[qid]
            
            cands_s2, pass_hits_s2, _, scores_s2 = index_s2.query_candidates_with_diagnostics(
                q["name"], q["address"], q["country"], budget=cap_s2, ranking_weights=ranking_weights_b
            )
            cands_s3, pass_hits_s3, _, scores_s3 = index_s3.query_candidates_with_diagnostics(
                q["name"], q["address"], q["country"], budget=cap_s3, ranking_weights=ranking_weights_b
            )
            
            all_cands = cands_s2 + cands_s3
            candidate_pairs_map[qid] = all_cands
            
            if len(all_cands) > 0:
                queries_with_candidates += 1
                total_candidates_count += len(all_cands)
                
                # S2 candidates
                for r_idx, cid in enumerate(cands_s2, 1):
                    cand_attrs = entity_attr_registry[cid]
                    f_dict = compute_pairwise_features(q_attrs, cand_attrs, cid, r_idx, pass_hits_s2, scores_s2.get(cid, 0.0), cap_s2)
                    batch_pairs_data.append(f_dict)
                    batch_meta.append((qid, cid))
                    
                # S3 candidates
                for r_idx, cid in enumerate(cands_s3, 1):
                    cand_attrs = entity_attr_registry[cid]
                    f_dict = compute_pairwise_features(q_attrs, cand_attrs, cid, r_idx, pass_hits_s3, scores_s3.get(cid, 0.0), cap_s3)
                    batch_pairs_data.append(f_dict)
                    batch_meta.append((qid, cid))
            else:
                matched_results_map[qid] = []
                
        # Batch Predict if candidates exist
        if len(batch_pairs_data) > 0:
            df_batch = pd.DataFrame(batch_pairs_data)[FEATURE_NAMES]
            batch_probs = model.predict_proba(df_batch)
            batch_preds = (batch_probs >= tau).astype(int)
            
            # Group predictions by qid
            q_matches = defaultdict(list)
            for (qid, cid), pred_flag in zip(batch_meta, batch_preds):
                if pred_flag == 1:
                    q_matches[qid].append(cid)
                    
            for q in b_queries:
                qid = q["id"]
                m_list = q_matches.get(qid, [])
                matched_results_map[qid] = m_list
                if len(m_list) > 0:
                    queries_with_matches += 1
                    total_matches_count += len(m_list)
                    
        print(f"Batch [{b_idx+1}/{n_batches}] Processed: {len(b_queries):,} queries...")
        
    inference_duration = time.time() - inf_start_time
    print(f"Candidate Generation & Inference Complete in {inference_duration:.2f}s.")
    
    # 5. Write Submission Output Files
    print("[5/5] Writing Submission Files to output/...")
    
    cand_out_path = os.path.join(OUTPUT_DIR, "candidate_pairs.tsv")
    match_out_path = os.path.join(OUTPUT_DIR, "matching_results.tsv")
    
    # Write candidate_pairs.tsv
    with open(cand_out_path, "w", encoding="utf-8") as f:
        f.write("source1_entity_id\tcandidate_entity_ids\n")
        for q in test_queries:
            qid = q["id"]
            c_str = ",".join(candidate_pairs_map.get(qid, []))
            f.write(f"{qid}\t{c_str}\n")
            
    # Write matching_results.tsv
    with open(match_out_path, "w", encoding="utf-8") as f:
        f.write("source1_entity_id\tmatched_entity_ids\n")
        for q in test_queries:
            qid = q["id"]
            m_str = ",".join(matched_results_map.get(qid, []))
            f.write(f"{qid}\t{m_str}\n")
            
    print(f"Saved candidate_pairs.tsv ({os.path.getsize(cand_out_path):,} bytes) to: {cand_out_path}")
    print(f"Saved matching_results.tsv ({os.path.getsize(match_out_path):,} bytes) to: {match_out_path}")
    
    # Summary Statistics
    total_time = time.time() - start_total_time
    avg_cands = total_candidates_count / total_test_queries if total_test_queries > 0 else 0
    avg_matches = total_matches_count / total_test_queries if total_test_queries > 0 else 0
    singleton_matches = total_test_queries - queries_with_matches
    
    print("\n" + "=" * 80)
    print("STEP 6 END-TO-END SUBMISSION SUMMARY")
    print("=" * 80)
    print(f"Total Test S1 Queries            : {total_test_queries:,}")
    print(f"Queries with Candidates          : {queries_with_candidates:,} ({queries_with_candidates/total_test_queries*100:.2f}%)")
    print(f"Queries with Matches             : {queries_with_matches:,} ({queries_with_matches/total_test_queries*100:.2f}%)")
    print(f"Singleton (Zero Match) Queries   : {singleton_matches:,} ({singleton_matches/total_test_queries*100:.2f}%)")
    print(f"Total Candidate Pairs Generated  : {total_candidates_count:,} (Avg {avg_cands:.2f} per query)")
    print(f"Total Final Matches Predicted    : {total_matches_count:,} (Avg {avg_matches:.4f} per query)")
    print(f"Decision Threshold (tau*)        : {tau:.3f}")
    print(f"Total End-to-End Pipeline Time  : {total_time:.2f}s ({total_time/60:.2f} min)")
    print("=" * 80)


if __name__ == "__main__":
    run_step_6_inference()
