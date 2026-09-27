"""Evaluation metrics for Blocking and Entity Resolution."""
import numpy as np
from collections import defaultdict


def calculate_blocking_metrics(s1_candidates: dict[str, set[str]], s1_ground_truth: dict[str, set[str]], total_target_records: int):
    """Calculate comprehensive blocking evaluation metrics.
    
    Args:
        s1_candidates: mapping from s1_id -> set of candidate IDs (S2 and/or S3)
        s1_ground_truth: mapping from s1_id -> set of true matched IDs (empty set for singletons)
        total_target_records: total number of target records in the search space (S2 + S3)
    """
    total_s1 = len(s1_ground_truth)
    total_true_matches = sum(len(matches) for matches in s1_ground_truth.values())
    
    total_true_s2 = sum(len([m for m in matches if m.startswith("S2-")]) for matches in s1_ground_truth.values())
    total_true_s3 = sum(len([m for m in matches if m.startswith("S3-")]) for matches in s1_ground_truth.values())
    
    hits_overall = 0
    hits_s2 = 0
    hits_s3 = 0
    
    candidate_counts = []
    singleton_candidate_counts = []
    non_singleton_candidate_counts = []
    
    missed_examples = []
    recovered_examples = []
    explosion_examples = []
    
    for s1_id, true_matches in s1_ground_truth.items():
        cands = s1_candidates.get(s1_id, set())
        n_cands = len(cands)
        candidate_counts.append(n_cands)
        
        if len(true_matches) == 0:
            singleton_candidate_counts.append(n_cands)
        else:
            non_singleton_candidate_counts.append(n_cands)
            
        matched_hits = true_matches & cands
        hits_overall += len(matched_hits)
        
        for m in matched_hits:
            if m.startswith("S2-"):
                hits_s2 += 1
            elif m.startswith("S3-"):
                hits_s3 += 1
                
        # Sample diagnostics
        if len(true_matches) > 0 and len(matched_hits) < len(true_matches) and len(missed_examples) < 15:
            missed_examples.append({
                "s1_id": s1_id,
                "true_matches": list(true_matches),
                "recovered_matches": list(matched_hits),
                "missed_matches": list(true_matches - cands),
                "num_candidates": n_cands
            })
            
        if len(true_matches) > 0 and len(matched_hits) == len(true_matches) and len(recovered_examples) < 15:
            recovered_examples.append({
                "s1_id": s1_id,
                "true_matches": list(true_matches),
                "num_candidates": n_cands
            })
            
        if n_cands > 200 and len(explosion_examples) < 15:
            explosion_examples.append({
                "s1_id": s1_id,
                "num_candidates": n_cands,
                "num_true_matches": len(true_matches)
            })

    recall_overall = hits_overall / total_true_matches if total_true_matches > 0 else 0.0
    recall_s2 = hits_s2 / total_true_s2 if total_true_s2 > 0 else 0.0
    recall_s3 = hits_s3 / total_true_s3 if total_true_s3 > 0 else 0.0
    
    candidate_counts = np.array(candidate_counts)
    total_candidate_pairs = int(np.sum(candidate_counts))
    cartesian_space = total_s1 * total_target_records
    reduction_ratio = 1.0 - (total_candidate_pairs / cartesian_space) if cartesian_space > 0 else 0.0
    
    return {
        "total_s1": total_s1,
        "total_true_matches": total_true_matches,
        "total_candidate_pairs": total_candidate_pairs,
        "reduction_ratio": round(reduction_ratio * 100, 6),
        "recall_overall": round(recall_overall * 100, 3),
        "recall_s2": round(recall_s2 * 100, 3),
        "recall_s3": round(recall_s3 * 100, 3),
        "avg_candidates": round(float(np.mean(candidate_counts)), 2),
        "median_candidates": float(np.median(candidate_counts)),
        "p25_candidates": float(np.percentile(candidate_counts, 25)),
        "p75_candidates": float(np.percentile(candidate_counts, 75)),
        "p95_candidates": float(np.percentile(candidate_counts, 95)),
        "p99_candidates": float(np.percentile(candidate_counts, 99)),
        "max_candidates": int(np.max(candidate_counts)),
        "singleton_avg_candidates": round(float(np.mean(singleton_candidate_counts)), 2) if singleton_candidate_counts else 0.0,
        "singleton_median_candidates": float(np.median(singleton_candidate_counts)) if singleton_candidate_counts else 0.0,
        "missed_examples": missed_examples,
        "recovered_examples": recovered_examples,
        "explosion_examples": explosion_examples
    }
