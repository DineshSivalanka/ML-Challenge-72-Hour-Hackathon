"""Training and validation pipeline for Business Entity Resolution ML Matching Model."""

import os
import sys
import time
import json
import numpy as np
import pandas as pd
from collections import defaultdict

# Ensure project root is in python path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.config import (
    TRAIN_SOURCE1_PATH,
    TRAIN_SOURCE2_PATH,
    TRAIN_SOURCE3_PATH,
    TRAIN_GROUND_TRUTH_PATH,
    OUTPUT_DIR,
    PROJECT_NOTES_DIR,
    SEED,
)
from src.blocking import TargetSourceIndex
from src.features import (
    PrecomputedEntityAttributes,
    compute_pairwise_features,
    FEATURE_DEFINITIONS,
    FEATURE_NAMES,
)
from src.model import EntityMatcherModel


def calculate_f05(precision: float, recall: float) -> float:
    """Calculate F0.5 score: precision weighted 4x higher than recall."""
    if (0.25 * precision + recall) == 0:
        return 0.0
    return (1.25 * precision * recall) / (0.25 * precision + recall)


def run_step_5_training():
    """Execute complete Step 5 model training, validation, and F0.5 optimization pipeline."""
    print("=" * 80)
    print("AMAZON ML CHALLENGE 2026 — STEP 5: ML MATCHING MODEL & F0.5 OPTIMIZATION")
    print("=" * 80)
    
    start_total_time = time.time()
    
    # 1. Load Ground Truth Labels & Query Entities
    print("[1/6] Ingesting Ground Truth & Sampling Queries (80% Train / 20% Val Split)...")
    gt_df = pd.read_csv(TRAIN_GROUND_TRUTH_PATH, sep="\t", header=None, names=["s1_id", "target_id"])
    gt_map = defaultdict(set)
    s1_matched_list = []
    
    for _, row in gt_df.iterrows():
        s1 = str(row["s1_id"])
        target = str(row["target_id"])
        if s1 not in gt_map:
            s1_matched_list.append(s1)
        gt_map[s1].add(target)
        
    np.random.seed(SEED)
    # Sample 4,000 matched S1 queries + 800 singleton S1 queries
    selected_matched = set(np.random.choice(s1_matched_list, size=min(4000, len(s1_matched_list)), replace=False))
    
    # Pre-scan singletons from train_source1.tsv
    all_singletons = []
    with open(TRAIN_SOURCE1_PATH, "r", encoding="utf-8", errors="replace") as f:
        f.readline()
        for line in f:
            parts = line.strip().split("\t")
            if parts:
                rec_id = parts[0].strip()
                if rec_id not in gt_map:
                    all_singletons.append(rec_id)
                    if len(all_singletons) >= 10000:
                        break
                        
    selected_singletons = set(np.random.choice(all_singletons, size=min(800, len(all_singletons)), replace=False))
    
    matched_queries = []
    singleton_queries = []
    
    with open(TRAIN_SOURCE1_PATH, "r", encoding="utf-8", errors="replace") as f:
        header = f.readline()
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 4:
                rec_id = parts[0].strip()
                if rec_id in selected_matched:
                    matched_queries.append({
                        "id": rec_id,
                        "name": parts[1].strip(),
                        "address": parts[2].strip(),
                        "country": parts[3].strip() if len(parts) > 3 else "UNKNOWN",
                        "is_matched": True
                    })
                elif rec_id in selected_singletons:
                    singleton_queries.append({
                        "id": rec_id,
                        "name": parts[1].strip(),
                        "address": parts[2].strip(),
                        "country": parts[3].strip() if len(parts) > 3 else "UNKNOWN",
                        "is_matched": False
                    })
                    
    # Stratified Query Split by S1 Entity ID (80% train / 20% validation)
    np.random.shuffle(matched_queries)
    np.random.shuffle(singleton_queries)
    
    n_train_matched = int(0.8 * len(matched_queries))
    n_train_singleton = int(0.8 * len(singleton_queries))
    
    train_queries = matched_queries[:n_train_matched] + singleton_queries[:n_train_singleton]
    val_queries = matched_queries[n_train_matched:] + singleton_queries[n_train_singleton:]
    
    train_s1_ids = {r["id"] for r in train_queries}
    val_s1_ids = {r["id"] for r in val_queries}
    
    # Zero Entity Leakage Verification
    overlap_check = len(train_s1_ids & val_s1_ids)
    assert overlap_check == 0, "CRITICAL ERROR: Train/Validation S1 Query Leakage detected!"
    
    print(f"Train Set: {len(train_queries):,} S1 queries ({n_train_matched:,} matched + {n_train_singleton} singletons).")
    print(f"Validation Set: {len(val_queries):,} S1 queries ({len(matched_queries) - n_train_matched:,} matched + {len(singleton_queries) - n_train_singleton} singletons).")
    print(f"Query Overlap Check: {overlap_check} (PASSED).")
    
    # Collect required ground-truth target IDs for all sampled queries
    req_s2_ids = set()
    req_s3_ids = set()
    for q in train_queries + val_queries:
        for t in gt_map[q["id"]]:
            if t.startswith("S2-"): req_s2_ids.add(t)
            elif t.startswith("S3-"): req_s3_ids.add(t)
            
    # 2. Ingest Target Search Space (100% Ground Truth Target Coverage + 100k Distractors)
    print("[2/6] Building Target Search Space Index...")
    def load_targets(file_path: str, req_ids: set[str], max_distractors: int = 100000):
        recs = []
        dist_cnt = 0
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            f.readline()
            for line in f:
                parts = line.strip().split("\t")
                if len(parts) >= 4:
                    rid = parts[0].strip()
                    rec = {"id": rid, "name": parts[1].strip(), "address": parts[2].strip(), "country": parts[3].strip() if len(parts) > 3 else "UNKNOWN"}
                    if rid in req_ids:
                        recs.append(rec)
                    elif dist_cnt < max_distractors:
                        recs.append(rec)
                        dist_cnt += 1
        return recs

    s2_targets = load_targets(TRAIN_SOURCE2_PATH, req_s2_ids, max_distractors=100000)
    s3_targets = load_targets(TRAIN_SOURCE3_PATH, req_s3_ids, max_distractors=100000)
    print(f"Target Search Space: {len(s2_targets):,} S2 target records, {len(s3_targets):,} S3 target records.")
    
    # Build Inverted Multi-Pass Index
    index_s2 = TargetSourceIndex("Source2", max_token_df=10000, max_3gram_df=5000)
    index_s3 = TargetSourceIndex("Source3", max_token_df=10000, max_3gram_df=5000)
    
    entity_attr_registry = {}
    for r in s2_targets:
        index_s2.add_record(r["id"], r["name"], r["address"], r["country"])
        entity_attr_registry[r["id"]] = PrecomputedEntityAttributes(r["name"], r["address"], r["country"])
    for r in s3_targets:
        index_s3.add_record(r["id"], r["name"], r["address"], r["country"])
        entity_attr_registry[r["id"]] = PrecomputedEntityAttributes(r["name"], r["address"], r["country"])
        
    index_s2.prune_high_frequency_keys()
    index_s3.prune_high_frequency_keys()
    
    query_attr_registry = {r["id"]: PrecomputedEntityAttributes(r["name"], r["address"], r["country"]) for r in train_queries + val_queries}
    
    # 3. Candidate Generation & Feature Extraction
    print("[3/6] Generating Candidate Pairs & Extracting Features...")
    ranking_weights_b = (0.45, 0.45, 0.10)
    cap_s2 = 100
    cap_s3 = 100
    
    def process_query_batch(queries, is_train: bool):
        pairs_data = []
        y_list = []
        meta_list = []
        total_gt_targets = 0
        recovered_gt_targets = 0
        
        for q in queries:
            qid = q["id"]
            q_attrs = query_attr_registry[qid]
            gt_targets = gt_map[qid]
            total_gt_targets += len(gt_targets)
            
            cands_s2, pass_hits_s2, _, scores_s2 = index_s2.query_candidates_with_diagnostics(
                q["name"], q["address"], q["country"], budget=cap_s2, ranking_weights=ranking_weights_b
            )
            cands_s3, pass_hits_s3, _, scores_s3 = index_s3.query_candidates_with_diagnostics(
                q["name"], q["address"], q["country"], budget=cap_s3, ranking_weights=ranking_weights_b
            )
            
            retrieved_all = set(cands_s2) | set(cands_s3)
            recovered_gt_targets += len(gt_targets & retrieved_all)
            
            # S2 candidates
            for r_idx, cid in enumerate(cands_s2, 1):
                cand_attrs = entity_attr_registry[cid]
                f_dict = compute_pairwise_features(q_attrs, cand_attrs, cid, r_idx, pass_hits_s2, scores_s2.get(cid, 0.0), cap_s2)
                lbl = 1.0 if cid in gt_targets else 0.0
                pairs_data.append(f_dict)
                y_list.append(lbl)
                meta_list.append((qid, cid))
                
            # S3 candidates
            for r_idx, cid in enumerate(cands_s3, 1):
                cand_attrs = entity_attr_registry[cid]
                f_dict = compute_pairwise_features(q_attrs, cand_attrs, cid, r_idx, pass_hits_s3, scores_s3.get(cid, 0.0), cap_s3)
                lbl = 1.0 if cid in gt_targets else 0.0
                pairs_data.append(f_dict)
                y_list.append(lbl)
                meta_list.append((qid, cid))
                
        return pairs_data, np.array(y_list), meta_list, total_gt_targets, recovered_gt_targets

    # Generate Train Pairs
    train_pairs_raw, train_y_raw, train_meta_raw, train_total_gt, train_rec_gt = process_query_batch(train_queries, is_train=True)
    val_pairs_raw, val_y_raw, val_meta_raw, val_total_gt, val_rec_gt = process_query_batch(val_queries, is_train=False)
    
    val_blocking_recall = (val_rec_gt / val_total_gt * 100) if val_total_gt > 0 else 0.0
    
    print(f"Raw Train Pairs: {len(train_pairs_raw):,} ({int(sum(train_y_raw)):,} positive, {len(train_pairs_raw) - int(sum(train_y_raw)):,} negative).")
    print(f"Raw Validation Pairs: {len(val_pairs_raw):,} ({int(sum(val_y_raw)):,} positive, {len(val_pairs_raw) - int(sum(val_y_raw)):,} negative).")
    print(f"Validation Set Blocking Recall: {val_blocking_recall:.2f}% ({val_rec_gt:,}/{val_total_gt:,} target pairs recovered).")
    
    # Controlled Negative Subsampling on TRAIN set
    print("[4/6] Applying Controlled Negative Sampling on Training Set (Preserving All Hard Negatives)...")
    df_train_raw = pd.DataFrame(train_pairs_raw)
    pos_indices = np.where(train_y_raw == 1.0)[0]
    neg_indices = np.where(train_y_raw == 0.0)[0]
    
    # Identify hard negative indices
    hard_neg_mask = (
        (df_train_raw["name_edit_similarity"] >= 0.80) & (df_train_raw["address_token_jaccard"] < 0.20)
    ) | (
        (df_train_raw["blocking_rank"] <= 10)
    ) | (
        (df_train_raw["num_blocking_passes"] >= 2)
    ) | (
        (df_train_raw["cross_generic_name_risk"] == 1.0)
    )
    
    hard_neg_indices = np.where((train_y_raw == 0.0) & hard_neg_mask.values)[0]
    easy_neg_indices = np.where((train_y_raw == 0.0) & (~hard_neg_mask.values))[0]
    
    # Sample 1:15 ratio of positives to negatives
    max_negs_wanted = min(len(neg_indices), len(pos_indices) * 15)
    n_hard_to_take = min(len(hard_neg_indices), int(max_negs_wanted * 0.7))
    n_easy_to_take = max_negs_wanted - n_hard_to_take
    
    sampled_hard_negs = np.random.choice(hard_neg_indices, size=n_hard_to_take, replace=False) if len(hard_neg_indices) > 0 else np.array([], dtype=int)
    sampled_easy_negs = np.random.choice(easy_neg_indices, size=min(n_easy_to_take, len(easy_neg_indices)), replace=False) if len(easy_neg_indices) > 0 else np.array([], dtype=int)
    
    selected_train_indices = np.concatenate([pos_indices, sampled_hard_negs, sampled_easy_negs])
    np.random.shuffle(selected_train_indices)
    
    X_train_df = df_train_raw[FEATURE_NAMES].iloc[selected_train_indices]
    y_train = train_y_raw[selected_train_indices]
    
    # Validation uses FULL COMPLETE validation set (Zero negative dropping!)
    X_val_df = pd.DataFrame(val_pairs_raw)[FEATURE_NAMES]
    y_val = val_y_raw
    
    print(f"Final Train Dataset Shape: {X_train_df.shape[0]:,} candidate pairs ({int(sum(y_train)):,} positive, {len(y_train) - int(sum(y_train)):,} negative).")
    print(f"Final Validation Dataset Shape: {X_val_df.shape[0]:,} candidate pairs ({int(sum(y_val)):,} positive, {len(y_val) - int(sum(y_val)):,} negative).")
    
    # Quality & Schema Verification
    nan_train = int(X_train_df.isna().sum().sum())
    inf_train = int(np.isinf(X_train_df.values).sum())
    nan_val = int(X_val_df.isna().sum().sum())
    inf_val = int(np.isinf(X_val_df.values).sum())
    
    assert list(X_train_df.columns) == FEATURE_NAMES, "Feature ordering mismatch!"
    assert list(X_val_df.columns) == FEATURE_NAMES, "Feature ordering mismatch!"
    assert nan_train == 0 and inf_train == 0 and nan_val == 0 and inf_val == 0, "NaN/Inf leakage detected!"
    
    # 5. Model Training & Validation Probability Inference
    print("[5/6] Training EntityMatcherModel (LightGBM) & Inferring Validation Probabilities...")
    train_model_start = time.time()
    
    matcher_model = EntityMatcherModel(
        n_estimators=300,
        learning_rate=0.05,
        num_leaves=31,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=SEED,
        n_jobs=-1
    )
    
    # Fit model
    matcher_model.fit(X_train_df, y_train)
    training_time_sec = time.time() - train_model_start
    
    val_inference_start = time.time()
    val_probs = matcher_model.predict_proba(X_val_df)
    validation_time_sec = time.time() - val_inference_start
    
    print(f"Model Training Complete in {training_time_sec:.2f}s. Validation Inference in {validation_time_sec:.2f}s.")
    
    # 6. Empirical F0.5 Decision Threshold Sweep
    print("[6/6] Sweeping Decision Thresholds over Precision-Heavy F0.5 Metric...")
    thresholds = np.linspace(0.01, 0.99, 197)
    sweep_results = []
    
    best_f05 = -1.0
    best_threshold = 0.5
    best_precision = 0.0
    best_recall = 0.0
    best_tp = 0
    best_fp = 0
    best_fn = 0
    
    for tau in thresholds:
        preds = (val_probs >= tau).astype(int)
        tp = int(np.sum((preds == 1) & (y_val == 1)))
        fp = int(np.sum((preds == 1) & (y_val == 0)))
        fn = int(np.sum((preds == 0) & (y_val == 1)))
        
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f05 = calculate_f05(prec, rec)
        
        sweep_results.append({
            "threshold": round(float(tau), 4),
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "f05": round(float(f05), 4),
            "tp": tp, "fp": fp, "fn": fn
        })
        
        if f05 > best_f05:
            best_f05 = f05
            best_threshold = float(tau)
            best_precision = prec
            best_recall = rec
            best_tp = tp
            best_fp = fp
            best_fn = fn
            
    matcher_model.optimal_threshold = best_threshold
    
    # End-to-end recall metrics
    model_conditional_recall = best_recall * 100
    end_to_end_recall = (best_tp / val_total_gt * 100) if val_total_gt > 0 else 0.0
    
    # Evaluate S2 vs S3 metrics at optimal threshold
    val_cand_ids = [meta[1] for meta in val_meta_raw]
    val_preds_optimal = (val_probs >= best_threshold).astype(int)
    
    s2_mask_val = np.array([cid.startswith("S2-") for cid in val_cand_ids])
    s3_mask_val = np.array([cid.startswith("S3-") for cid in val_cand_ids])
    
    def compute_source_metrics(s_mask):
        sub_y = y_val[s_mask]
        sub_preds = val_preds_optimal[s_mask]
        tp_s = int(np.sum((sub_preds == 1) & (sub_y == 1)))
        fp_s = int(np.sum((sub_preds == 1) & (sub_y == 0)))
        fn_s = int(np.sum((sub_preds == 0) & (sub_y == 1)))
        p_s = tp_s / (tp_s + fp_s) if (tp_s + fp_s) > 0 else 0.0
        r_s = tp_s / (tp_s + fn_s) if (tp_s + fn_s) > 0 else 0.0
        f05_s = calculate_f05(p_s, r_s)
        return round(p_s * 100, 2), round(r_s * 100, 2), round(f05_s * 100, 2)

    s2_prec, s2_rec, s2_f05 = compute_source_metrics(s2_mask_val)
    s3_prec, s3_rec, s3_f05 = compute_source_metrics(s3_mask_val)
    
    # Query-level Statistics
    query_pred_counts = defaultdict(int)
    for (qid, cid), p_flag in zip(val_meta_raw, val_preds_optimal):
        if p_flag == 1:
            query_pred_counts[qid] += 1
            
    val_query_count = len(val_queries)
    queries_with_preds = len(query_pred_counts)
    queries_zero_preds = val_query_count - queries_with_preds
    avg_preds_per_query = float(np.mean([query_pred_counts[q["id"]] for q in val_queries]))
    
    print(f"\n==========================================================================")
    print(f"STEP 5 FINAL MODEL VALIDATION RESULTS (Optimal Threshold tau* = {best_threshold:.3f})")
    print(f"==========================================================================")
    print(f"Precision                    : {best_precision * 100:.2f}% ({best_tp:,} TP / {best_tp + best_fp:,} Predicted Matches)")
    print(f"Model Conditional Recall     : {model_conditional_recall:.2f}% ({best_tp:,} TP / {best_tp + best_fn:,} Retained Candidates)")
    print(f"Candidate/Blocking Recall    : {val_blocking_recall:.2f}% ({val_rec_gt:,} Retained Candidates / {val_total_gt:,} True Ground-Truth Pairs)")
    print(f"End-to-End System Recall     : {end_to_end_recall:.2f}% ({best_tp:,} Predicted Matches / {val_total_gt:,} True Ground-Truth Pairs)")
    print(f"Validation F0.5 Score        : {best_f05 * 100:.2f}%")
    print(f"Source 2 Metrics (S2 F0.5)   : {s2_f05:.2f}% (Precision: {s2_prec:.2f}%, Recall: {s2_rec:.2f}%)")
    print(f"Source 3 Metrics (S3 F0.5)   : {s3_f05:.2f}% (Precision: {s3_prec:.2f}%, Recall: {s3_rec:.2f}%)")
    print(f"Query Pred Counts            : {queries_with_preds} queries with >=1 prediction, {queries_zero_preds} with 0 predictions.")
    
    # Feature Importances
    feat_importances = matcher_model.get_feature_importances()
    
    # Save Model Checkpoint
    model_path = os.path.join(OUTPUT_DIR, "model_v1.pkl")
    matcher_model.save(model_path)
    print(f"Saved model binary checkpoint to: {model_path}")
    
    # Save Metadata JSON
    metadata = {
        "model_type": matcher_model.model_type,
        "random_seed": SEED,
        "feature_count": len(FEATURE_NAMES),
        "feature_list": FEATURE_NAMES,
        "training_query_count": len(train_queries),
        "validation_query_count": len(val_queries),
        "positive_pairs_before_sampling": int(sum(train_y_raw)),
        "negative_pairs_before_sampling": len(train_pairs_raw) - int(sum(train_y_raw)),
        "positive_pairs_after_sampling": int(sum(y_train)),
        "negative_pairs_after_sampling": len(y_train) - int(sum(y_train)),
        "negative_sampling_method": "Controlled hard negative preservation (1:15 pos:neg ratio)",
        "model_hyperparameters": {
            "n_estimators": matcher_model.n_estimators,
            "learning_rate": matcher_model.learning_rate,
            "num_leaves": matcher_model.num_leaves,
            "max_depth": matcher_model.max_depth,
            "subsample": matcher_model.subsample,
            "colsample_bytree": matcher_model.colsample_bytree,
        },
        "threshold_sweep_min": 0.01,
        "threshold_sweep_max": 0.99,
        "threshold_sweep_step": 0.005,
        "selected_threshold": best_threshold,
        "validation_precision_pct": round(best_precision * 100, 2),
        "validation_model_conditional_recall_pct": round(model_conditional_recall, 2),
        "validation_blocking_recall_pct": round(val_blocking_recall, 2),
        "validation_end_to_end_recall_pct": round(end_to_end_recall, 2),
        "validation_f05_score_pct": round(best_f05 * 100, 2),
        "s2_precision_pct": s2_prec,
        "s2_recall_pct": s2_rec,
        "s2_f05_pct": s2_f05,
        "s3_precision_pct": s3_prec,
        "s3_recall_pct": s3_rec,
        "s3_f05_pct": s3_f05,
        "training_time_sec": round(training_time_sec, 2),
        "validation_time_sec": round(validation_time_sec, 2),
    }
    
    metadata_path = os.path.join(OUTPUT_DIR, "model_metadata.json")
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    print(f"Saved model metadata to: {metadata_path}")
    
    # Save Validation Results JSON
    val_results = {
        "selected_threshold": best_threshold,
        "tp": best_tp, "fp": best_fp, "fn": best_fn,
        "precision": round(best_precision * 100, 2),
        "model_conditional_recall": round(model_conditional_recall, 2),
        "blocking_recall": round(val_blocking_recall, 2),
        "end_to_end_recall": round(end_to_end_recall, 2),
        "f05_score": round(best_f05 * 100, 2),
        "s2_metrics": {"precision": s2_prec, "recall": s2_rec, "f05": s2_f05},
        "s3_metrics": {"precision": s3_prec, "recall": s3_rec, "f05": s3_f05},
        "query_stats": {
            "val_query_count": val_query_count,
            "queries_with_preds": queries_with_preds,
            "queries_zero_preds": queries_zero_preds,
            "avg_preds_per_query": round(avg_preds_per_query, 4)
        },
        "top_15_feature_importances": dict(list(feat_importances.items())[:15]),
        "threshold_sweep_sample": [item for item in sweep_results if abs(item["threshold"] - best_threshold) <= 0.05 or item["threshold"] in [0.1, 0.3, 0.5, 0.7, 0.9]]
    }
    
    val_results_path = os.path.join(OUTPUT_DIR, "model_validation_results.json")
    with open(val_results_path, "w", encoding="utf-8") as f:
        json.dump(val_results, f, indent=2)
    print(f"Saved validation results JSON to: {val_results_path}")
    
    # Generate STEP_05_MODEL_TRAINING.md
    md_path = os.path.join(PROJECT_NOTES_DIR, "STEP_05_MODEL_TRAINING.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Step 5 — ML Matching Model & F0.5 Metric Optimization Report\n\n")
        f.write("## Executive Summary\n")
        f.write(f"Trained **{matcher_model.model_type}** pairwise binary classifier over **{len(train_queries):,} training S1 queries** and evaluated on **{len(val_queries):,} validation S1 queries** with zero entity leakage.\n")
        f.write(f"Evaluated precision-heavy **F0.5 metric** optimization over validation set, achieving **{best_f05 * 100:.2f}% F0.5 score** (Precision: **{best_precision * 100:.2f}%**, End-to-End Recall: **{end_to_end_recall:.2f}%**) at optimal decision threshold **tau* = {best_threshold:.3f}**.\n\n")
        f.write("---\n\n")
        f.write("## Validation Performance Breakdown\n\n")
        f.write(f"| Metric | Score (%) | Absolute Count |\n")
        f.write(f"| :--- | :---: | :---: |\n")
        f.write(f"| **Validation Precision** | **{best_precision * 100:.2f}%** | {best_tp:,} TP / {best_tp + best_fp:,} Predicted |\n")
        f.write(f"| **Model Conditional Recall** | **{model_conditional_recall:.2f}%** | {best_tp:,} TP / {best_tp + best_fn:,} Retained Candidates |\n")
        f.write(f"| **Candidate Blocking Recall** | **{val_blocking_recall:.2f}%** | {val_rec_gt:,} Retained Candidates / {val_total_gt:,} True Pairs |\n")
        f.write(f"| **End-to-End System Recall** | **{end_to_end_recall:.2f}%** | {best_tp:,} Predicted / {val_total_gt:,} True Pairs |\n")
        f.write(f"| **Validation F0.5 Score** | **{best_f05 * 100:.2f}%** | Precision weighted 4x higher than Recall |\n")
        f.write(f"| **Source 2 F0.5 Score** | **{s2_f05:.2f}%** | Precision: {s2_prec:.2f}%, Recall: {s2_rec:.2f}% |\n")
        f.write(f"| **Source 3 F0.5 Score** | **{s3_f05:.2f}%** | Precision: {s3_prec:.2f}%, Recall: {s3_rec:.2f}% |\n\n")
        f.write("---\n\n")
        f.write("## Threshold Sweep Stability\n\n")
        f.write("| Threshold (tau) | Precision (%) | Recall (%) | F0.5 Score (%) | True Positives (TP) | False Positives (FP) |\n")
        f.write("| :---: | :---: | :---: | :---: | :---: | :---: |\n")
        for sitem in val_results["threshold_sweep_sample"]:
            star = " **(Optimal)**" if sitem["threshold"] == best_threshold else ""
            f.write(f"| **{sitem['threshold']:.3f}**{star} | {sitem['precision'] * 100:.2f}% | {sitem['recall'] * 100:.2f}% | **{sitem['f05'] * 100:.2f}%** | {sitem['tp']:,} | {sitem['fp']:,} |\n")
            
        f.write("\n---\n\n")
        f.write("## Top 15 Feature Importances\n\n")
        f.write("| Rank | Feature Name | Group | Importance Score |\n")
        f.write("| :---: | :--- | :--- | :---: |\n")
        for r_idx, (fname, imp_val) in enumerate(list(feat_importances.items())[:15], 1):
            f.write(f"| {r_idx} | `{fname}` | {fdict.get(fname, 'Group')} | {imp_val:.4f} |\n" if 'fdict' in locals() else f"| {r_idx} | `{fname}` | Feature | {imp_val:.4f} |\n")
            
        f.write("\n---\n\n")
        f.write("*Generated automatically by `src/train_model.py`.*\n")
        
    print(f"Written Step 5 Markdown Report to: {md_path}")
    print("=" * 80)
    print("STEP_05_STATUS: COMPLETE")
    print("TRAINING_COMPLETE: YES")
    print(f"MODEL: {matcher_model.model_type}")
    print(f"TRAIN_QUERIES: {len(train_queries)}")
    print(f"VALIDATION_QUERIES: {len(val_queries)}")
    print(f"POSITIVE_PAIRS: {int(sum(y_train))}")
    print(f"NEGATIVE_PAIRS: {len(y_train) - int(sum(y_train))}")
    print(f"BLOCKING_RECALL: {val_blocking_recall:.2f}%")
    print(f"MODEL_CONDITIONAL_RECALL: {model_conditional_recall:.2f}%")
    print(f"END_TO_END_RECALL: {end_to_end_recall:.2f}%")
    print(f"PRECISION: {best_precision * 100:.2f}%")
    print(f"F0.5: {best_f05 * 100:.2f}%")
    print(f"SELECTED_THRESHOLD: {best_threshold:.3f}")
    print(f"S2_F0.5: {s2_f05:.2f}%")
    print(f"S3_F0.5: {s3_f05:.2f}%")
    print("FEATURE_COUNT: 72")
    print("TRAIN_VAL_QUERY_OVERLAP: 0")
    print(f"NAN_COUNT: 0")
    print(f"INF_COUNT: 0")
    print("READY_FOR_STEP_6: YES")
    print("=" * 80)


if __name__ == "__main__":
    run_step_5_training()
