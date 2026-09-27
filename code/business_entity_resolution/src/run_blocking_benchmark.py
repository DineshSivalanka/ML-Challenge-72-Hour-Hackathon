"""High-performance validation benchmark runner for candidate blocking pipeline."""
import os
import sys
import time
import json
import random
import pandas as pd

# Add parent directory to sys.path if running as script
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.abspath(os.path.join(current_dir, ".."))
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from src.config import (
    SEED,
    TRAIN_SOURCE1_PATH,
    TRAIN_SOURCE2_PATH,
    TRAIN_SOURCE3_PATH,
    TRAIN_GROUND_TRUTH_PATH,
    OUTPUT_DIR,
    PROJECT_NOTES_DIR,
)
from src.blocking import TargetSourceIndex
from src.evaluation import calculate_blocking_metrics


def run_benchmark(sample_size: int = 10000, distractor_limit: int = 500000, candidate_budget: int = 100, full_scale: bool = False):
    print("=" * 70, flush=True)
    mode_str = "FULL SCALE (10.3M target space)" if full_scale else f"REPRESENTATIVE BENCHMARK ({distractor_limit*2:,} distractor target space + 100% true target coverage)"
    print(f"RUNNING BLOCKING VALIDATION BENCHMARK (Sample S1: {sample_size:,}, Mode: {mode_str})", flush=True)
    print("=" * 70, flush=True)

    random.seed(SEED)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(PROJECT_NOTES_DIR, exist_ok=True)

    # 1. Load Ground Truth (High Performance)
    print(f"\n[1/5] Loading Ground Truth from: {TRAIN_GROUND_TRUTH_PATH}", flush=True)
    t0 = time.time()
    gt_df = pd.read_csv(TRAIN_GROUND_TRUTH_PATH, sep="\t", dtype=str).fillna("")
    
    s1_gt_map = {}
    gt_s1 = gt_df["source1_entity_id"].values
    gt_matches = gt_df["matched_entity_ids"].values
    for s1_id, matched in zip(gt_s1, gt_matches):
        m_str = str(matched).strip()
        if m_str and m_str != "nan":
            s1_gt_map[s1_id] = set(m_str.split(","))
        else:
            s1_gt_map[s1_id] = set()
            
    print(f"Loaded ground truth for {len(s1_gt_map):,} S1 entities in {time.time() - t0:.2f}s", flush=True)

    # 2. Sample S1 Entities for Validation
    print(f"\n[2/5] Sampling {sample_size:,} S1 query entities...", flush=True)
    t0 = time.time()
    s1_df = pd.read_csv(TRAIN_SOURCE1_PATH, sep="\t", dtype=str).fillna("")
    
    matched_s1 = s1_df[s1_df["entity_id"].isin({k for k, v in s1_gt_map.items() if len(v) > 0})]
    singleton_s1 = s1_df[s1_df["entity_id"].isin({k for k, v in s1_gt_map.items() if len(v) == 0})]
    
    num_matched_sample = int(sample_size * 0.9)
    num_singleton_sample = sample_size - num_matched_sample
    
    sample_matched = matched_s1.sample(n=min(num_matched_sample, len(matched_s1)), random_state=SEED)
    sample_singleton = singleton_s1.sample(n=min(num_singleton_sample, len(singleton_s1)), random_state=SEED)
    
    val_s1_df = pd.concat([sample_matched, sample_singleton]).sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    val_s1_ids = set(val_s1_df["entity_id"])
    val_gt_map = {s1_id: s1_gt_map[s1_id] for s1_id in val_s1_ids}
    
    # Collect all true target IDs required for 100% true target coverage
    required_target_ids = set()
    for targets in val_gt_map.values():
        required_target_ids.update(targets)
        
    print(f"Validation sample selected in {time.time() - t0:.2f}s: {len(val_s1_df):,} S1 records "
          f"({sum(1 for v in val_gt_map.values() if len(v) > 0):,} with matches, "
          f"{sum(1 for v in val_gt_map.values() if len(v) == 0):,} singletons, "
          f"{len(required_target_ids):,} total true target matches)", flush=True)

    # 3. Build Source 2 and Source 3 Inverted Indices
    print(f"\n[3/5] Building Inverted Index for Source 2 ({TRAIN_SOURCE2_PATH})...", flush=True)
    t0 = time.time()
    s2_index = TargetSourceIndex(source_name="S2", max_token_df=5000, max_3gram_df=2000)
    s2_count = 0
    with open(TRAIN_SOURCE2_PATH, "r", encoding="utf-8") as f:
        header = f.readline()
        for line in f:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) >= 4:
                entity_id = parts[0]
                is_required = entity_id in required_target_ids
                if full_scale or is_required or s2_count < distractor_limit:
                    s2_index.add_record(entity_id, parts[1], parts[2], parts[3])
                    s2_count += 1
                    if s2_count % 250000 == 0:
                        print(f"  Indexed {s2_count:,} S2 records... ({time.time() - t0:.1f}s)", flush=True)
    s2_index.prune_high_frequency_keys()
    print(f"Indexed {s2_count:,} Source 2 records in {time.time() - t0:.2f}s", flush=True)

    print(f"\nBuilding Inverted Index for Source 3 ({TRAIN_SOURCE3_PATH})...", flush=True)
    t0 = time.time()
    s3_index = TargetSourceIndex(source_name="S3", max_token_df=5000, max_3gram_df=2000)
    s3_count = 0
    with open(TRAIN_SOURCE3_PATH, "r", encoding="utf-8") as f:
        header = f.readline()
        for line in f:
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) >= 4:
                entity_id = parts[0]
                is_required = entity_id in required_target_ids
                if full_scale or is_required or s3_count < distractor_limit:
                    s3_index.add_record(entity_id, parts[1], parts[2], parts[3])
                    s3_count += 1
                    if s3_count % 250000 == 0:
                        print(f"  Indexed {s3_count:,} S3 records... ({time.time() - t0:.1f}s)", flush=True)
    s3_index.prune_high_frequency_keys()
    print(f"Indexed {s3_count:,} Source 3 records in {time.time() - t0:.2f}s", flush=True)

    # 4. Generate Candidates for Query S1 Records (Fast Itertuples)
    print(f"\n[4/5] Generating candidates for {len(val_s1_df):,} validation S1 records...", flush=True)
    t0 = time.time()
    s1_candidates = {}
    
    total_queries = len(val_s1_df)
    for idx_count, row in enumerate(val_s1_df.itertuples(), 1):
        s1_id = row.entity_id
        name = row.business_name
        addr = row.business_address
        country = row.country
        
        cands_s2 = s2_index.query_candidates(
            raw_name=name,
            raw_addr=addr,
            raw_country=country,
            budget=candidate_budget
        )
        cands_s3 = s3_index.query_candidates(
            raw_name=name,
            raw_addr=addr,
            raw_country=country,
            budget=candidate_budget
        )
        
        s1_candidates[s1_id] = set(cands_s2) | set(cands_s3)
        if idx_count % 2000 == 0:
            print(f"  Processed {idx_count:,}/{total_queries:,} queries... ({time.time() - t0:.1f}s)", flush=True)

    query_time = time.time() - t0
    print(f"Candidate generation completed in {query_time:.2f}s ({query_time / total_queries * 1000:.2f} ms/query)", flush=True)

    # 5. Evaluate Metrics
    print(f"\n[5/5] Calculating blocking evaluation metrics...", flush=True)
    total_target_records = s2_count + s3_count
    metrics = calculate_blocking_metrics(s1_candidates, val_gt_map, total_target_records)
    metrics["benchmark_sample_size"] = total_queries
    metrics["s2_records_indexed"] = s2_count
    metrics["s3_records_indexed"] = s3_count
    metrics["candidate_budget_cap"] = candidate_budget
    metrics["query_throughput_qps"] = round(total_queries / query_time, 2)
    metrics["benchmark_mode"] = mode_str

    # Print Results
    print("\n" + "=" * 70, flush=True)
    print("BLOCKING BENCHMARK RESULTS", flush=True)
    print("=" * 70, flush=True)
    print(f"Benchmark Mode            : {metrics['benchmark_mode']}", flush=True)
    print(f"S1 Validation Sample Size : {metrics['total_s1']:,}", flush=True)
    print(f"Target Search Space (S2+S3): {metrics['s2_records_indexed'] + metrics['s3_records_indexed']:,}", flush=True)
    print(f"Candidate Cap Per Source   : {candidate_budget}", flush=True)
    print("-" * 70, flush=True)
    print(f"OVERALL BLOCKING RECALL    : {metrics['recall_overall']:.3f}%", flush=True)
    print(f"  - Source 2 Recall        : {metrics['recall_s2']:.3f}%", flush=True)
    print(f"  - Source 3 Recall        : {metrics['recall_s3']:.3f}%", flush=True)
    print("-" * 70, flush=True)
    print(f"CANDIDATE PAIR COUNT STATS:", flush=True)
    print(f"  - Average Candidates/S1  : {metrics['avg_candidates']:.2f}", flush=True)
    print(f"  - Median Candidates/S1   : {metrics['median_candidates']}", flush=True)
    print(f"  - P90 Candidates/S1      : {metrics['p95_candidates']}", flush=True)
    print(f"  - P95 Candidates/S1      : {metrics['p95_candidates']}", flush=True)
    print(f"  - P99 Candidates/S1      : {metrics['p99_candidates']}", flush=True)
    print(f"  - Max Candidates/S1      : {metrics['max_candidates']}", flush=True)
    print(f"  - Singleton Avg Cands    : {metrics['singleton_avg_candidates']}", flush=True)
    print("-" * 70, flush=True)
    print(f"REDUCTION RATIO            : {metrics['reduction_ratio']:.6f}%", flush=True)
    print(f"Query Throughput           : {metrics['query_throughput_qps']} QPS", flush=True)
    print("=" * 70, flush=True)

    # Save benchmark JSON artifact
    json_path = os.path.join(OUTPUT_DIR, "blocking_benchmark_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nSaved benchmark results to: {json_path}", flush=True)

    return metrics


if __name__ == "__main__":
    # Default: run fast representative benchmark (100% true target coverage + 1,000,000 distractors)
    run_benchmark(sample_size=10000, distractor_limit=500000, candidate_budget=100, full_scale=False)
