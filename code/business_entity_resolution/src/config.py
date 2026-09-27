"""Configuration constants and paths for Business Entity Resolution."""
import os

SEED = 42

WORKSPACE_DIR = r"d:\dinesh\AMAZON\AmazonMLChallenge2026"
STUDENT_RESOURCE_DIR = os.path.join(WORKSPACE_DIR, "student_resource")
DATASET_DIR = os.path.join(STUDENT_RESOURCE_DIR, "dataset")

TRAIN_SOURCE1_PATH = os.path.join(DATASET_DIR, "train", "train_source1.tsv")
TRAIN_SOURCE2_PATH = os.path.join(DATASET_DIR, "train", "train_source2.tsv")
TRAIN_SOURCE3_PATH = os.path.join(DATASET_DIR, "train", "train_source3.tsv")
TRAIN_GROUND_TRUTH_PATH = os.path.join(DATASET_DIR, "train", "train_ground_truth.tsv")

TEST_SOURCE1_PATH = os.path.join(DATASET_DIR, "test", "test_source1.tsv")
TEST_SOURCE2_PATH = os.path.join(DATASET_DIR, "test", "test_source2.tsv")
TEST_SOURCE3_PATH = os.path.join(DATASET_DIR, "test", "test_source3.tsv")

OUTPUT_DIR = os.path.join(WORKSPACE_DIR, "output")
PROJECT_NOTES_DIR = os.path.join(WORKSPACE_DIR, "project_notes")
EDA_DIR = os.path.join(PROJECT_NOTES_DIR, "eda")
