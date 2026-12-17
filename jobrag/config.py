"""Paths and settings shared by every step."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Inputs, copied from TalentMatch (see data/source/SOURCES.md).
SOURCE_DIR = ROOT / "data" / "source" / "talentmatch"
DATASET = "small-seed42"  # or "tiny-seed42" (150 jobs) for quick experiments
DATASET_DIR = SOURCE_DIR / DATASET
TAXONOMY_PATH = SOURCE_DIR / "taxonomy" / "skills.json"
# Hand-made edits to jobs (rewritten descriptions, changed fields), applied in step 1.
EDITS_PATH = ROOT / "data" / "edits" / "job_edits.json"

# Outputs of this project
PROCESSED_DIR = ROOT / "data" / "processed" / DATASET
JOB_DOCS_PATH = PROCESSED_DIR / "job_docs.jsonl"   # step 1 output, human-readable
CHUNKS_PATH = PROCESSED_DIR / "chunks.jsonl"       # step 2 output
# step 3 output (Chroma). JOBRAG_VECTOR_DB points elsewhere, e.g. in the deployed web app.
VECTOR_DB_DIR = Path(os.environ.get("JOBRAG_VECTOR_DB", ROOT / ".vectordb" / DATASET))

# A portable copy of the index (chunk texts, metadata and vectors), small enough for git.
# The deployed app rebuilds Chroma from it at startup without re-embedding.
EXPORT_DIR = ROOT / "data" / "index" / DATASET

EMBED_MODEL = "BAAI/bge-small-en-v1.5"  # 384 dims, local, no API key (same as deal-rag)
COLLECTION = "job_chunks"
