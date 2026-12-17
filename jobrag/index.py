"""Step 3: embed the chunks and store them in a vector database (Chroma).

What happens:
1. Read the chunks written by step 2.
2. Embed each chunk's text with a local model (fastembed, BGE-small, 384 dims):
   tokenise (WordPiece, max 512 tokens) -> run the model (one vector per token) ->
   keep the [CLS] token's vector -> normalise it to length 1.
   In this fastembed version `passage_embed` and `query_embed` are the same call and
   add no prefix. BGE v1.5 suggests an optional instruction in front of short queries
   ("Represent this sentence for searching relevant passages: "); whether it helps
   here is something to measure in the retrieval step.
3. Save into a persistent Chroma collection. Each record holds
   id + vector + document (the chunk text) + metadata (the job's filter fields plus
   `section` and `job_id`). The collection uses cosine distance, the measure BGE was
   trained for.

One job now has about 8 records. A search returns chunks, so the caller groups them
by `job_id` to rank jobs (see `search_jobs`).

We pass our own vectors instead of letting Chroma embed, so the embedding step stays
visible and the same model is guaranteed for documents and queries. The collection is
created with embedding_function=None: otherwise Chroma attaches its own default model
(all-MiniLM), and a query sent as text would silently be embedded with a different
model than the documents.

Two ways to run it:
- Full rebuild: embed every chunk into an empty database (about 2 minutes).
      uv run python -m jobrag.index
- Sync: compare the chunks from step 2 with what is stored, and change only the jobs
  that differ (see `plan_sync` for the rules).
      uv run python -m jobrag.index --sync

For deployment, the stored index can be exported to a small portable copy and rebuilt
from it elsewhere, with no re-embedding (see `export_index` and `restore_index`):
      uv run python -m jobrag.index --export
      uv run python -m jobrag.index --restore
"""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
import time
from dataclasses import dataclass, field

import chromadb
import numpy as np
from fastembed import TextEmbedding

from . import config
from .chunk import CHUNKER_VERSION

BATCH = 256
PER_CHUNK_KEYS = {"section", "chunk_index", "content_hash"}  # everything else is per job


def load_chunks() -> list[dict]:
    """Read the chunks that step 2 wrote to JSONL, one dict per chunk."""
    with config.CHUNKS_PATH.open() as f:
        return [json.loads(line) for line in f]


def get_collection() -> chromadb.Collection:
    """Open the Chroma collection built by this step."""
    client = chromadb.PersistentClient(path=str(config.VECTOR_DB_DIR),
                                       settings=chromadb.Settings(anonymized_telemetry=False))
    return client.get_collection(config.COLLECTION, embedding_function=None)


def search_jobs(collection, model: TextEmbedding, query: str, where: dict | None = None,
                k_jobs: int = 5, k_chunks: int = 50) -> list[dict]:
    """Find the best jobs for a query: fetch the top chunks, then group them by job.

    A job's score is its best chunk's similarity, and the chunks that matched are kept
    so we can see why the job was picked.
    """
    q = next(iter(model.query_embed([query])))
    res = collection.query(query_embeddings=[q], n_results=k_chunks, where=where)
    jobs: dict[str, dict] = {}
    for meta, dist, doc in zip(res["metadatas"][0], res["distances"][0], res["documents"][0]):
        sim = 1 - dist
        job = jobs.setdefault(meta["job_id"], {"job_id": meta["job_id"], "title": meta["title"],
                                               "company": meta["company"], "score": sim, "hits": []})
        job["hits"].append((meta["section"], round(sim, 3), doc))
    return sorted(jobs.values(), key=lambda j: -j["score"])[:k_jobs]


def add_chunks(collection, model: TextEmbedding, chunks: list[dict]) -> None:
    """Embed chunks and add them to the collection in batches: id, vector, text, metadata."""
    for i in range(0, len(chunks), BATCH):
        batch = chunks[i : i + BATCH]
        vectors = list(model.passage_embed([c["text"] for c in batch], batch_size=BATCH))
        collection.add(
            ids=[c["id"] for c in batch],
            embeddings=vectors,
            documents=[c["text"] for c in batch],
            metadatas=[c["metadata"] for c in batch],
        )


def create_collection() -> chromadb.Collection:
    """A new, empty collection: cosine distance, our own vectors, model and chunker recorded."""
    client = chromadb.PersistentClient(path=str(config.VECTOR_DB_DIR),
                                       settings=chromadb.Settings(anonymized_telemetry=False))
    return client.create_collection(
        config.COLLECTION,
        embedding_function=None,
        configuration={"hnsw": {"space": "cosine"}},
        metadata={"embed_model": config.EMBED_MODEL, "chunker_version": CHUNKER_VERSION, "dataset": config.DATASET},
    )


def export_index() -> None:
    """Write the stored index to EXPORT_DIR: records.jsonl.gz (id, text, metadata) and vectors.npy.

    The vectors are read back from Chroma, not re-computed, so the copy is exactly what
    is indexed. About 27 MB in all, against 87 MB for Chroma's own files.
    """
    collection = get_collection()
    res = collection.get(include=["documents", "metadatas", "embeddings"])
    order = np.argsort(res["ids"])  # stable file contents from run to run
    config.EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    with gzip.open(config.EXPORT_DIR / "records.jsonl.gz", "wt", compresslevel=9) as f:
        for i in order:
            f.write(json.dumps({"id": res["ids"][i], "text": res["documents"][i],
                                "metadata": res["metadatas"][i]}) + "\n")
    np.save(config.EXPORT_DIR / "vectors.npy", np.asarray(res["embeddings"], dtype=np.float32)[order])
    (config.EXPORT_DIR / "manifest.json").write_text(json.dumps(
        {"count": len(order), "embed_model": config.EMBED_MODEL, "chunker_version": CHUNKER_VERSION,
         "dataset": config.DATASET}, indent=2) + "\n")
    print(f"Exported {len(order)} chunks to {config.EXPORT_DIR.relative_to(config.ROOT)}")


def restore_index() -> None:
    """Build the Chroma collection from EXPORT_DIR, using the saved vectors (no embedding)."""
    manifest = json.loads((config.EXPORT_DIR / "manifest.json").read_text())
    if manifest["embed_model"] != config.EMBED_MODEL:
        raise SystemExit(f"Export was made with {manifest['embed_model']}, config says {config.EMBED_MODEL}.")
    with gzip.open(config.EXPORT_DIR / "records.jsonl.gz", "rt") as f:
        records = [json.loads(line) for line in f]
    vectors = np.load(config.EXPORT_DIR / "vectors.npy")
    assert len(records) == len(vectors) == manifest["count"], "export files disagree"
    shutil.rmtree(config.VECTOR_DB_DIR, ignore_errors=True)
    collection = create_collection()
    t = time.time()
    for i in range(0, len(records), 1000):
        batch = records[i : i + 1000]
        collection.add(ids=[r["id"] for r in batch], embeddings=vectors[i : i + 1000],
                       documents=[r["text"] for r in batch], metadatas=[r["metadata"] for r in batch])
    print(f"Restored {collection.count()} chunks into {config.VECTOR_DB_DIR} in {time.time() - t:.1f}s")


def rebuild() -> None:
    """Embed every chunk and rebuild the Chroma collection from scratch."""
    chunks = load_chunks()
    print(f"Loaded {len(chunks)} chunks from {config.CHUNKS_PATH}")

    # Rebuild from an empty folder: delete_collection leaves the old index files on disk.
    shutil.rmtree(config.VECTOR_DB_DIR, ignore_errors=True)
    collection = create_collection()
    t = time.time()
    add_chunks(collection, TextEmbedding(config.EMBED_MODEL), chunks)
    print(f"Embedded and stored {collection.count()} chunks with {config.EMBED_MODEL} in {time.time() - t:.1f}s")


# ---------------------------------------------------------------- incremental sync


@dataclass
class JobState:
    """What we know about one job: its chunk ids, its content hash and its filter fields."""

    ids: list[str] = field(default_factory=list)
    content_hash: str = ""
    meta: dict = field(default_factory=dict)


@dataclass
class SyncPlan:
    """Which jobs to add, re-embed, update in place or remove; the rest are unchanged."""

    add: list[str] = field(default_factory=list)
    reembed: list[str] = field(default_factory=list)
    update_meta: list[str] = field(default_factory=list)
    remove: list[str] = field(default_factory=list)
    unchanged: int = 0


def group_by_job(ids: list[str], metadatas: list[dict]) -> dict[str, JobState]:
    """Group chunk records by job_id, keeping the job-level fields once per job."""
    jobs: dict[str, JobState] = {}
    for id_, meta in zip(ids, metadatas):
        job = jobs.setdefault(meta["job_id"], JobState())
        job.ids.append(id_)
        job.content_hash = meta.get("content_hash", "")
        job.meta = {k: v for k, v in meta.items() if k not in PER_CHUNK_KEYS}
    return jobs


def plan_sync(stored: dict[str, JobState], new: dict[str, JobState]) -> SyncPlan:
    """Decide what to do per job by comparing the stored state with the new chunks.

    - job only in new                    -> add (embed its chunks)
    - job only in stored                 -> remove (delete its chunks)
    - content hash differs (text changed) -> re-embed: delete ALL its old chunks, add the
      new ones. Not upsert: chunk ids are positions (job#0, job#1, ...), and if the job
      now has fewer chunks, upsert would leave the old last ones behind.
    - same hash, different fields        -> update metadata in place; same text means the
      same vectors, so nothing is embedded
    - same hash, same fields             -> unchanged
    """
    plan = SyncPlan()
    for job_id, n in new.items():
        s = stored.get(job_id)
        if s is None:
            plan.add.append(job_id)
        elif s.content_hash != n.content_hash:
            plan.reembed.append(job_id)
        elif s.meta != n.meta:
            plan.update_meta.append(job_id)
        else:
            plan.unchanged += 1
    plan.remove = [j for j in stored if j not in new]
    return plan


def sync() -> None:
    """Bring the collection in line with chunks.jsonl, touching only the jobs that changed."""
    collection = get_collection()
    stored_with = collection.metadata or {}
    expected = {"embed_model": config.EMBED_MODEL, "chunker_version": CHUNKER_VERSION}
    if any(stored_with.get(k) != v for k, v in expected.items()):
        raise SystemExit(f"Index was built with {stored_with}, code expects {expected}: run a full rebuild.")

    t = time.time()
    existing = collection.get(include=["metadatas"])
    stored = group_by_job(existing["ids"], existing["metadatas"])
    chunks = load_chunks()
    new = group_by_job([c["id"] for c in chunks], [c["metadata"] for c in chunks])
    plan = plan_sync(stored, new)
    print(f"Compared {len(stored)} stored jobs with {len(new)} jobs from {config.CHUNKS_PATH.name} "
          f"in {time.time() - t:.2f}s")
    print(f"  unchanged: {plan.unchanged} | add: {plan.add} | re-embed: {plan.reembed} | "
          f"metadata only: {plan.update_meta} | remove: {plan.remove}")

    for job_id in plan.reembed + plan.update_meta:
        changed = sorted(k for k in stored[job_id].meta.keys() | new[job_id].meta.keys()
                         if stored[job_id].meta.get(k) != new[job_id].meta.get(k))
        print(f"  {job_id}: chunks {len(stored[job_id].ids)} -> {len(new[job_id].ids)}, "
              f"text {'changed' if job_id in plan.reembed else 'same'}, fields changed: {changed}")

    t = time.time()
    to_delete = [i for j in plan.remove + plan.reembed for i in stored[j].ids]
    if to_delete:
        collection.delete(ids=to_delete)
    to_embed = [c for c in chunks if c["job_id"] in set(plan.add + plan.reembed)]
    if to_embed:
        add_chunks(collection, TextEmbedding(config.EMBED_MODEL), to_embed)
    for job_id in plan.update_meta:
        job_chunks = [c for c in chunks if c["job_id"] == job_id]
        collection.update(ids=[c["id"] for c in job_chunks], metadatas=[c["metadata"] for c in job_chunks])
    print(f"Deleted {len(to_delete)} chunks, embedded {len(to_embed)}, updated metadata of "
          f"{sum(len(new[j].ids) for j in plan.update_meta)} in {time.time() - t:.2f}s. "
          f"Collection now holds {collection.count()} chunks.")


def main() -> None:
    """Full rebuild by default; --sync applies only the differences."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--sync", action="store_true", help="update only the jobs that changed")
    mode.add_argument("--export", action="store_true", help="write the index to a portable copy (data/index/)")
    mode.add_argument("--restore", action="store_true", help="rebuild the index from that copy, no embedding")
    args = parser.parse_args()
    if args.sync:
        sync()
    elif args.export:
        export_index()
    elif args.restore:
        restore_index()
    else:
        rebuild()


if __name__ == "__main__":
    main()
