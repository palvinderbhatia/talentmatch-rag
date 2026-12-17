"""Step 4c: measure how well retrieval finds jobs that worked out for people.

    uv run python -m jobrag.evaluate
    uv run python -m jobrag.evaluate --rerank   # also try the cross-encoder (slow: 200 candidates)

Ground truth: the applications that went well (shortlisted, interview, hired). For each
such candidate we rank all 2,000 jobs from their resume and ask where their good jobs
landed.

- Recall@10: share of a candidate's good jobs that appear in their top 10.
- Recall@50: the same for the top 50.
- MRR: 1 / rank of the first good job, averaged (1.0 = always first, 0.1 = tenth).

Filters are switched off here: many of these jobs have closed since, and the question
is how well the ranking orders jobs, not which ones are still open.

Ranking methods compared:
- random: the floor.
- role family: jobs of the candidate's own role family first, random within it.
- skill overlap: count of the job's required skills found in the resume.
- role + skills: role family first, then skill overlap.
- embedding: best chunk similarity (exact search over all vectors), with variants for
  which sections are searched and whether the BGE query instruction is used.
- embedding + skills: what retrieve.py does. Shortlist the POOL most similar jobs,
  re-rank them by similarity + w * skill coverage. The weight w is swept on a "tune"
  half of the candidates and reported on the other, "test" half, so the chosen value
  is not graded on the data that picked it.

Caveat: these applications came from a platform whose recommender ("role_match_v0")
showed people jobs of their own role family, so role family is favoured by how the
data was collected.
"""

from __future__ import annotations

import argparse
import time
from collections import defaultdict

import numpy as np
import pandas as pd

from . import config
from .resume import load_candidates, load_resumes, query_text
from fastembed.rerank.cross_encoder import TextCrossEncoder

from .retrieve import (CROSS_ENCODERS, DEFAULT_CROSS_ENCODER, FIT_SECTIONS, POOL, RERANK_POOL,
                       SKILL_WEIGHT, Recommender)

GOOD = {"shortlisted", "interview", "hired"}
SEED = 0
RERANK_SAMPLE = 200  # candidates for the cross-encoder check (about 1 s each)
WEIGHTS = [0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.5]


def load_ground_truth() -> dict[str, set[str]]:
    """Map each candidate to the jobs where their application went well."""
    a = pd.read_parquet(config.DATASET_DIR / "public" / "applications.parquet")
    a = a[a.status.isin(GOOD)]
    truth = defaultdict(set)
    for c, j in zip(a.candidate_id, a.job_id):
        truth[c].add(j)
    return dict(truth)


def metrics(rankings: dict[str, list[str]], truth: dict[str, set[str]]) -> dict[str, float]:
    """Recall@10, Recall@50 and MRR of ranked job lists against the good jobs."""
    r10, r50, rr = [], [], []
    for c, ranked in rankings.items():
        good = truth[c]
        r10.append(len(good & set(ranked[:10])) / len(good))
        r50.append(len(good & set(ranked[:50])) / len(good))
        first = next((i for i, j in enumerate(ranked, 1) if j in good), None)
        rr.append(1 / first if first else 0.0)
    return {"R@10": np.mean(r10), "R@50": np.mean(r50), "MRR": np.mean(rr)}


def rank_by(scores: np.ndarray, job_ids: list[str], rng: np.random.Generator) -> list[str]:
    """Job ids sorted by score, highest first, ties broken at random."""
    order = np.lexsort((rng.random(len(scores)), -scores))
    return [job_ids[i] for i in order]


def embedding_scores(rec: Recommender, qvecs: np.ndarray, sections: list[str] | None,
                     job_ids: list[str]) -> np.ndarray:
    """Exact search: each job's best chunk similarity, for every query. Shape (queries, jobs)."""
    where = {"section": {"$in": sections}} if sections else None
    res = rec.collection.get(where=where, include=["embeddings", "metadatas"])
    vecs = np.array(res["embeddings"])
    col = {j: i for i, j in enumerate(job_ids)}
    owner = np.array([col[m["job_id"]] for m in res["metadatas"]])
    sims = qvecs @ vecs.T                                   # cosine, vectors are unit length
    out = np.full((len(qvecs), len(job_ids)), -1.0)
    for q in range(len(qvecs)):
        np.maximum.at(out[q], owner, sims[q])               # best chunk per job
    return out


def rerank(sims: np.ndarray, cov: np.ndarray, w: float, job_ids: list[str]) -> list[str]:
    """retrieve.py's ranking: top POOL jobs by similarity, re-ranked by sim + w * coverage."""
    order = np.argsort(-sims)
    pool, rest = order[:POOL], order[POOL:]
    pool = pool[np.argsort(-(sims[pool] + w * cov[pool]), kind="stable")]
    return [job_ids[i] for i in np.concatenate([pool, rest])]


def main() -> None:
    """Rank all jobs for every candidate with a good application, by each method, and compare."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rerank", nargs="?", const=DEFAULT_CROSS_ENCODER, choices=list(CROSS_ENCODERS),
                    help=f"also re-rank the top {RERANK_POOL} with a cross-encoder, on {RERANK_SAMPLE} candidates")
    args = ap.parse_args()
    truth = load_ground_truth()
    cands, resumes = load_candidates(), load_resumes()
    ids = sorted(truth)
    print(f"{len(ids)} candidates with {sum(map(len, truth.values()))} good applications")

    rec = Recommender()
    job_ids = sorted(rec.jobs)
    rng = np.random.default_rng(SEED)
    results: dict[str, dict] = {}

    # Structured baselines.
    resume_skills = {c: set(rec.matcher.extract_ids(resumes[c])) for c in ids}
    fam = np.array([rec.jobs[j].meta["role_family"] for j in job_ids])
    req = [rec.jobs[j].required_skills for j in job_ids]
    rankings = defaultdict(dict)
    for c in ids:
        same = (fam == cands[c].role_family).astype(float)
        overlap = np.array([len(r & resume_skills[c]) for r in req], dtype=float)
        rankings["random"][c] = rank_by(np.zeros(len(job_ids)), job_ids, rng)
        rankings["role family"][c] = rank_by(same, job_ids, rng)
        rankings["skill overlap"][c] = rank_by(overlap, job_ids, rng)
        rankings["role + skills"][c] = rank_by(same * 100 + overlap, job_ids, rng)

    # Embedding variants.
    texts = [query_text(resumes[c]) for c in ids]
    t = time.time()
    plain = rec.embed(texts)
    rec.instruction = True
    instructed = rec.embed(texts)
    rec.instruction = False
    print(f"Embedded {2 * len(ids)} queries in {time.time() - t:.1f}s")
    variants = {
        "embedding, all sections": (plain, None),
        "embedding, fit sections": (plain, FIT_SECTIONS),
        "embedding, fit + instruction": (instructed, FIT_SECTIONS),
        "embedding, raw resume (no cleaning)": (rec.embed([resumes[c] for c in ids]), FIT_SECTIONS),
    }
    for name, (qv, sections) in variants.items():
        scores = embedding_scores(rec, qv, sections, job_ids)
        for q, c in enumerate(ids):
            rankings[name][c] = rank_by(scores[q], job_ids, rng)
        if name == "embedding, fit sections":
            fit_scores = scores

    # Skill coverage per (candidate, job): share of the job's required skills in the resume.
    cov = np.array([[len(r & resume_skills[c]) / len(r) if r else 0.0 for r in req] for c in ids])
    for q, c in enumerate(ids):
        rankings[f"embedding + skills (w={SKILL_WEIGHT:g})"][c] = rerank(fit_scores[q], cov[q], SKILL_WEIGHT, job_ids)

    # Sweep the weight: tune on one half of the candidates, report on the other.
    shuffled = list(np.random.default_rng(SEED).permutation(ids))
    halves = {"tune": shuffled[: len(ids) // 2], "test": shuffled[len(ids) // 2:]}
    row = {c: q for q, c in enumerate(ids)}
    print(f"\nWeight sweep (top {POOL} by similarity, re-ranked by sim + w * coverage)")
    print(f"{'w':>6}" + "".join(f"{h + ' ' + m:>12}" for h in halves for m in ("R@10", "MRR")))
    for w in WEIGHTS:
        line = f"{w:>6g}"
        for half in halves.values():
            r = {c: rerank(fit_scores[row[c]], cov[row[c]], w, job_ids) for c in half}
            m = metrics(r, truth)
            line += f"{m['R@10']:>12.3f}{m['MRR']:>12.3f}"
        print(line)

    # Is the chosen weight's gain real? Paired bootstrap over candidates, all of them.
    def hit10(w: float) -> np.ndarray:
        """Per-candidate Recall@10 with weight w."""
        return np.array([len(truth[c] & set(rerank(fit_scores[q], cov[q], w, job_ids)[:10])) / len(truth[c])
                         for q, c in enumerate(ids)])
    diff = hit10(SKILL_WEIGHT) - hit10(0.0)
    boot = np.random.default_rng(SEED)
    means = [diff[boot.integers(0, len(diff), len(diff))].mean() for _ in range(2000)]
    lo, hi = np.percentile(means, [2.5, 97.5])
    print(f"w={SKILL_WEIGHT:g} vs w=0: Recall@10 {diff.mean():+.4f}, 95% interval [{lo:+.4f}, {hi:+.4f}]; "
          f"candidates better {(diff > 0).sum()}, worse {(diff < 0).sum()}")

    if args.rerank:
        # Same 200 candidates for both rows, so the comparison is like for like.
        ce = TextCrossEncoder(args.rerank)
        sample = sorted(np.random.default_rng(SEED).permutation(ids)[:RERANK_SAMPLE])
        current, reranked = {}, {}
        t = time.time()
        for c in sample:
            ranked = rankings[f"embedding + skills (w={SKILL_WEIGHT:g})"][c]
            head = ranked[:RERANK_POOL]
            texts = rec.job_texts(head)
            sc = np.array(list(ce.rerank(query_text(resumes[c]), [texts[j] for j in head])))
            current[c] = ranked
            reranked[c] = [head[i] for i in np.argsort(-sc, kind="stable")] + ranked[RERANK_POOL:]
        print(f"\nCross-encoder {args.rerank}, top {RERANK_POOL} of {len(sample)} candidates, "
              f"{(time.time() - t) / len(sample):.1f} s per candidate")
        for name, r in (("current ranking", current), ("cross-encoder re-ranked", reranked)):
            m = metrics(r, {c: truth[c] for c in sample})
            print(f"  {name:<26} R@10 {m['R@10']:.3f}  MRR {m['MRR']:.3f}")

    print(f"\n{'method':<38}{'R@10':>7}{'R@50':>7}{'MRR':>7}")
    for name, r in rankings.items():
        m = metrics(r, truth)
        results[name] = m
        print(f"{name:<38}{m['R@10']:>7.3f}{m['R@50']:>7.3f}{m['MRR']:>7.3f}")

    # Does Chroma's approximate index (HNSW) return the same top jobs as exact search?
    scores = embedding_scores(rec, plain[:300], FIT_SECTIONS, job_ids)
    overlap10 = []
    for q in range(300):
        exact = set(rank_by(scores[q], job_ids, rng)[:10])
        approx = {r.job_id for r in rec.search(plain[q], None, k=10, k_chunks=100)}
        overlap10.append(len(exact & approx) / 10)
    print(f"\nHNSW vs exact, top-10 jobs, 300 queries: mean overlap {np.mean(overlap10):.3f}, "
          f"worst {np.min(overlap10):.1f}, queries below 1.0: {sum(o < 1 for o in overlap10)}")


if __name__ == "__main__":
    main()
