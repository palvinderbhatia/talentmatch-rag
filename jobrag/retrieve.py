"""Step 4b: recommend jobs for a candidate, with their resume as the query.

    uv run python -m jobrag.retrieve cand_000001

The four stages:
1. Filter (exact, in Python): keep the jobs this person could actually take. Rules in
   `check_job`. A job that does not state a value (pay, notice period) is not rejected
   for it: Chroma's own `where` would drop records missing the key, which would
   silently remove 909 jobs that don't disclose pay.
2. Embed the query: the resume text from `resume.query_text`, one vector.
3. Search (Chroma): only among the eligible jobs (`job_id $in [...]`) and only in the
   sections that describe the work (FIT_SECTIONS). Benefits, hiring process, company
   blurb and work details say nothing about whether the person fits, and a resume
   that happens to mention "remote" or "health" should not match on them.
4. Shortlist: group the chunks by job; a job's similarity is its best chunk's. Keep
   the POOL most similar jobs.
5. Re-rank the shortlist by   similarity + SKILL_WEIGHT * skill coverage,
   where coverage is the share of the job's required skills found in the resume
   (0 to 1). The vector alone leans on the title ("Full Stack Developer" matches
   "Full Stack Developer" whatever the skills); coverage adds an exact check of the
   skills. SKILL_WEIGHT was chosen in evaluate.py on half the candidates and checked
   on the other half.
   Each result keeps the chunk that matched and the skills shared and missing, so it
   can say why it was picked.
6. Optional, off by default: a cross-encoder re-ranks the top RERANK_POOL jobs.
   A cross-encoder reads the resume and the job text together and outputs one score
   for the pair, instead of comparing two separately made vectors. It is much slower
   (every pair is a full model run), so it only sees the shortlist. On this data it
   made ranking worse (see CROSS_ENCODERS), so the default ranking does not use it.
       uv run python -m jobrag.retrieve cand_000001 --rerank

All job facts come from the index itself (the overview chunk's metadata and text), so
an edit synced into the index is what retrieval sees.
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass, field

import numpy as np
from fastembed import TextEmbedding
from fastembed.rerank.cross_encoder import TextCrossEncoder

from . import config
from .index import get_collection
from .resume import Candidate, load_candidates, load_resumes, query_text
from .skill_matcher import SkillMatcher

FIT_SECTIONS = ["overview", "role_summary", "responsibilities", "requirements", "nice_to_have"]
# BGE v1.5's optional instruction for short queries. Off by default: see evaluate.py.
QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
EXPERIENCE_SLACK = 1.0  # years short of a job's minimum we still show it for
RERANK_POOL = 30        # jobs the cross-encoder re-scores (about 1 s on a laptop CPU)
# Cross-encoders re-ranking the top 30: share of good jobs in the top 10 vs 0.092 without,
# and time per candidate. ms-marco and jina: all 909 candidates; bge: 200 (too slow for all).
# None beats the current ranking, so re-ranking is off by default.
CROSS_ENCODERS = {
    "Xenova/ms-marco-MiniLM-L-6-v2": "0.085 (-0.007, 95% [-0.027, +0.012]), 1.4 s",  # web search, 512 tokens
    "jinaai/jina-reranker-v1-tiny-en": "0.078 (-0.014, 95% [-0.033, +0.004]), 1.1 s",  # 8K tokens
    "BAAI/bge-reranker-base": "0.058 vs 0.081 on 200 candidates, 9.6 s",              # 512 tokens
}
DEFAULT_CROSS_ENCODER = "Xenova/ms-marco-MiniLM-L-6-v2"
MAX_QUERY_TOKENS = 480  # window size when a resume is longer than the model reads (512)
POOL = 50               # jobs shortlisted by the vector search before re-ranking
SKILL_WEIGHT = 0.02     # how much full skill coverage adds to the similarity (see evaluate.py):
                        # same Recall@10 gain as larger weights (+0.011), but the tightest
                        # 95% interval and fewest candidates made worse (18 better, 6 worse)


@dataclass
class JobInfo:
    """One job as the index stores it: its filter fields and its required skills."""

    id: str
    meta: dict
    required_skills: set[str]


@dataclass
class Result:
    """One recommended job, with the evidence for it."""

    job_id: str
    title: str
    company: str
    similarity: float
    best_section: str
    best_text: str
    coverage: float = 0.0
    score: float = 0.0  # similarity + SKILL_WEIGHT * coverage
    rerank_score: float | None = None  # cross-encoder score, when re-ranking is on
    shared_skills: list[str] = field(default_factory=list)
    missing_skills: list[str] = field(default_factory=list)


class Recommender:
    """Loads the model, the index and the job facts once; then answers many queries."""

    def __init__(self, instruction: bool = False, cross_encoder: str | None = None):
        """Open the collection, load the model(s), and read every job's facts from the index."""
        self.collection = get_collection()
        self.model = TextEmbedding(config.EMBED_MODEL)
        self.cross_encoder = TextCrossEncoder(cross_encoder) if cross_encoder else None
        self.matcher = SkillMatcher()
        self.instruction = instruction
        self.jobs = self._load_jobs()

    def _load_jobs(self) -> dict[str, JobInfo]:
        """Read each job's overview chunk: its metadata, and its 'Required skills:' line."""
        res = self.collection.get(where={"section": "overview"}, include=["metadatas", "documents"])
        jobs = {}
        for meta, doc in zip(res["metadatas"], res["documents"]):
            m = re.search(r"^Required skills: (.*)$", doc, re.M)
            skills = set(self.matcher.extract_ids(m.group(1))) if m else set()
            jobs[meta["job_id"]] = JobInfo(meta["job_id"], meta, skills)
        return jobs

    def embed(self, texts: list[str]) -> np.ndarray:
        """Embed resume texts as queries, with the BGE instruction if it is switched on."""
        if self.instruction:
            texts = [QUERY_INSTRUCTION + t for t in texts]
        return np.array(list(self.model.query_embed(texts)))

    def job_texts(self, job_ids: list[str]) -> dict[str, str]:
        """Each job's fit sections joined into one text, for the cross-encoder to read.

        The title line once, then overview, summary, responsibilities, requirements and
        nice-to-have in that order, without the repeated "<title> at <company> | ..." header.
        """
        res = self.collection.get(
            where={"$and": [{"job_id": {"$in": job_ids}}, {"section": {"$in": FIT_SECTIONS}}]},
            include=["documents", "metadatas"])
        parts: dict[str, list] = {}
        for doc, meta in zip(res["documents"], res["metadatas"]):
            order = (FIT_SECTIONS.index(meta["section"]), meta["chunk_index"])
            parts.setdefault(meta["job_id"], []).append((order, doc))
        texts = {}
        for jid, ps in parts.items():
            ps.sort()
            title = ps[0][1].split("\n", 1)[0].split(" | ")[0]
            texts[jid] = title + "\n" + "\n".join(doc.split("\n", 1)[1] for _, doc in ps)
        return texts

    def cross_rerank(self, query: str, results: list[Result]) -> list[Result]:
        """Score each (resume, job text) pair with the cross-encoder and sort by that score."""
        head, tail = results[:RERANK_POOL], results[RERANK_POOL:]
        texts = self.job_texts([r.job_id for r in head])
        scores = self.cross_encoder.rerank(query, [texts[r.job_id] for r in head])
        for r, sc in zip(head, scores):
            r.rerank_score = round(float(sc), 4)
        return sorted(head, key=lambda r: -r.rerank_score) + tail

    def eligible(self, cand: Candidate) -> tuple[list[str], dict[str, int]]:
        """The ids of jobs that pass every filter, and how many jobs each rule rejected."""
        ok, rejected = [], {}
        for job in self.jobs.values():
            reason = check_job(job.meta, cand)
            if reason:
                rejected[reason] = rejected.get(reason, 0) + 1
            else:
                ok.append(job.id)
        return ok, rejected

    def search(self, qvec: np.ndarray, job_ids: list[str] | None, k: int = 10,
               k_chunks: int = 100, sections: list[str] | None = FIT_SECTIONS) -> list[Result]:
        """Search chunks of the given jobs (None = all jobs) and rank jobs by their best chunk."""
        if job_ids is not None and not job_ids:
            return []
        conds = []
        if job_ids is not None:
            conds.append({"job_id": {"$in": job_ids}})
        if sections:
            conds.append({"section": {"$in": sections}})
        where = conds[0] if len(conds) == 1 else ({"$and": conds} if conds else None)
        res = self.collection.query(query_embeddings=[qvec], n_results=k_chunks, where=where,
                                    include=["metadatas", "documents", "distances"])
        best: dict[str, Result] = {}
        for meta, doc, dist in zip(res["metadatas"][0], res["documents"][0], res["distances"][0]):
            jid = meta["job_id"]
            if jid not in best:  # results come sorted, so the first chunk seen is the best
                sim = round(1 - dist, 4)
                best[jid] = Result(jid, meta["title"], meta["company"], sim, meta["section"], doc,
                                   score=sim)
        return list(best.values())[:k]

    def embed_query(self, text: str) -> np.ndarray:
        """One query vector for a resume of any length.

        The model reads at most 512 tokens. Our synthetic resumes fit; a real two-page
        resume may not, and everything past 512 tokens would be silently ignored. So a
        long resume is split into windows of about MAX_QUERY_TOKENS at line breaks, each
        window is embedded, and the vectors are averaged and re-normalised.
        """
        tok = self.model.model.tokenizer
        windows, current, size = [], [], 0
        for line in text.splitlines():
            n = len(tok.encode(line).ids)
            if current and size + n > MAX_QUERY_TOKENS:
                windows.append("\n".join(current))
                current, size = [], 0
            current.append(line)
            size += n
        windows.append("\n".join(current))
        vecs = self.embed(windows)
        v = vecs.mean(axis=0)
        return v / np.linalg.norm(v)

    def recommend(self, cand: Candidate, resume: str, k: int = 10) -> tuple[list[Result], dict]:
        """The whole retrieval step for one of the dataset's candidates (resume from the dataset)."""
        return self.recommend_query(cand, query_text(resume), k)

    def recommend_query(self, cand: Candidate, query: str, k: int = 10) -> tuple[list[Result], dict]:
        """Filter, embed, shortlist by vector, re-rank with skills, for an already-cleaned query text."""
        job_ids, rejected = self.eligible(cand)
        qvec = self.embed_query(query)
        # About 5 searchable chunks per job, so fetch enough chunks to cover POOL jobs.
        pool = self.search(qvec, job_ids, k=POOL, k_chunks=POOL * 6)
        resume_skills = set(self.matcher.extract_ids(query))
        for r in pool:
            need = self.jobs[r.job_id].required_skills
            r.shared_skills = sorted(need & resume_skills)
            r.missing_skills = sorted(need - resume_skills)
            r.coverage = skill_coverage(need, resume_skills)
            r.score = round(r.similarity + SKILL_WEIGHT * r.coverage, 4)
        pool.sort(key=lambda r: -r.score)
        if self.cross_encoder and pool:
            pool = self.cross_rerank(query, pool)
        stats = {"jobs": len(self.jobs), "eligible": len(job_ids), "rejected": rejected}
        return pool[:k], stats


def skill_coverage(required: set[str], resume_skills: set[str]) -> float:
    """Share of a job's required skills that the resume mentions; 0 if the job lists none."""
    return len(required & resume_skills) / len(required) if required else 0.0


def check_job(meta: dict, cand: Candidate) -> str | None:
    """Why this job is not possible for this candidate, or None if it is.

    Rules, in order:
    - closed: the job is no longer open.
    - experience: the job wants more than EXPERIENCE_SLACK years beyond what the
      candidate has. (Over-qualified candidates are not filtered; ranking handles that.)
    - location: an on-site or hybrid job in none of the candidate's cities, or a remote
      job for someone who is not open to remote. A job with no location listed is
      treated as "any location". A candidate with no cities gets no location filter.
    A candidate field left as None is not filtered on.
    - pay: the job states a maximum below what the candidate expects.
    - notice: the job states a maximum notice period shorter than the candidate's.
    """
    if meta.get("status") != "open":
        return "closed"
    if cand.years is not None and meta.get("min_exp", 0) > cand.years + EXPERIENCE_SLACK:
        return "experience"
    locations = set(filter(None, meta.get("locations", "").split(",")))
    if cand.cities:  # no cities given = no location filter
        if meta.get("work_mode") == "remote":
            if not cand.open_to_remote:
                return "location"
        elif locations and not (locations & cand.cities):
            return "location"
    if "max_ctc_lpa" in meta and cand.expected_ctc_lpa and meta["max_ctc_lpa"] < cand.expected_ctc_lpa:
        return "pay"
    if "max_notice_days" in meta and cand.notice_days is not None and cand.notice_days > meta["max_notice_days"]:
        return "notice"
    return None


def main() -> None:
    """Print one candidate's query text, the filter counts and the top recommendations."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("candidate_id")
    ap.add_argument("-k", type=int, default=10)
    ap.add_argument("--instruction", action="store_true", help="prepend the BGE query instruction")
    ap.add_argument("--rerank", nargs="?", const=DEFAULT_CROSS_ENCODER, choices=list(CROSS_ENCODERS),
                    help=f"re-rank the top {RERANK_POOL} with a cross-encoder (default model: %(const)s)")
    args = ap.parse_args()

    cand = load_candidates()[args.candidate_id]
    resume = load_resumes()[args.candidate_id]
    rec = Recommender(instruction=args.instruction, cross_encoder=args.rerank)
    results, stats = rec.recommend(cand, resume, k=args.k)

    print(f"== Query text ({len(query_text(resume))} chars, name/email/facts removed)\n")
    print(query_text(resume))
    print(f"\n== Filters: {cand.role_family}, {cand.years:g} yrs, cities {sorted(cand.cities)}, "
          f"remote {'ok' if cand.open_to_remote else 'no'}, expects {cand.expected_ctc_lpa} LPA, "
          f"notice {cand.notice_days} d")
    print(f"   {stats['eligible']} of {stats['jobs']} jobs eligible; rejected by rule: {stats['rejected']}")
    print(f"\n== Top {len(results)}")
    for i, r in enumerate(results, 1):
        m = rec.jobs[r.job_id].meta
        ce = f"cross-encoder {r.rerank_score:+.2f} | " if r.rerank_score is not None else ""
        print(f"\n{i:>2}. {ce}{r.score:.3f} = sim {r.similarity:.3f} + {SKILL_WEIGHT:g} x coverage {r.coverage:.2f}"
              f"\n    {r.title} at {r.company}  [{r.job_id}, {m['role_family']}, "
              f"{m['seniority']}, {m.get('min_exp', 0):g}+ yrs, {m['work_mode']}]")
        print(f"    best match: {r.best_section}: {r.best_text.splitlines()[1][:90]}")
        print(f"    skills shared: {', '.join(r.shared_skills) or '-'} | missing: {', '.join(r.missing_skills) or '-'}")


if __name__ == "__main__":
    main()
