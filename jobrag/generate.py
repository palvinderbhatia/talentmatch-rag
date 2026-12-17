"""Step 5: generation. An LLM explains the retrieved jobs to the candidate.

    uv run python -m jobrag.generate cand_000001             # calls the Claude API
    uv run python -m jobrag.generate cand_000001 --dry-run   # show the prompt, no call, no cost

Retrieval (step 4) decides WHICH jobs and in what order. Generation only explains them:
for each job, why it fits and what is missing, in plain language. The LLM does not
re-rank, and it may only use what it is given.

What the LLM gets (`build_sources`), every piece with an id it must cite:
- resume                the resume text from `resume.query_text` (no name, no email)
- candidate             the profile facts: experience, cities, remote, expected pay, notice
- job_X#facts           the job's facts: company, seniority, experience range, location,
                        work mode, pay and notice if stated
- job_X#match           the skill comparison retrieval already computed: required skills
                        found in the resume, and not found
- job_X#<n>             the job's chunks that describe the work (overview, summary,
                        responsibilities, requirements, nice-to-have), as stored in Chroma

What it returns: JSON in a fixed shape (`Recommendation`), enforced by the API's
structured outputs, so the code never parses free text.

Then `check_grounding` verifies the answer without another LLM call:
- every job is one we sent, in our order, each exactly once;
- every cited source id exists;
- every skill a claim names appears in the sources that claim cites;
- every number a claim states appears in the sources that claim cites.
A claim that fails is flagged in the output, not silently dropped.

Model and cost: Claude Opus 5.5 at low effort by default (`--model` and `--effort`
change them). About 3K input and 1-2K output tokens per candidate: roughly $0.03-0.05
on Opus 5.5 ($4 / $20 per million tokens), a fraction of a cent on Haiku 5.5. Each run
prints its token use and cost. The answer is saved to data/processed/<dataset>/generated/.

Credentials: the SDK reads ANTHROPIC_API_KEY from the environment.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from typing import Literal

import anthropic
from pydantic import BaseModel, Field

from . import config
from .process import load_skill_names
from .resume import Candidate, load_candidates, load_resumes, query_text
from .retrieve import FIT_SECTIONS, Recommender, Result

MODEL = "claude-opus-5-5"
EFFORT = "low"          # explaining 5 jobs is a simple task; raise it if answers are thin
K_JOBS = 5              # jobs to explain
MAX_TOKENS = 8000
# $ per million tokens (input, output), for the cost line printed after each call.
PRICES = {"claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5-5": (2.0, 10.0), "claude-haiku-5-5": (0.10, 0.50)}
OUT_DIR = config.PROCESSED_DIR / "generated"
FALLBACK_MODELS = {"claude-opus-5-5", "claude-sonnet-5-5"}

SYSTEM = """You explain job recommendations to a job seeker in India.

A search system has already picked and ordered the jobs. Your job is to explain each one
to the candidate: why it fits them, and what is missing or uncertain. You do not re-rank
or drop jobs. Explain every job you are given, in the order given.

Use only the sources provided. Each source has an id in square brackets. Every claim
must cite the ids of the sources that support it. If something is not in the sources,
do not say it: no guessing about salary, company culture, growth or anything else not
written there. If the sources do not state something (for example pay), you may say it
is not stated.

Be specific: name the actual skills, duties and facts. Talk to the candidate as "you".
Be honest about gaps: a missing required skill, experience below the job's range, a
location or pay mismatch. Keep each claim to one sentence.

fit is your overall judgement from the sources:
- strong: most required skills present and experience in range
- good: a reasonable match with a few gaps
- stretch: real gaps the candidate would need to close"""


class Claim(BaseModel):
    """One sentence about a job, with the ids of the sources that support it."""

    text: str
    sources: list[str] = Field(description="ids of the sources that support this claim")


class JobExplanation(BaseModel):
    """The explanation of one recommended job."""

    job_id: str
    fit: Literal["strong", "good", "stretch"]
    headline: str = Field(description="one line: the main reason this job fits")
    reasons: list[Claim] = Field(description="2-4 reasons the job fits the candidate")
    gaps: list[Claim] = Field(description="0-3 gaps or open questions; empty if none")


class Recommendation(BaseModel):
    """The whole answer: a short summary, then one explanation per job, in the order given."""

    summary: str = Field(description="2-3 sentences on what the recommended jobs have in common")
    jobs: list[JobExplanation]


def candidate_facts(cand: Candidate) -> str:
    """The profile facts the LLM may use, as plain text (no name or contact details).

    Facts the candidate did not give are written as "not given", so the LLM knows not
    to assume them.
    """
    def given(value, fmt):
        return "not given" if value is None or value == "" else fmt(value)
    lines = [f"Role family: {cand.role_family.replace('_', ' ')}"] if cand.role_family else []
    return "\n".join(lines + [
        f"Experience: {given(cand.years, lambda v: f'{v:g} years')}",
        f"Cities: {given(cand.cities and ', '.join(sorted(c.title() for c in cand.cities)), str)}",
        f"Open to remote: {'yes' if cand.open_to_remote else 'no'}",
        f"Expected pay: {given(cand.expected_ctc_lpa, lambda v: f'{v:g} LPA')}",
        f"Notice period: {given(cand.notice_days, lambda v: f'{v} days')}",
    ])


def job_facts(meta: dict) -> str:
    """A job's facts from its metadata, saying 'not stated' for what the job leaves out."""
    exp = f"{meta.get('min_exp', 0):g}-{meta['max_exp']:g} years" if "max_exp" in meta else f"{meta.get('min_exp', 0):g}+ years"
    pay = (f"{meta['min_ctc_lpa']:g}-{meta['max_ctc_lpa']:g} LPA" if "max_ctc_lpa" in meta else "not stated")
    notice = f"up to {meta['max_notice_days']:g} days" if "max_notice_days" in meta else "not stated"
    places = ", ".join(c.title() for c in meta.get("locations", "").split(",") if c) or "any"
    return (f"Title: {meta['title']}\nCompany: {meta['company']}\nSeniority: {meta['seniority']}\n"
            f"Experience wanted: {exp}\nLocations: {places}\nWork mode: {meta['work_mode']}\n"
            f"Pay: {pay}\nNotice period accepted: {notice}")


def build_sources(rec: Recommender, cand: Candidate, query: str, results: list[Result]) -> dict[str, str]:
    """Every source the LLM may cite, keyed by its id (see the module docstring).

    `query` is the cleaned resume text (`query_text` or `clean_uploaded`).
    """
    names = load_skill_names()
    nice = lambda ids: ", ".join(names.get(i, i) for i in ids) or "none"
    sources = {"resume": query, "candidate": candidate_facts(cand)}
    ids = [r.job_id for r in results]
    got = rec.collection.get(where={"$and": [{"job_id": {"$in": ids}}, {"section": {"$in": FIT_SECTIONS}}]},
                             include=["documents", "metadatas"])
    chunks: dict[str, list] = {}
    for cid, doc, meta in zip(got["ids"], got["documents"], got["metadatas"]):
        order = (FIT_SECTIONS.index(meta["section"]), meta["chunk_index"])
        chunks.setdefault(meta["job_id"], []).append((order, cid, doc))
    for r in results:
        sources[f"{r.job_id}#facts"] = job_facts(rec.jobs[r.job_id].meta)
        sources[f"{r.job_id}#match"] = (
            f"Required skills found in the resume: {nice(r.shared_skills)}\n"
            f"Required skills not found in the resume: {nice(r.missing_skills)}")
        for _, cid, doc in sorted(chunks.get(r.job_id, [])):
            sources[cid] = doc  # keeps the "<title> at <company> | <section>" first line
    return sources


def build_prompt(sources: dict[str, str], results: list[Result]) -> str:
    """The user message: the candidate's sources, then each job's sources, in ranked order."""
    parts = ["# The candidate", f"[resume]\n{sources['resume']}", f"[candidate]\n{sources['candidate']}",
             f"\n# The {len(results)} recommended jobs, best first"]
    for i, r in enumerate(results, 1):
        parts.append(f"\n## Job {i}: {r.job_id}")
        parts += [f"[{sid}]\n{text}" for sid, text in sources.items() if sid.startswith(r.job_id + "#")]
    parts.append("\nExplain each job to the candidate, citing source ids for every claim.")
    return "\n\n".join(parts)


class GenerationError(Exception):
    """The LLM call finished without a usable answer (declined, or cut off)."""


def call_llm(prompt: str, model: str, effort: str,
             api_key: str | None = None) -> tuple[Recommendation, anthropic.types.beta.BetaUsage, str]:
    """Send the prompt; return the parsed answer, the token usage and the model that answered.

    Uses structured outputs (`output_format`) so the reply is guaranteed to match
    `Recommendation`. Server-side fallbacks are on: if the model declines, the API
    retries on Anthropic's recommended fallback model inside the same call.
    `api_key` None means the SDK's usual lookup (ANTHROPIC_API_KEY); the web app passes
    the visitor's own key.
    """
    client = anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()
    # Server-side fallback exists for Opus 5.5 and Sonnet 5.5, not for Haiku 5.5.
    fallback = dict(betas=["server-side-fallback-2026-07-01"], fallbacks="default") if model in FALLBACK_MODELS else {}
    response = client.beta.messages.parse(
        model=model,
        max_tokens=MAX_TOKENS,
        system=SYSTEM,
        messages=[{"role": "user", "content": prompt}],
        output_format=Recommendation,
        output_config={"effort": effort},
        **fallback,
    )
    if response.stop_reason == "refusal":
        raise GenerationError(f"The model declined: {response.stop_details}")
    if response.stop_reason == "max_tokens":
        raise GenerationError(f"The answer was cut off at max_tokens={MAX_TOKENS}; raise MAX_TOKENS.")
    return response.parsed_output, response.usage, response.model


def check_grounding(answer: Recommendation, results: list[Result], sources: dict[str, str],
                    rec: Recommender) -> list[str]:
    """Problems with the answer: wrong jobs or order, unknown ids, unsupported skills or numbers."""
    problems = []
    got, want = [j.job_id for j in answer.jobs], [r.job_id for r in results]
    if got != want:
        problems.append(f"jobs or order differ: got {got}, sent {want}")
    for job in answer.jobs:
        for kind, claims in (("reason", job.reasons), ("gap", job.gaps)):
            for c in claims:
                where = f"{job.job_id} {kind} \"{c.text}\""
                unknown = [s for s in c.sources if s not in sources]
                if unknown:
                    problems.append(f"{where}: cites unknown ids {unknown}")
                cited = "\n".join(sources[s] for s in c.sources if s in sources)
                cited_skills = set(rec.matcher.extract_ids(cited))
                extra = sorted(set(rec.matcher.extract_ids(c.text)) - cited_skills)
                if extra:
                    problems.append(f"{where}: names skills not in its sources: {extra}")
                numbers = set(re.findall(r"\d+(?:\.\d+)?", c.text))
                cited_numbers = set(re.findall(r"\d+(?:\.\d+)?", cited))
                if numbers - cited_numbers:
                    problems.append(f"{where}: states numbers not in its sources: {sorted(numbers - cited_numbers)}")
    return problems


def cost_usd(model: str, usage) -> float:
    """Dollar cost of one call from its token usage (0 for a model not in PRICES)."""
    pin, pout = PRICES.get(model, (0.0, 0.0))
    return (usage.input_tokens * pin + usage.output_tokens * pout) / 1e6


def render(answer: Recommendation, results: list[Result]) -> str:
    """The answer as readable text, with each claim's sources in brackets."""
    by_id = {r.job_id: r for r in results}
    lines = [answer.summary, ""]
    for i, j in enumerate(answer.jobs, 1):
        r = by_id.get(j.job_id)
        name = f"{r.title} at {r.company}" if r else j.job_id
        lines += [f"{i}. {name} [{j.job_id}] - {j.fit.upper()}", f"   {j.headline}"]
        lines += [f"   + {c.text}  [{', '.join(c.sources)}]" for c in j.reasons]
        lines += [f"   - {c.text}  [{', '.join(c.sources)}]" for c in j.gaps]
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    """Retrieve the top jobs for a candidate, ask the LLM to explain them, check and save the answer."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("candidate_id")
    ap.add_argument("-k", type=int, default=K_JOBS)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--effort", default=EFFORT, choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--dry-run", action="store_true", help="print the prompt and stop; no API call")
    args = ap.parse_args()

    cand = load_candidates()[args.candidate_id]
    resume = load_resumes()[args.candidate_id]
    rec = Recommender()
    results, _ = rec.recommend(cand, resume, k=args.k)
    sources = build_sources(rec, cand, query_text(resume), results)
    prompt = build_prompt(sources, results)

    if not results:
        raise SystemExit("No eligible jobs for this candidate: nothing to explain, no API call made.")
    if args.dry_run:
        print(f"== System prompt ({len(SYSTEM)} chars)\n{SYSTEM}\n\n== User message ({len(prompt)} chars, "
              f"{len(sources)} sources)\n{prompt}")
        return

    t = time.time()
    try:
        answer, usage, served_by = call_llm(prompt, args.model, args.effort)
    except GenerationError as e:
        raise SystemExit(str(e))
    secs = time.time() - t
    problems = check_grounding(answer, results, sources, rec)

    print(render(answer, results))
    cost = cost_usd(served_by, usage)
    print(f"== {served_by}, effort {args.effort}: {usage.input_tokens} input + {usage.output_tokens} output "
          f"tokens, ${cost:.4f}, {secs:.1f}s")
    n_claims = sum(len(j.reasons) + len(j.gaps) for j in answer.jobs)
    print(f"== Grounding check: {n_claims} claims, {len(problems)} problems")
    for p in problems:
        print(f"   ! {p}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{args.candidate_id}.json"
    out.write_text(json.dumps({"candidate_id": args.candidate_id, "model": served_by, "effort": args.effort,
                               "usage": {"input": usage.input_tokens, "output": usage.output_tokens},
                               "cost_usd": round(cost, 5), "sources": sources,
                               "answer": answer.model_dump(), "problems": problems}, indent=2))
    print(f"== Saved {out.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
