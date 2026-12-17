"""Step 1: turn raw job rows into job documents, writing the missing descriptions.

TalentMatch jobs are structured rows with skill ids such as "rest_api", and their
`description` is always empty. Real jobs come with a free-text description, so we write
one from templates (see jd_generator.py). Each job then becomes:

- overview: a short card with only the parts that carry meaning (title, seniority,
  skills, industry). Numbers such as "3-6.5 years" or "12-18 LPA" are left out:
  embedding models place numbers poorly, so a 3-year job and a 13-year job would look
  almost the same.
- description: the full JD text, a few thousand characters with sections. It is too
  long and too mixed to embed as one vector, so step 2 cuts it into chunks.
- header: the job's portal fields (title, company, experience, pay, location), shown
  above the description to users and to the LLM.
- metadata: hard constraints (status, experience, city, work mode, CTC) as plain
  fields, applied as exact filters at search time instead of left to vector similarity.

Edits: data/edits/job_edits.json holds hand-made changes to some jobs, like a recruiter
editing a live post. "fields" replace columns of the job row (so header, overview and
metadata all follow); "description" replaces the generated text.

Run:  uv run python -m jobrag.process
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass

import pandas as pd

from . import config
from .jd_generator import generate_description


@dataclass
class JobDoc:
    """One job: its id, overview card, full description, display header and filter fields."""

    id: str
    title: str
    company: str
    overview: str
    description: str
    header: str
    metadata: dict


def load_skill_names() -> dict[str, str]:
    """Read the TalentMatch skill taxonomy and map each skill id to its display name.

    Jobs store skills as ids ("rest_api"); people and the embedding model understand
    names ("REST APIs"), so every id is translated before building text.
    """
    taxonomy = json.loads(config.TAXONOMY_PATH.read_text())
    return {s["id"]: s["name"] for s in taxonomy["skills"]}


def _clean(x):
    """Turn parquet values into plain Python: NaN -> None, numpy arrays -> lists.

    Chroma rejects NaN in metadata, and None lets us simply leave the field out.
    """
    if isinstance(x, float) and math.isnan(x):
        return None
    if hasattr(x, "tolist"):
        return x.tolist()
    return x


def _fmt_years(lo, hi) -> str:
    """Format an experience range for display: "3-6.5 years", "5+ years" or "not specified"."""
    if lo is None and hi is None:
        return "not specified"
    if hi is None:
        return f"{lo:g}+ years"
    return f"{lo or 0:g}-{hi:g} years"


def _pretty(s: str) -> str:
    """Turn a snake_case code into readable text: "it_services" -> "IT Services".

    Words with a fixed spelling (IT, SaaS, DevOps, SDET, ...) come from SPELLING;
    everything else is title-cased.
    """
    return " ".join(SPELLING.get(w, w.title()) for w in s.split("_"))


SPELLING = {
    "it": "IT", "ml": "ML", "ai": "AI", "qa": "QA", "sre": "SRE", "bfsi": "BFSI",
    "saas": "SaaS", "devops": "DevOps", "sdet": "SDET",
}


def load_edits() -> dict[str, dict]:
    """Read the hand-made job edits: {job_id: {"fields": {...}, "description": "..."}}."""
    if not config.EDITS_PATH.exists():
        return {}
    return json.loads(config.EDITS_PATH.read_text())


def build_job_doc(job: dict, company: dict, skill_names: dict[str, str], description: str | None = None) -> JobDoc:
    """Build the JobDoc for one job row (a dict), using its company row and the skill names.

    description, when given, replaces the generated one (an edited post).
    """

    def named(skills) -> list[tuple[str, float | None]]:
        """Turn [{"skill_id", "min_years"}, ...] into [(skill name, min_years), ...]."""
        return [(skill_names.get(s["skill_id"], s["skill_id"]), _clean(s["min_years"])) for s in skills]

    required, nice = named(job["required_skills"]), named(job["nice_to_have_skills"])
    req_names, nice_names = [s for s, _ in required], [s for s, _ in nice]
    industry = _pretty(company["industry"])

    overview_lines = [
        f"{job['title']} ({job['seniority']} {_pretty(job['role_family'])})",
        f"Required skills: {', '.join(req_names)}",
    ]
    if nice_names:
        overview_lines.append(f"Nice to have: {', '.join(nice_names)}")
    overview_lines.append(f"Company: {company['company_type']} company in {industry}")

    if description is None:
        description = generate_description(job, company, {"required": required, "nice": nice})

    cities = ", ".join(_pretty(c) for c in job["locations"]) or "Any location"
    min_ctc, max_ctc, notice = job["min_ctc_lpa"], job["max_ctc_lpa"], job["max_notice_period"]
    ctc = f"{min_ctc:g}-{max_ctc:g} LPA" if min_ctc is not None and max_ctc is not None else "Not disclosed"
    header = "\n".join(
        [
            f"{job['title']} at {company['name']} ({industry}, {company['size']} employees)",
            f"Seniority: {job['seniority']} | Experience: {_fmt_years(job['min_experience_years'], job['max_experience_years'])}",
            f"Location: {cities} | Work mode: {job['work_mode']}",
            f"CTC: {ctc} | Max notice period: {f'{notice:g} days' if notice is not None else 'any'}",
        ]
    )

    metadata = {
        "job_id": job["job_id"],
        "title": job["title"],
        "company": company["name"],
        "role_family": job["role_family"],
        "seniority": job["seniority"],
        "work_mode": job["work_mode"],
        "status": job["status"],
        "locations": ",".join(job["locations"]),  # "" means no location given
        "min_exp": job["min_experience_years"],
        "max_exp": job["max_experience_years"],
        "min_ctc_lpa": min_ctc,
        "max_ctc_lpa": max_ctc,
        "max_notice_days": notice,
        "posted_at": job["posted_at"].isoformat(),
    }
    metadata = {k: v for k, v in metadata.items() if v is not None}
    return JobDoc(
        id=job["job_id"], title=job["title"], company=company["name"], overview="\n".join(overview_lines),
        description=description, header=header, metadata=metadata,
    )


def build_all() -> list[JobDoc]:
    """Load jobs, companies and the taxonomy, and build a JobDoc for every job."""
    jobs = pd.read_parquet(config.DATASET_DIR / "public" / "jobs.parquet")
    companies = pd.read_parquet(config.DATASET_DIR / "public" / "companies.parquet")
    company_by_id = {c["company_id"]: c for c in companies.to_dict("records")}
    skill_names = load_skill_names()
    edits = load_edits()
    unknown = set(edits) - set(jobs.job_id)
    if unknown:
        raise ValueError(f"{config.EDITS_PATH.name} names unknown jobs: {sorted(unknown)}")
    docs = []
    for row in jobs.to_dict("records"):
        job = {k: _clean(v) for k, v in row.items()}
        edit = edits.get(job["job_id"], {})
        unknown_fields = set(edit.get("fields", {})) - set(job)
        if unknown_fields:
            raise ValueError(f"{job['job_id']}: unknown fields in edit: {sorted(unknown_fields)}")
        job.update(edit.get("fields", {}))
        docs.append(build_job_doc(job, company_by_id[job["company_id"]], skill_names, edit.get("description")))
    return docs


def main() -> None:
    """Build all job docs, save them as JSONL (one per line) and print one example."""
    docs = build_all()
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    with config.JOB_DOCS_PATH.open("w") as f:
        for d in docs:
            f.write(json.dumps(asdict(d)) + "\n")
    lengths = sorted(len(d.description) for d in docs)
    print(f"Wrote {len(docs)} job docs to {config.JOB_DOCS_PATH}")
    print(f"Description length (chars): min {lengths[0]}, median {lengths[len(lengths) // 2]}, max {lengths[-1]}")
    print(f"\n--- example: {docs[0].id} header ---\n{docs[0].header}")
    print(f"\n--- description ---\n{docs[0].description}")


if __name__ == "__main__":
    main()
