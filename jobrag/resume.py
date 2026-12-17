"""Step 4a: turn a candidate's resume into a search query.

A resume plays two roles in retrieval:
- Its text says what the person can do. It becomes the query vector.
- Its facts (city, expected pay, notice period, experience) say which jobs are even
  possible. They become filters, not part of the vector: an embedding is bad at
  comparing numbers ("expects 14 LPA" is not "close to" a job paying 9-12 LPA in any
  useful way), while a filter compares them exactly.

So `query_text` removes from the resume text:
- line 1 (the person's name) and line 2 (email | city): personal data, and noise for
  matching. The city is still used, from the candidate profile, as a filter.
- the "OTHER DETAILS" block (CTC, notice period, total experience, preferred location)
  that some templates add: the same facts that the profile gives the filters.

Resumes are at most about 380 tokens, under the model's 512-token limit, so the whole
resume becomes one vector; no chunking is needed on this side.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from . import config

# Lines of the "OTHER DETAILS" block, and its heading.
FACT_PREFIXES = ("total experience", "current ctc", "expected ctc", "notice period",
                 "preferred location", "other details")


@dataclass
class Candidate:
    """What the filters need from a candidate's profile (the portal's structured fields).

    For an uploaded resume these come from the form, and any of them may be left empty:
    None (or an empty set of cities) means "don't filter on this".
    """

    id: str
    role_family: str
    years: float | None
    cities: set[str]          # current city plus preferred cities; empty = any city
    open_to_remote: bool
    expected_ctc_lpa: float | None
    notice_days: int | None


def load_resumes() -> dict[str, str]:
    """Read every resume's text, keyed by candidate id."""
    df = pd.read_parquet(config.DATASET_DIR / "documents" / "resumes.parquet")
    return dict(zip(df.candidate_id, df.text))


def load_candidates() -> dict[str, Candidate]:
    """Read the candidate profiles, keyed by candidate id."""
    df = pd.read_parquet(config.DATASET_DIR / "public" / "candidates.parquet")
    out = {}
    for r in df.itertuples():
        out[r.candidate_id] = Candidate(
            id=r.candidate_id,
            role_family=r.role_family,
            years=float(r.total_experience_years),
            cities={r.current_city, *list(r.preferred_cities)},
            open_to_remote=bool(r.open_to_remote),
            expected_ctc_lpa=None if pd.isna(r.expected_ctc_lpa) else float(r.expected_ctc_lpa),
            notice_days=int(r.notice_period),
        )
    return out


EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
PHONE = re.compile(r"(?<!\d)(?:\+?\d[\d\s-]{8,}\d)(?!\d)")
URL = re.compile(r"(?:https?://|www\.)\S+|\b(?:linkedin|github)\.com/\S*", re.I)


def extract_text(path: str | Path) -> str:
    """The text of an uploaded resume: PDF, Word (.docx) or plain text."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader
        return "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    if suffix == ".docx":
        from docx import Document
        return "\n".join(p.text for p in Document(path).paragraphs)
    if suffix in (".txt", ".md"):
        return path.read_text(errors="replace")
    raise ValueError(f"Unsupported file type {suffix!r}: upload a PDF, DOCX or TXT file.")


def clean_uploaded(text: str) -> str:
    """Query text from any resume: contact details redacted, facts block and blank runs removed.

    Unlike `query_text`, this cannot assume where the name is, so it removes what it can
    recognise (emails, phone numbers, links). The text is embedded locally; it only
    leaves the server if the visitor asks for an LLM explanation with their own key.
    """
    text = URL.sub("[link]", EMAIL.sub("[email]", text))
    # A phone number has at least 10 digits; this keeps date ranges like "2019 - 2023".
    text = PHONE.sub(lambda m: "[phone]" if sum(ch.isdigit() for ch in m.group()) >= 10 else m.group(), text)
    lines = [l.rstrip() for l in text.splitlines()]
    kept = [l for l in lines if not l.strip().lower().startswith(FACT_PREFIXES)]
    text = "\n".join(kept)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def query_text(resume: str) -> str:
    """The part of a resume that describes skills and work: no contact lines, no facts block."""
    lines = resume.split("\n")[2:]  # drop name, and "email | city"
    kept = [l for l in lines if not l.strip().lower().startswith(FACT_PREFIXES)]
    # Collapse the blank lines left behind.
    text = "\n".join(kept)
    while "\n\n\n" in text:
        text = text.replace("\n\n\n", "\n\n")
    return text.strip()
