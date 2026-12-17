"""Step 2: cut each job into chunks, the units that get embedded and retrieved.

Why chunk at all? A JD mixes very different topics: the company, the duties, the
required skills, the perks. One vector for the whole text is an average of all of them,
so a query about "Kubernetes and Terraform" has to compete with paragraphs about health
insurance. Smaller chunks keep each vector about one thing.

Strategy, in order:
1. Overview chunk: the short job card from step 1 (title, skills, industry). It gives
   every job one compact, high-signal vector.
2. Structure-aware split: find section headings in the description and cut there.
   Headings come in many styles ("## About us", "Requirements:", "WHAT YOU'LL DO",
   plain "Benefits"), so they are detected by shape, not from a fixed list, and then
   mapped to a section type (responsibilities, requirements, ...) by keywords.
3. Fallback for posts with no headings: one chunk per paragraph.
4. Size cap: a section longer than MAX_CHARS is split at line (bullet) boundaries, then
   at sentence boundaries. BGE-small reads at most 512 tokens; we stay far below so each
   chunk stays focused.
5. Boilerplate removal: equal-opportunity statements are nearly identical across jobs
   and say nothing about fit, so they are dropped.
6. Context header: each chunk starts with "<title> at <company> | <section>", so a chunk
   such as "- Proficiency in Terraform." still says which job and section it is from.

Every chunk also carries `content_hash`: a hash of all its job's chunk texts. The index
sync (index.py --sync) compares it to tell "text changed, re-embed" from "only the
filter fields changed". CHUNKER_VERSION must be raised whenever these rules change, so
that sync refuses to mix chunks made by old and new rules.

Run:  uv run python -m jobrag.chunk
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from dataclasses import asdict, dataclass

from . import config

MAX_CHARS = 700
CHUNKER_VERSION = "1"

SECTION_RULES = [  # (section type, keywords in the heading); first match wins, so order matters
    ("nice_to_have", ["nice to have", "good to have", "bonus", "preferred", "plus"]),
    ("responsibilities", ["responsib", "what you'll do", "what you will", "your role", "day to day"]),
    ("requirements", ["looking for", "requirement", "must have", "qualification", "who you are", "skills", "candidate profile", "eligibility"]),
    ("role_summary", ["the role", "role overview", "summary", "position"]),
    ("work_details", ["location", "work details", "job details", "where you"]),
    ("benefits", ["offer", "benefit", "perks", "why join", "compensation"]),
    ("hiring_process", ["process", "how we hire", "interview"]),
    ("eeo", ["equal opportunity", "diversity", "inclusion"]),
    ("about_company", ["about", "who we are", "company", "overview"]),
]
BOILERPLATE = ["equal opportunity"]
BULLET = re.compile(r"^\s*([-•*]|\d+[.)])\s+")


@dataclass
class Chunk:
    """One retrievable piece of a job: the text to embed plus the job's filter fields."""

    id: str
    job_id: str
    section: str
    text: str
    metadata: dict


def is_heading(line: str) -> bool:
    """Guess whether a line is a section heading, from its shape alone.

    A heading is short, is not a bullet, does not end like a sentence, and is either
    marked ("## ", trailing ":", ALL CAPS) or only a few words long.
    """
    s = line.strip()
    if s.startswith("#"):
        return True
    if not s or BULLET.match(s):
        return False
    core = s.rstrip(":").strip()
    if not core or len(core) > 50 or core.endswith(".") or ":" in core:
        return False
    return s.endswith(":") or core.isupper() or len(core.split()) <= 6


def classify_heading(heading: str) -> str:
    """Map a heading such as "What you'll do" to a section type such as "responsibilities"."""
    h = heading.lower().lstrip("#").strip()
    for section, keywords in SECTION_RULES:
        if any(k in h for k in keywords):
            return section
    return "other"


def split_sections(description: str) -> list[tuple[str, str]]:
    """Split a description into (section type, body) pairs.

    Blocks are separated by blank lines. A block whose first line is a heading starts a
    new section. A block without a heading becomes a section of its own (typed by its
    content), which also covers posts that have no headings at all.
    """
    sections: list[tuple[str, str]] = []
    for block in re.split(r"\n\s*\n", description.strip()):
        lines = block.strip().splitlines()
        if len(lines) > 1 and is_heading(lines[0]):
            sections.append((classify_heading(lines[0]), "\n".join(lines[1:]).strip()))
        else:
            body = block.strip()
            kind = "eeo" if any(b in body.lower() for b in BOILERPLATE) else "body"
            sections.append((kind, body))
    return sections


def _normalise(body: str) -> str:
    """Write every bullet as "- item", whatever marker the post used."""
    return "\n".join(BULLET.sub("- ", line) for line in body.splitlines())


def split_long(body: str, max_chars: int = MAX_CHARS) -> list[str]:
    """Split text longer than max_chars at line boundaries, then sentence boundaries.

    Pieces are packed greedily: lines are added until the next one would pass the cap.
    No overlap is used: bullets and sentences are complete thoughts, so nothing is cut
    in half.
    """
    if len(body) <= max_chars:
        return [body]
    units = []
    for line in body.splitlines():
        if len(line) <= max_chars:
            units.append(line)
        else:  # a single very long paragraph: fall back to sentences
            units.extend(re.split(r"(?<=[.!?])\s+", line))
    pieces, current = [], ""
    for u in units:
        if current and len(current) + 1 + len(u) > max_chars:
            pieces.append(current)
            current = u
        else:
            current = f"{current}\n{u}" if current else u
    if current:
        pieces.append(current)
    return pieces


def chunk_job(doc: dict) -> list[Chunk]:
    """Turn one job doc from step 1 into its chunks: the overview plus description sections."""
    prefix = f"{doc['title']} at {doc['company']}"
    meta = doc["metadata"]
    parts: list[tuple[str, str]] = [("overview", doc["overview"])]
    for section, body in split_sections(doc["description"]):
        if section == "eeo":
            continue
        parts.extend((section, piece) for piece in split_long(_normalise(body)))

    texts = [f"{prefix} | {section.replace('_', ' ')}\n{body}" for section, body in parts]
    content_hash = hashlib.sha256("\x00".join(texts).encode()).hexdigest()[:16]
    return [
        Chunk(
            id=f"{doc['id']}#{i}",
            job_id=doc["id"],
            section=section,
            text=text,
            metadata={**meta, "section": section, "chunk_index": i, "content_hash": content_hash},
        )
        for i, ((section, _), text) in enumerate(zip(parts, texts))
    ]


def main() -> None:
    """Chunk every job doc, save the chunks as JSONL and print statistics and an example."""
    with config.JOB_DOCS_PATH.open() as f:
        docs = [json.loads(line) for line in f]
    chunks = [c for d in docs for c in chunk_job(d)]
    with config.CHUNKS_PATH.open("w") as f:
        for c in chunks:
            f.write(json.dumps(asdict(c)) + "\n")

    lengths = sorted(len(c.text) for c in chunks)
    print(f"{len(docs)} jobs -> {len(chunks)} chunks ({len(chunks) / len(docs):.1f} per job), saved to {config.CHUNKS_PATH}")
    print(f"Chunk length (chars): min {lengths[0]}, median {lengths[len(lengths) // 2]}, max {lengths[-1]}")
    print("Chunks by section:", dict(Counter(c.section for c in chunks).most_common()))
    print(f"\n--- chunks of {docs[0]['id']} ---")
    for c in chunks:
        if c.job_id != docs[0]["id"]:
            break
        print(f"\n[{c.id}] ({len(c.text)} chars)\n{c.text}")


if __name__ == "__main__":
    main()
