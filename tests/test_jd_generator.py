"""Checks for the JD generator (step 1) and the chunker (step 2)."""

from __future__ import annotations

from functools import lru_cache

import pytest

from jobrag import chunk, process
from jobrag.jd_generator import template_text
from jobrag.skill_matcher import SkillMatcher


@lru_cache
def matcher() -> SkillMatcher:
    return SkillMatcher()


@lru_cache
def docs() -> list[process.JobDoc]:
    return process.build_all()


def _skill_names(doc: process.JobDoc) -> list[str]:
    """Required + nice-to-have skill names, read back from the overview card."""
    names = []
    for line in doc.overview.splitlines():
        for prefix in ("Required skills: ", "Nice to have: "):
            if line.startswith(prefix):
                names += line.removeprefix(prefix).split(", ")
    return names


def test_templates_name_no_skills():
    """Fixed template text must not mention any skill, or JDs would claim skills the job lacks."""
    found = [(m.skill_id, m.surface) for m in matcher().extract(template_text())]
    assert found == []


def test_jds_name_only_the_jobs_own_skills():
    """Every skill found in a JD is one of the job's skills, or comes from its title ("ML Engineer")."""
    bad = []
    for d in docs():
        allowed = set(matcher().extract_ids(", ".join(_skill_names(d)) + " " + d.title))
        extra = set(matcher().extract_ids(d.description)) - allowed
        if extra:
            bad.append((d.id, sorted(extra)))
    assert bad == []


def test_descriptions_are_deterministic():
    """Rebuilding gives the same text, because the generator is seeded by job id."""
    again = {d.id: d.description for d in process.build_all()[:50]}
    assert all(again[d.id] == d.description for d in docs()[:50])


@pytest.mark.parametrize(
    "line, expected",
    [
        ("## About us", True),
        ("Requirements:", True),
        ("WHAT YOU'LL DO", True),
        ("Benefits", True),
        ("- Proficiency in Terraform.", False),
        ("1. Health insurance.", False),
        ("Location: Pune. Hybrid, 3 days a week in the office.", False),
        ("We are looking for a Backend Engineer to join our Platform team.", False),
    ],
)
def test_is_heading(line, expected):
    assert chunk.is_heading(line) is expected


def test_chunks_keep_every_required_skill_and_drop_boilerplate():
    for d in docs():
        chunks = chunk.chunk_job(process.asdict(d))
        body = " ".join(c.text for c in chunks if c.section != "overview")
        required = _skill_names(d)[: len(d.overview.splitlines()[1].split(", "))]
        assert all(s in body for s in required), d.id
        assert not any("equal opportunity" in c.text.lower() for c in chunks), d.id
        assert all(len(c.text) <= chunk.MAX_CHARS + 100 for c in chunks), d.id  # + header
        assert not any(c.section == "other" for c in chunks), d.id
