"""Tests for the grounding check: it must flag made-up skills, numbers, ids and job order."""

from types import SimpleNamespace

import pytest

from jobrag.generate import Claim, JobExplanation, Recommendation, check_grounding
from jobrag.skill_matcher import SkillMatcher

SOURCES = {
    "resume": "Built features with React and CSS. 2 years of experience.",
    "candidate": "Experience: 2 years",
    "job_1#facts": "Experience wanted: 1-3 years",
    "job_1#match": "Required skills found in the resume: React\nRequired skills not found in the resume: Docker",
}
RESULTS = [SimpleNamespace(job_id="job_1")]
REC = SimpleNamespace(matcher=SkillMatcher())


def answer(text: str, sources: list[str], job_id: str = "job_1") -> Recommendation:
    """A one-job answer with a single reason."""
    return Recommendation(summary="s", jobs=[JobExplanation(
        job_id=job_id, fit="good", headline="h", reasons=[Claim(text=text, sources=sources)], gaps=[])])


def test_clean_answer_passes():
    """Skills and numbers that appear in the cited sources raise nothing."""
    a = answer("You have React and 2 years, within the 1-3 years wanted.", ["resume", "job_1#facts"])
    assert check_grounding(a, RESULTS, SOURCES, REC) == []


@pytest.mark.parametrize("text, sources, job_id, expect", [
    ("You know Kubernetes.", ["resume"], "job_1", "skills not in its sources: ['kubernetes']"),
    ("You know React.", ["job_1#facts"], "job_1", "skills not in its sources: ['react']"),  # wrong citation
    ("You have 5 years.", ["resume"], "job_1", "numbers not in its sources: ['5']"),
    ("You know React.", ["resume", "job_9#3"], "job_1", "unknown ids ['job_9#3']"),
    ("You know React.", ["resume"], "job_2", "jobs or order differ"),
])
def test_problems_are_flagged(text, sources, job_id, expect):
    """Each kind of unsupported claim is reported."""
    problems = check_grounding(answer(text, sources, job_id), RESULTS, SOURCES, REC)
    assert any(expect in p for p in problems), problems
