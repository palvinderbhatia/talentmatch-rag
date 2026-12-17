"""Tests for the resume query text and the job filters."""

import pytest

from jobrag.resume import Candidate, load_resumes, query_text
from jobrag.retrieve import check_job

RESUME = """Asha Rao
asha.rao@example.com | Pune
Backend Engineer

KEY SKILLS
Python, Django

OTHER DETAILS
Total Experience: 3 Years
Current CTC: 12 LPA
Expected CTC: 18 LPA
Notice Period: 30 days
Preferred Location: Pune

LEARNING
Kubernetes."""


def test_query_text_drops_contact_and_facts():
    """Name, email and the OTHER DETAILS block are gone; skills and the rest stay."""
    q = query_text(RESUME)
    for gone in ("Asha", "@", "CTC", "Notice", "Total Experience", "OTHER DETAILS", "Preferred"):
        assert gone not in q
    assert q.startswith("Backend Engineer")
    assert "Python, Django" in q and "Kubernetes." in q
    assert "\n\n\n" not in q


def test_query_text_on_every_resume():
    """No resume's query keeps an email address or a CTC line."""
    for text in load_resumes().values():
        q = query_text(text)
        assert "@" not in q and "CTC" not in q and q


CAND = Candidate("c", "backend", 3.0, {"pune"}, False, 18.0, 30)
OPEN = {"status": "open", "min_exp": 2, "work_mode": "onsite", "locations": "pune,mumbai"}


@pytest.mark.parametrize("change, reason", [
    ({}, None),
    ({"status": "closed"}, "closed"),
    ({"min_exp": 4}, None),                       # within the 1-year slack
    ({"min_exp": 5}, "experience"),
    ({"locations": "delhi"}, "location"),
    ({"locations": ""}, None),                    # no location listed = anywhere
    ({"work_mode": "remote", "locations": ""}, "location"),  # not open to remote
    ({"max_ctc_lpa": 15}, "pay"),
    ({"max_ctc_lpa": 20}, None),
    ({"max_notice_days": 15}, "notice"),
    ({"max_notice_days": 30}, None),
])
def test_check_job(change, reason):
    """Each filter rule rejects what it should, and a missing value never rejects."""
    assert check_job({**OPEN, **change}, CAND) == reason


def test_skill_coverage():
    """Coverage is the share of required skills the resume has; a job with none scores 0."""
    from jobrag.retrieve import skill_coverage
    assert skill_coverage({"python", "sql"}, {"python", "java"}) == 0.5
    assert skill_coverage({"python"}, {"python"}) == 1.0
    assert skill_coverage(set(), {"python"}) == 0.0
