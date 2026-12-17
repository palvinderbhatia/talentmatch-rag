"""Checks for the incremental index sync's decision rules (index.plan_sync)."""

from jobrag.index import JobState, group_by_job, plan_sync


def _job(hash_: str, n_chunks: int = 2, **meta) -> JobState:
    return JobState(ids=[f"x#{i}" for i in range(n_chunks)], content_hash=hash_, meta={"status": "open", **meta})


def test_plan_sync_covers_every_case():
    stored = {
        "same": _job("h1"),
        "text": _job("h2", n_chunks=8),
        "meta": _job("h3"),
        "gone": _job("h4"),
    }
    new = {
        "same": _job("h1"),
        "text": _job("h2-new", n_chunks=10),   # text changed: re-embed
        "meta": _job("h3", status="closed"),   # same text, a field changed
        "fresh": _job("h5"),                   # new job
    }
    plan = plan_sync(stored, new)
    assert plan.add == ["fresh"]
    assert plan.reembed == ["text"]
    assert plan.update_meta == ["meta"]
    assert plan.remove == ["gone"]
    assert plan.unchanged == 1


def test_group_by_job_keeps_job_fields_once_and_drops_per_chunk_keys():
    ids = ["j1#0", "j1#1", "j2#0"]
    metas = [
        {"job_id": "j1", "status": "open", "section": "overview", "chunk_index": 0, "content_hash": "a"},
        {"job_id": "j1", "status": "open", "section": "requirements", "chunk_index": 1, "content_hash": "a"},
        {"job_id": "j2", "status": "closed", "section": "overview", "chunk_index": 0, "content_hash": "b"},
    ]
    jobs = group_by_job(ids, metas)
    assert jobs["j1"].ids == ["j1#0", "j1#1"]
    assert jobs["j1"].meta == {"job_id": "j1", "status": "open"}
    assert jobs["j2"].content_hash == "b"
