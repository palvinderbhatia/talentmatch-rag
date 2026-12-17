# job-rag

Job recommendations with RAG, on synthetic data copied from the TalentMatch project
into `data/source/` (see `data/source/SOURCES.md`). The dataset is chosen in
`jobrag/config.py`: `small-seed42` (2,000 jobs, 10,000 candidates) or `tiny-seed42`.
The project is self-contained: it reads nothing outside this folder.

| Step | Command | Output |
|---|---|---|
| 1. Process jobs, write missing descriptions | `uv run python -m jobrag.process` | `data/processed/<dataset>/job_docs.jsonl` |
| 2. Chunk each job | `uv run python -m jobrag.chunk` | `data/processed/<dataset>/chunks.jsonl` |
| 3. Embed chunks, build the vector DB | `uv run python -m jobrag.index` | `.vectordb/<dataset>/` (Chroma, collection `job_chunks`) |
| 3b. Or update only what changed | `uv run python -m jobrag.index --sync` | same database, changed jobs only |
| 4. Recommend jobs for a candidate | `uv run python -m jobrag.retrieve cand_000001` | top 10 jobs, with the section and skills that matched |
| 4b. Measure retrieval | `uv run python -m jobrag.evaluate` | Recall@10/50 and MRR against good applications |
| 5. Explain the top jobs with an LLM | `uv run python -m jobrag.generate cand_000001` | explanation with cited sources, grounding check, `data/processed/<dataset>/generated/` |

Editing jobs: put changes in `data/edits/job_edits.json` (`fields` replace columns of the
job row, `description` replaces the generated text), then run steps 1, 2 and 3b. Sync
compares each job's `content_hash` and fields with the stored ones: new jobs are added,
removed jobs deleted, jobs whose text changed have all their chunks deleted and
re-embedded, and jobs where only fields changed get a metadata update with no
re-embedding. A change to the embedding model or `CHUNKER_VERSION` makes sync refuse
and ask for a full rebuild.

- TalentMatch job descriptions are empty, so `jobrag/jd_generator.py` writes one per job
  from templates: deterministic (seeded by job id), varied in wording, section order and
  heading style, and about 15% without headings. Template text names no skills; only the
  job's own skills appear (checked in `tests/` with `jobrag/skill_matcher.py`,
  a trimmed copy of TalentMatch's matcher).
- Chunks: one overview card per job plus one chunk per description section (or per
  paragraph when there are no headings), capped at 700 characters, each prefixed with
  "<title> at <company> | <section>". Equal-opportunity boilerplate is dropped.
- Search returns chunks; `index.search_jobs` groups them by job.
- Retrieval (`jobrag/retrieve.py`): the resume minus name, email and the CTC/notice block
  is the query (one vector; resumes fit in 512 tokens). The profile's facts are exact
  filters in Python (open, experience within 1 year, city or remote, pay, notice; a job
  that doesn't state pay or notice is not rejected for it). Chroma then searches only the
  eligible jobs' overview, summary, responsibilities, requirements and nice-to-have
  chunks; a job's similarity is its best chunk's. The 50 most similar jobs are
  re-ranked by `similarity + 0.02 * skill coverage` (share of the job's required skills
  found in the resume). `--rerank` adds a cross-encoder over the top 30 (optional,
  off by default; see `CROSS_ENCODERS` in `jobrag/retrieve.py` for measured results). Ground truth for `evaluate.py` is the
  applications that were shortlisted, interviewed or hired.
- Generation (`jobrag/generate.py`): Claude (Opus 5.5, low effort by default; `--model`,
  `--effort`) explains the top 5 jobs from retrieval, in retrieval's order. It sees only
  the cleaned resume, the profile facts, each job's facts, the computed skill match and
  the job's fit chunks, each with an id, and must cite ids for every claim. The answer is
  structured JSON (structured outputs). `check_grounding` then flags any claim whose
  skills or numbers are not in the sources it cites. `--dry-run` prints the prompt
  without calling the API. Needs `ANTHROPIC_API_KEY`; about $0.06 per candidate on Opus 5.5.
- Web UI (`streamlit_app.py`): upload a resume (PDF, DOCX or TXT), pick a sample or
  paste it, set optional filters, see the top 10 jobs with skills found and missing;
  "Explain with Claude" runs generation with the visitor's own API key (not stored).
  Run locally: `uv run streamlit run streamlit_app.py`.
- Deployment (Streamlit Community Cloud, from GitHub): Chroma's files are not in git.
  `uv run python -m jobrag.index --export` writes a portable copy to `data/index/`
  (chunk texts, metadata, vectors; ~25 MB), which is committed; on a fresh server the
  app rebuilds Chroma from it in ~6 s, with no re-embedding. Re-export after any sync.
  `requirements.txt` is generated with `uv export --no-dev --no-hashes --no-emit-project`.
- `oracle/` files are ground truth and are never indexed; they are for evaluation.

Tests: `uv run pytest`
