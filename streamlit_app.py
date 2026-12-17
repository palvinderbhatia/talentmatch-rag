"""Web UI: upload a resume, see matching jobs, optionally have Claude explain them.

    uv run streamlit run streamlit_app.py        # then open http://localhost:8501

What happens on "Find jobs" (all on this server, no external calls, free):
1. Read the file (PDF, DOCX or TXT) or the pasted text.
2. Clean it: emails, phone numbers and links are redacted (`resume.clean_uploaded`).
3. Retrieval, as in step 4: optional filters from the form, vector search in Chroma,
   re-rank with skill coverage (`Recommender.recommend_query`).

On "Explain with Claude" (optional): step 5's generation, using the API key the visitor
types in. The key is used for that one call only: it is not stored or logged, and the
cost goes to the visitor's account.

On a fresh server (Streamlit Community Cloud) there is no Chroma database yet: the
first visitor's session rebuilds it from the exported index in data/index/ (about 6 s,
no embedding). Uploads are kept in memory only and never written to disk.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")  # Chroma

import anthropic  # noqa: E402
import streamlit as st  # noqa: E402

from jobrag import config  # noqa: E402
from jobrag.generate import (EFFORT, GenerationError, build_prompt, build_sources,  # noqa: E402
                             call_llm, check_grounding, cost_usd)
from jobrag.process import load_skill_names  # noqa: E402
from jobrag.resume import Candidate, clean_uploaded, extract_text  # noqa: E402
from jobrag.retrieve import SKILL_WEIGHT, Recommender  # noqa: E402

K_SHOW = 10      # jobs shown
K_EXPLAIN = 5    # jobs sent to Claude
MAX_CHARS = 30_000  # longer "resumes" are cut: a resume is a few thousand characters
MODELS = {"claude-opus-5-5": "Claude Opus 5.5 (best, ~$0.06)",
          "claude-sonnet-5-5": "Claude Sonnet 5.5 (~$0.03)",
          "claude-haiku-5-5": "Claude Haiku 5.5 (cheapest, <$0.01)"}
SAMPLES = {p.stem.replace("_", " ").title(): p.read_text()
           for p in sorted((Path(__file__).parent / "samples").glob("*.txt"))}
FIT_BADGE = {"strong": ":green-badge[Strong fit]", "good": ":orange-badge[Good fit]",
             "stretch": ":red-badge[Stretch]"}


@st.cache_resource(show_spinner="Loading the job index and the embedding model…")
def load() -> tuple[Recommender, dict[str, str], list[str]]:
    """Load once per server: rebuild Chroma from the export if needed, then the model and jobs."""
    if not (config.VECTOR_DB_DIR / "chroma.sqlite3").exists():
        from jobrag.index import restore_index
        restore_index()
    rec = Recommender()
    cities = sorted({c for j in rec.jobs.values() for c in j.meta.get("locations", "").split(",") if c})
    return rec, load_skill_names(), cities


def read_upload(upload) -> str:
    """The text of an uploaded file. It goes to a temporary file only while it is read."""
    suffix = Path(upload.name).suffix.lower()
    with tempfile.NamedTemporaryFile(suffix=suffix) as tmp:
        tmp.write(upload.getvalue())
        tmp.flush()
        return extract_text(tmp.name)


def names(ids: list[str], skill_names: dict[str, str]) -> list[str]:
    """Skill ids as readable names."""
    return [skill_names.get(i, i) for i in ids]


def show_job(rank: int, r, rec: Recommender, skill_names: dict[str, str], details: str) -> None:
    """One result as a bordered card: facts, score, skills, best-matching text, full description."""
    m = rec.jobs[r.job_id].meta
    exp = f"{m.get('min_exp', 0):g}–{m['max_exp']:g} yrs" if "max_exp" in m else f"{m.get('min_exp', 0):g}+ yrs"
    pay = f"{m['min_ctc_lpa']:g}–{m['max_ctc_lpa']:g} LPA" if "max_ctc_lpa" in m else "pay not stated"
    places = ", ".join(c.title() for c in m.get("locations", "").split(",") if c) or "Any location"
    with st.container(border=True):
        left, right = st.columns([5, 1])
        left.markdown(f"**{rank}. {m['title']}**  \n{m['company']} · `{r.job_id}`")
        right.metric("Match", f"{r.score:.3f}", help=f"similarity {r.similarity:.3f} + {SKILL_WEIGHT:g} × "
                     f"skill coverage {r.coverage:.2f}", label_visibility="visible")
        st.markdown(" ".join(f":gray-badge[{x}]" for x in [m["seniority"], exp, f"{m['work_mode']} · {places}", pay]))
        have = " ".join(f":green-badge[{s}]" for s in names(r.shared_skills, skill_names)) or "_none found_"
        miss = " ".join(f":red-badge[{s}]" for s in names(r.missing_skills, skill_names)) or "_none_"
        st.markdown(f"**Required skills you have:** {have}  \n**Required skills missing:** {miss}")
        snippet = r.best_text.split("\n", 1)[1] if "\n" in r.best_text else r.best_text
        st.caption(f"Best match ({r.best_section.replace('_', ' ')}): {snippet[:300]}")
        with st.expander("Full job description"):
            st.text(details)


def explain(state: dict, api_key: str, model: str, rec: Recommender) -> None:
    """Step 5's generation for the top jobs with the visitor's key, rendered with sources."""
    results = state["results"][:K_EXPLAIN]
    sources = build_sources(rec, state["cand"], state["query"], results)
    try:
        with st.spinner(f"Asking {MODELS[model].split(' (')[0]}… (about 15–30 s)"):
            answer, usage, served_by = call_llm(build_prompt(sources, results), model, EFFORT,
                                                api_key=api_key.strip())
    except anthropic.AuthenticationError:
        return st.error("That API key was rejected. Check it and try again.")
    except anthropic.PermissionDeniedError:
        return st.error("That API key is not allowed to use this model.")
    except anthropic.RateLimitError:
        return st.error("Rate limited by the API. Wait a minute and try again.")
    except anthropic.APIConnectionError:
        return st.error("Could not reach the Claude API. Try again.")
    except anthropic.APIStatusError as e:
        return st.error(f"Claude API error {e.status_code}. Try again later.")
    except GenerationError as e:
        return st.error(str(e))
    problems = check_grounding(answer, results, sources, rec)

    by_id = {r.job_id: r for r in results}
    st.markdown(answer.summary)
    for i, j in enumerate(answer.jobs, 1):
        r = by_id.get(j.job_id)
        with st.container(border=True):
            st.markdown(f"**{i}. {r.title + ' at ' + r.company if r else j.job_id}** {FIT_BADGE[j.fit]}  \n_{j.headline}_")
            for c in j.reasons:
                st.markdown(f"✅ {c.text} :gray[`{' '.join(c.sources)}`]")
            for c in j.gaps:
                st.markdown(f"⚠️ {c.text} :gray[`{' '.join(c.sources)}`]")
    n = sum(len(j.reasons) + len(j.gaps) for j in answer.jobs)
    if problems:
        st.warning(f"Grounding check: {len(problems)} of {n} claims flagged\n\n" + "\n".join(f"- {p}" for p in problems))
    else:
        st.success(f"Grounding check: all {n} claims are supported by the sources they cite.")
    st.caption(f"{served_by} · {usage.input_tokens:,} input + {usage.output_tokens:,} output tokens · "
               f"about ${cost_usd(served_by, usage):.3f}, billed to your API key")


def main() -> None:
    """The page: inputs on the left, results and explanations on the right."""
    st.set_page_config(page_title="Job matcher (RAG prototype)", page_icon="🧭", layout="wide")
    st.title("Job matcher: RAG prototype")
    st.markdown(
        "Upload a resume to find matching jobs among **2,000 synthetic job posts** (an invented Indian tech "
        "job market: the companies and jobs are not real). Matching runs on this server with a local "
        "embedding model and is free. Optionally, Claude explains the top 5 using **your own** API key.")
    st.caption("Uploads are not saved. Emails, phone numbers and links are removed before matching; "
               "names are not detected, so remove yours if you prefer.")
    rec, skill_names, cities = load()

    inputs, output = st.columns([2, 3], gap="large")
    with inputs:
        upload = st.file_uploader("Resume (PDF, DOCX or TXT)", type=["pdf", "docx", "txt"])
        sample = st.selectbox("…or try a sample resume", ["(none)", *SAMPLES])
        pasted = st.text_area("…or paste the resume text", value=SAMPLES.get(sample, ""), height=180)
        with st.expander("Filters (optional: leave empty for no filter)"):
            chosen = st.multiselect("Cities you can work in", cities, format_func=str.title)
            remote = st.checkbox("Open to remote jobs", value=True)
            years = st.number_input("Years of experience", min_value=0.0, max_value=40.0, value=None, step=0.5)
            pay = st.number_input("Expected pay (LPA)", min_value=0.0, value=None, step=1.0)
            notice = st.selectbox("Your notice period (days)", ["Any", 0, 15, 30, 60, 90])
        if st.button("Find jobs", type="primary", use_container_width=True):
            try:
                text = read_upload(upload) if upload else pasted
            except Exception as e:  # unreadable or unsupported file
                st.error(f"Could not read the file: {e}")
                text = ""
            if upload and not text.strip():
                st.error("No text found in the file (a scanned PDF has no text layer). Paste the text instead.")
            elif not text.strip():
                st.error("Upload a resume, pick a sample or paste its text first.")
            else:
                query = clean_uploaded(text[:MAX_CHARS])
                cand = Candidate(id="upload", role_family="", years=years, cities=set(chosen),
                                 open_to_remote=remote, expected_ctc_lpa=pay or None,
                                 notice_days=None if notice == "Any" else int(notice))
                results, stats = rec.recommend_query(cand, query, k=K_SHOW)
                st.session_state.state = {"cand": cand, "query": query, "results": results, "stats": stats}
                st.session_state.pop("explained", None)

    with output:
        state = st.session_state.get("state")
        if not state:
            st.info("Results appear here.")
            return
        stats = state["stats"]
        rejected = ", ".join(f"{n} {why}" for why, n in sorted(stats["rejected"].items(), key=lambda x: -x[1]))
        st.markdown(f"**{stats['eligible']} of {stats['jobs']} jobs pass your filters**"
                    + (f" (filtered out: {rejected})" if rejected else ""))
        if not state["results"]:
            st.warning("No jobs match these filters. Try removing some.")
            return
        with st.expander(f"Explain the top {K_EXPLAIN} with Claude (uses your API key)"):
            api_key = st.text_input("Anthropic API key", type="password", placeholder="sk-ant-…",
                                    help="Used for this request only; not stored or logged.")
            model = st.selectbox("Model", list(MODELS), format_func=MODELS.get)
            if st.button("Explain with Claude"):
                if not api_key.strip():
                    st.error("Enter your Anthropic API key to use Claude.")
                else:
                    explain(state, api_key, model, rec)
        texts = rec.job_texts([r.job_id for r in state["results"]])
        st.markdown(f"Top {len(state['results'])} jobs, best first:")
        for i, r in enumerate(state["results"], 1):
            show_job(i, r, rec, skill_names, texts.get(r.job_id, ""))


main()
