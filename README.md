# AI Resume/JD Matcher with RAG Chat

Upload a resume (PDF), paste a job description, and get:

- a **match score** (semantic similarity + keyword coverage)
- **matched and missing keywords**
- **improvement suggestions** that point to the exact resume excerpt they refer to
- a **chat** (RAG with message history) to ask follow-up questions like *"How can I improve my projects section for this job?"*

Visitors do not need an API key. The app uses the owner’s server-side Groq key. Resume PDFs are temporarily written to disk for parsing and then deleted. Relevant resume and job description text is sent to Groq for AI processing.

## How it works

```
Resume PDF -> chunks -> HuggingFace embeddings -> Chroma (in memory)
                                   |
Job description -> chunks -> embeddings
                                   |
        +--------------------------+---------------------------+
        |                          |                           |
 semantic score            missing keywords             grounded suggestions
 (best-match cosine        (LLM, JSON output            (retrieve resume chunks,
  per JD chunk)             via Pydantic)                LLM cites chunk ids)
                                   |
                         conversational RAG chat
              (rewrite question -> retrieve -> answer with [Chunk n] citations)
```

**Score design.** Small embedding models only read ~256 tokens, so a whole resume is not
embedded in one go. Each job-description chunk is matched to its most similar resume chunk,
and those best similarities are averaged, then scaled to 0-100 (`SIM_LOW`/`SIM_HIGH` in
`src/config.py`). Overall score = 60% semantic similarity + 40% keyword coverage.
It is a guide, not a verdict.

## Tech stack

Python, LangChain, HuggingFace embeddings (`all-MiniLM-L6-v2`), Chroma, Groq (LLM), Streamlit.

## Project structure

```
app.py              Streamlit UI
src/config.py       settings (chunk size, model names, score calibration)
src/ingest.py       load PDF -> split -> embed -> Chroma
src/scoring.py      semantic score, keyword coverage, overall score
src/analysis.py     missing keywords + suggestions (Pydantic JSON output)
src/chat.py         conversational RAG with history
src/llm.py          LLM factory
tests/              unit tests (no API key needed)
```

## Run locally

```bash
git clone https://github.com/Namanvats24/AI-Resume-JD-Matcher-with-RAG-Chat.git
cd AI-Resume-JD-Matcher-with-RAG-Chat

python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Mac/Linux

pip install -r requirements.txt
mkdir -p .streamlit
# Create .streamlit/secrets.toml with GROQ_API_KEY = "your_key"
streamlit run app.py
```

App owners can get an API key at https://console.groq.com. The default model is `openai/gpt-oss-120b`;
override it with `GROQ_MODEL` in `.env` (see https://console.groq.com/docs/models).

Quick test of the ingestion step only (no API key needed):

```bash
python -m src.ingest data/resume.pdf
```

Run the tests: `pip install pytest && pytest -q`

## Deploy (Streamlit Community Cloud)

1. Push this repo to GitHub (keep it public, never commit real resumes).
2. On https://share.streamlit.io choose the repo and `app.py`.
3. In **Advanced settings -> Secrets** add: `GROQ_API_KEY = "your_key"`.
4. Deploy, then add the live link to this README and your resume. Visitors only upload a resume and paste a job description.
5. Never commit `.streamlit/secrets.toml` or `.env`; add both to `.gitignore`. All visitors share the owner’s Groq quota.

## Limitations

- Scanned (image-only) PDFs are not supported; the PDF must contain selectable text.
- The score is heuristic; embeddings capture meaning but not seniority or years of experience.
- LLM output can vary between runs.

## Roadmap

- [x] PDF ingestion (load, chunk, embed, store in Chroma)
- [x] Semantic match score
- [x] Missing keywords
- [x] Suggestions grounded in resume chunks
- [x] Streamlit UI
- [x] Chat with message history
- [ ] Live deployment
- [ ] Evaluation of retrieval quality (RAGAS)
