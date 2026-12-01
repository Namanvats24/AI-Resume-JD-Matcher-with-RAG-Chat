<div align="center">

# 🎯 AI Resume/JD Matcher with RAG Chat

**Upload a resume, paste a job description, and get a match score, missing keywords, grounded improvement suggestions, and a chat to improve your resume.**

<br>

<a href="https://ai-resume-jd-matcher-with-rag-chat-omlg.streamlit.app/">
  <img src="https://img.shields.io/badge/🚀_Live_Demo-Open_App-bd93f9?style=for-the-badge&labelColor=282a36" alt="Live Demo" />
</a>

<br><br>

<img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python" />
<img src="https://img.shields.io/badge/LangChain-1C3C3C?style=flat-square&logo=langchain&logoColor=white" alt="LangChain" />
<img src="https://img.shields.io/badge/HuggingFace-FFD21E?style=flat-square&logo=huggingface&logoColor=black" alt="HuggingFace" />
<img src="https://img.shields.io/badge/ChromaDB-ffb86c?style=flat-square" alt="ChromaDB" />
<img src="https://img.shields.io/badge/Groq-F55036?style=flat-square" alt="Groq" />
<img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white" alt="Streamlit" />

</div>

---

## 🔗 Live App

👉 **https://ai-resume-jd-matcher-with-rag-chat-omlg.streamlit.app/**

Visitors only upload a resume and paste a job description. No API key is needed. If the app shows a "wake up" button, click it and wait a moment.

## ✨ What it does

Upload a resume (PDF), paste a job description, and get:

- a **match score** (semantic similarity + keyword coverage)
- **matched and missing keywords**
- **improvement suggestions** that point to the exact resume excerpt they refer to
- a **chat** (RAG with message history) to ask follow-up questions like *"How can I improve my projects section for this job?"*

The app uses the owner's server-side Groq key. Resume PDFs are temporarily written to disk for parsing and then deleted. Relevant resume and job description text is sent to Groq for AI processing, so avoid uploading anything you don't want shared.

## ⚙️ How it works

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

**Score design.** Small embedding models only read about 256 tokens, so a whole resume is not embedded in one go. Each job-description chunk is matched to its most similar resume chunk, and those best similarities are averaged, then scaled to 0-100 (`SIM_LOW` / `SIM_HIGH` in `src/config.py`). Overall score = 60% semantic similarity + 40% keyword coverage. It is a guide, not a verdict.

## 🛠️ Tech stack

Python, LangChain, HuggingFace embeddings (`all-MiniLM-L6-v2`), Chroma, Groq (LLM), Pydantic, Streamlit.

## 📁 Project structure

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

## 💻 Run locally

Requires **Python 3.10 or newer**.

```bash
git clone https://github.com/Namanvats24/AI-Resume-JD-Matcher-with-RAG-Chat.git
cd AI-Resume-JD-Matcher-with-RAG-Chat

python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Mac/Linux

pip install -r requirements.txt
```

Add your Groq API key (get one at https://console.groq.com) in **one** of two ways:

```bash
# Option 1: a .env file in the project folder
echo 'GROQ_API_KEY=your_key' > .env

# Option 2: Streamlit secrets
mkdir -p .streamlit
echo 'GROQ_API_KEY = "your_key"' > .streamlit/secrets.toml
```

Then start the app:

```bash
streamlit run app.py
```

The default model is `openai/gpt-oss-120b`. Override it with `GROQ_MODEL` in `.env` (see https://console.groq.com/docs/models).

Quick test of the ingestion step only (no API key needed):

```bash
python -m src.ingest data/resume.pdf
```

Run the tests: `pip install pytest && pytest -q`

## 🚀 Deploy (Streamlit Community Cloud)

1. Push this repo to GitHub (keep it public and never commit real resumes).
2. On https://share.streamlit.io choose the repo and `app.py`, and set **Python 3.11** in Advanced settings.
3. In **Advanced settings → Secrets** add: `GROQ_API_KEY = "your_key"`.
4. `.env` and `.streamlit/secrets.toml` are listed in `.gitignore`, so they are never committed. All visitors share the owner's Groq quota.

## ⚠️ Limitations

- Scanned (image-only) PDFs are not supported. The PDF must contain selectable text.
- The score is heuristic. Embeddings capture meaning but not seniority or years of experience.
- LLM output can vary between runs.

## 🗺️ Roadmap

- [x] PDF ingestion (load, chunk, embed, store in Chroma)
- [x] Semantic match score
- [x] Missing keywords
- [x] Suggestions grounded in resume chunks
- [x] Streamlit UI
- [x] Chat with message history
- [x] Live deployment
- [ ] Evaluation of retrieval quality (RAGAS)

## 👤 Author

**Naman Vats**

[![GitHub](https://img.shields.io/badge/GitHub-Namanvats24-bd93f9?style=flat-square&logo=github&logoColor=white&labelColor=282a36)](https://github.com/Namanvats24)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Naman_Vats-ff79c6?style=flat-square&logo=linkedin&logoColor=white&labelColor=282a36)](https://www.linkedin.com/in/naman-vats-191954340)

---

<p align="center">⭐ If you like this project, give it a star! ⭐</p>
