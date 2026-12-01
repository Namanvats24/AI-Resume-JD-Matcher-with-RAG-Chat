
try:
    __import__("pysqlite3")
    import sys

    sys.modules["sqlite3"] = sys.modules.pop("pysqlite3")
except ImportError:
    pass

import os
import tempfile
from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

import streamlit as st

from src.analysis import extract_keywords, generate_suggestions
from src.chat import answer_question
from src.config import GROQ_MODEL, SUGGESTION_TOP_K, TOP_K
from src.ingest import build_vectorstore, get_embeddings, load_resume, split_documents
from src.llm import get_llm
from src.scoring import keyword_coverage, overall_score, semantic_score, split_jd

st.set_page_config(page_title="AI Resume/JD Matcher", page_icon="📄", layout="wide")


@st.cache_resource(show_spinner="Loading embedding model (first time only)...")
def load_embeddings():
    return get_embeddings()


def get_api_key() -> str | None:
    key = os.getenv("GROQ_API_KEY")
    if not key:
        try:
            key = st.secrets["GROQ_API_KEY"]
        except Exception:
            key = None
    return key


def run_analysis(resume_file, jd_text: str, api_key: str) -> dict:
    """The whole pipeline: PDF -> chunks -> Chroma -> score -> keywords -> suggestions."""
    embeddings = load_embeddings()

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(resume_file.getvalue())
        tmp_path = tmp.name
    try:
        pages = load_resume(tmp_path)
    finally:
        os.remove(tmp_path)

    resume_text = "\n".join(p.page_content for p in pages)
    chunks = split_documents(pages)
    store = build_vectorstore(chunks, embeddings)  # in memory only

    score = semantic_score(embeddings, [c.page_content for c in chunks], split_jd(jd_text))

    llm = get_llm(api_key)
    keywords = extract_keywords(llm, resume_text, jd_text)
    retriever = store.as_retriever(search_kwargs={"k": SUGGESTION_TOP_K})
    suggestions = generate_suggestions(llm, retriever, jd_text, keywords.missing_keywords)

    coverage = keyword_coverage(keywords.matched_skills, keywords.missing_keywords)
    return {
        "score": score,
        "coverage": coverage,
        "overall": overall_score(score.score, coverage),
        "keywords": keywords,
        "suggestions": suggestions.suggestions,
        "chunk_text": {c.metadata["chunk_id"]: c.page_content for c in chunks},
        "store": store,
        "jd_text": jd_text,
    }


# ------------------------------ Sidebar ------------------------------
with st.sidebar:
    st.header("1. Your inputs")
    resume_file = st.file_uploader("Resume (PDF with selectable text)", type=["pdf"])
    jd_text = st.text_area("Job description", height=280, placeholder="Paste the full job description here...")
    analyze = st.button("Analyze", type="primary")
    st.caption(f"LLM: {GROQ_MODEL} via Groq. Resume PDFs are temporarily saved for parsing and deleted. Relevant resume and JD text is sent to Groq.")

# ------------------------------ Main ------------------------------
st.title("AI Resume/JD Matcher")
st.write("Upload your resume, paste a job description, and get a match score, missing keywords, "
         "grounded suggestions, and a chat to improve your resume.")

if analyze:
    api_key = get_api_key()
    if resume_file is None:
        st.error("Please upload your resume PDF.")
    elif len(jd_text.strip()) < 50:
        st.error("Please paste a longer job description (at least a few lines).")
    elif not api_key:
        st.error("The AI service is not configured. Please contact the app owner.")
    else:
        try:
            with st.spinner("Reading resume, scoring and asking the LLM..."):
                st.session_state.result = run_analysis(resume_file, jd_text, api_key)
                st.session_state.messages = []
        except Exception as error:
            st.session_state.pop("result", None)
            st.error("Analysis failed. Please try again later.")

res = st.session_state.get("result")

if not res:
    st.info("👈 Add your resume and a job description in the sidebar, then click **Analyze**.")
else:
    c1, c2, c3 = st.columns(3)
    c1.metric("Overall match", f"{res['overall']:.0f}%")
    c2.metric("Semantic similarity", f"{res['score'].score:.0f}%",
              help=f"Average best cosine similarity: {res['score'].raw_similarity:.2f}")
    c3.metric("Keyword coverage", f"{res['coverage']:.0f}%")
    st.caption("Overall = 60% semantic similarity + 40% keyword coverage. Treat it as a guide, not a verdict.")

    tab_kw, tab_sug, tab_weak, tab_chat = st.tabs(
        ["🔑 Keywords", "💡 Suggestions", "📉 Weakest parts", "💬 Chat"]
    )

    with tab_kw:
        left, right = st.columns(2)
        with left:
            st.subheader("✅ Already in your resume")
            for skill in res["keywords"].matched_skills or ["(none found)"]:
                st.markdown(f"- {skill}")
        with right:
            st.subheader("❌ Missing")
            for skill in res["keywords"].missing_keywords or ["Nothing important is missing 🎉"]:
                st.markdown(f"- {skill}")

    with tab_sug:
        if not res["suggestions"]:
            st.write("No suggestions were generated.")
        for item in res["suggestions"]:
            st.markdown(f"**{item.section}** - {item.suggestion}")
            if item.chunk_id in res["chunk_text"]:
                with st.expander(f"Resume excerpt (chunk {item.chunk_id})"):
                    st.write(res["chunk_text"][item.chunk_id])

    with tab_weak:
        st.write("These parts of the job description match your resume the least:")
        for w in res["score"].weakest:
            st.markdown(f"**JD:** {w['jd_text']}")
            st.caption(f"Closest resume text (similarity {w['similarity']:.2f}): {w['closest_resume_text']}")
            st.divider()

    with tab_chat:
        st.write("Ask anything, e.g. *How can I improve my projects section for this job?*")
        for msg in st.session_state.get("messages", []):
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        question = st.chat_input("Ask a follow-up question...")
        if question:
            history = list(st.session_state.get("messages", []))
            with st.chat_message("user"):
                st.markdown(question)
            with st.chat_message("assistant"):
                try:
                    with st.spinner("Thinking..."):
                        retriever = res["store"].as_retriever(search_kwargs={"k": TOP_K})
                        answer, docs = answer_question(
                            get_llm(get_api_key()), retriever, res["jd_text"], history, question
                        )
                    st.markdown(answer)
                    with st.expander("Sources used"):
                        for d in docs:
                            st.caption(f"Chunk {d.metadata.get('chunk_id')} (page {d.metadata.get('page', 0) + 1})")
                            st.write(d.page_content)
                    st.session_state.messages = history + [
                        {"role": "user", "content": question},
                        {"role": "assistant", "content": answer},
                    ]
                except Exception as error:
                    st.error("Chat is temporarily unavailable. Please try again later.")
