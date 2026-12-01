"""Day 2-3: missing keywords + resume improvement suggestions (LLM, JSON output)."""
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

MAX_RESUME_CHARS = 12000
MAX_JD_CHARS = 6000


# ---------- Output shapes (Pydantic) ----------
class KeywordResult(BaseModel):
    matched_skills: list[str] = Field(
        description="Skills/tools the job description asks for that the resume clearly shows."
    )
    missing_keywords: list[str] = Field(
        description="Skills/tools the job description asks for that the resume does NOT show, most important first."
    )


class Suggestion(BaseModel):
    chunk_id: int | None = Field(
        default=None,
        description="Number of the resume excerpt this suggestion is about, or null if it proposes a new line/section.",
    )
    section: str = Field(description="Resume section, e.g. Projects, Skills, Summary.")
    suggestion: str = Field(description="One specific, actionable improvement.")


class SuggestionResult(BaseModel):
    suggestions: list[Suggestion]


# ---------- Prompts ----------
KEYWORD_SYSTEM = """You are an expert technical recruiter.
Compare a RESUME with a JOB DESCRIPTION.

1. List the concrete skills, tools, technologies and qualifications the job description asks for.
2. matched_skills = those clearly present in the resume (treat synonyms as a match, e.g. "ML" = "Machine Learning").
3. missing_keywords = asked for by the job description but NOT found in the resume.

Rules:
- Be concrete ("Docker", "REST APIs", "SQL"), not vague ("team player").
- At most 15 missing_keywords, most important first.
- Never invent anything that is not in the job description.
Reply with JSON only.

{format_instructions}"""

SUGGEST_SYSTEM = """You are a career coach improving a resume for one specific job.
You get the JOB DESCRIPTION, the MISSING KEYWORDS and numbered RESUME EXCERPTS.

Write 3 to 6 specific, actionable suggestions.
- Each suggestion points to ONE excerpt via chunk_id (use null only for a brand-new line or section).
- NEVER tell the candidate to claim a skill they do not have. Say "if you have used X, mention it in ..." or "consider learning X".
- Prefer concrete rewrites ("Add the tools you used to this bullet") over generic advice.
Reply with JSON only.

{format_instructions}"""


# ---------- Helpers ----------
def _run_chain(chain, inputs: dict, retries: int = 1):
    """LLMs sometimes return slightly broken JSON; try once more before failing."""
    last_error = None
    for _ in range(retries + 1):
        try:
            return chain.invoke(inputs)
        except Exception as error:  # parsing / validation error
            last_error = error
    raise RuntimeError(f"The model returned an unusable answer: {last_error}")


def format_chunks(docs) -> str:
    return "\n\n".join(
        f"[Chunk {d.metadata.get('chunk_id', '?')} | page {d.metadata.get('page', 0) + 1}]\n{d.page_content}"
        for d in docs
    )


# ---------- Day 2: keywords ----------
def extract_keywords(llm, resume_text: str, jd_text: str) -> KeywordResult:
    parser = PydanticOutputParser(pydantic_object=KeywordResult)
    prompt = ChatPromptTemplate.from_messages(
        [("system", KEYWORD_SYSTEM), ("human", "RESUME:\n{resume}\n\nJOB DESCRIPTION:\n{jd}")]
    ).partial(format_instructions=parser.get_format_instructions())
    chain = prompt | llm | parser
    return _run_chain(chain, {"resume": resume_text[:MAX_RESUME_CHARS], "jd": jd_text[:MAX_JD_CHARS]})


# ---------- Day 3: suggestions grounded in retrieved resume chunks ----------
def generate_suggestions(llm, retriever, jd_text: str, missing_keywords: list[str]) -> SuggestionResult:
    # RAG step: fetch the resume chunks most related to the job description
    docs = retriever.invoke(jd_text[:MAX_JD_CHARS])

    parser = PydanticOutputParser(pydantic_object=SuggestionResult)
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SUGGEST_SYSTEM),
            (
                "human",
                "JOB DESCRIPTION:\n{jd}\n\nMISSING KEYWORDS: {missing}\n\nRESUME EXCERPTS:\n{excerpts}",
            ),
        ]
    ).partial(format_instructions=parser.get_format_instructions())
    chain = prompt | llm | parser
    return _run_chain(
        chain,
        {
            "jd": jd_text[:MAX_JD_CHARS],
            "missing": ", ".join(missing_keywords) or "none",
            "excerpts": format_chunks(docs),
        },
    )
