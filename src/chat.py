"""Day 4: conversational RAG - ask follow-up questions about the resume.

Flow for every question:
  1. If there is chat history, rewrite the question so it stands alone
     ("and the second one?" -> "How can I improve my second project bullet?").
  2. Retrieve the most relevant resume chunks from Chroma.
  3. Answer using ONLY those chunks (+ the job description), citing [Chunk n].
"""
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

REWRITE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "Rewrite the user's latest question so it can be understood without the chat history. "
            "Do NOT answer it. Return only the rewritten question.",
        ),
        MessagesPlaceholder("history"),
        ("human", "{question}"),
    ]
)

ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a friendly, honest career coach.\n"
            "Answer using ONLY the resume excerpts and the job description below.\n"
            "If the resume does not contain the answer, say so plainly - never invent experience.\n"
            "Cite the excerpts you used like [Chunk 3].\n\n"
            "JOB DESCRIPTION:\n{jd}\n\nRESUME EXCERPTS:\n{context}",
        ),
        MessagesPlaceholder("history"),
        ("human", "{question}"),
    ]
)


def to_messages(history: list[dict]):
    """[{'role': 'user'|'assistant', 'content': str}] -> LangChain messages."""
    return [
        HumanMessage(content=m["content"]) if m["role"] == "user" else AIMessage(content=m["content"])
        for m in history
    ]


def format_docs(docs) -> str:
    return "\n\n".join(
        f"[Chunk {d.metadata.get('chunk_id', '?')} | page {d.metadata.get('page', 0) + 1}]\n{d.page_content}"
        for d in docs
    )


def rewrite_question(llm, history: list[dict], question: str) -> str:
    if not history:
        return question
    chain = REWRITE_PROMPT | llm | StrOutputParser()
    return chain.invoke({"history": to_messages(history[-6:]), "question": question}).strip() or question


def answer_question(llm, retriever, jd_text: str, history: list[dict], question: str):
    """Returns (answer_text, retrieved_docs). `history` must NOT include `question`."""
    standalone = rewrite_question(llm, history, question)
    docs = retriever.invoke(standalone)
    chain = ANSWER_PROMPT | llm | StrOutputParser()
    answer = chain.invoke(
        {
            "jd": jd_text[:4000],
            "context": format_docs(docs),
            "history": to_messages(history[-6:]),
            "question": question,
        }
    )
    return answer, docs
