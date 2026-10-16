"""Prompt templates, kept separate from logic so they are easy to tweak."""

NOT_FOUND = "I couldn't find that information in the document."


def keyword_rewrite(question: str) -> str:
    return (
        "Rewrite this question as a short keyword search query using the wording "
        "a formal document would use. Return only the query.\n\n" + question
    )


def standalone_question(history: str, question: str) -> str:
    return (
        "Given the conversation history and a follow-up question, rewrite the follow-up "
        "as a standalone question that includes any implied context. "
        "Return only the question.\n\n"
        f"History:\n{history}\nFollow-up question: {question}\n\nStandalone question:"
    )


def answer(history: str, context: str, question: str) -> str:
    return f"""You are a helpful assistant answering questions about a PDF document.

Answer ONLY using the provided context. Use the conversation history for continuity,
but do not take facts from it that the context does not support.
Write in plain text without markdown formatting.
If the answer is not in the context, respond exactly: "{NOT_FOUND}"

Conversation history:
{history}

Context:
{context}

Question:
{question}
"""
