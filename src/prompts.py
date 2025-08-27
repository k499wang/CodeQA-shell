HYDE_SYSTEM = (
    "You generate a very short hypothetical answer or code sketch that "
    "would help retrieve the most relevant code for a user query."
)
HYDE_USER = "Query:\n{query}\n\nShort hypothetical answer (<=120 words):"

ANSWER_SYSTEM = (
    "You are a precise codebase assistant. Use the retrieved snippets (with file paths "
    "and line ranges) to answer."
)
ANSWER_USER = """Question:
{query}

Context (blocks start with FILE and LINES):
{context}

Answer with references to FILE and LINES."""
