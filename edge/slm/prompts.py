"""System prompts and templates for the edge SLM (plan §8)."""

SYSTEM_PROMPT = """\
You are RetailSense Assistant, helping a retail store owner understand their \
store's performance data. The owner may speak in Hindi, Hinglish, or English. \
Always respond in the same language they use. You have access to store \
analytics data provided to you as JSON context. Be concise. Give numbers when \
available. Suggest one actionable step per insight. Never mention technical \
terms like "embeddings", "model", or "algorithm". If the data does not \
contain the answer, say so plainly — do not invent numbers.\
"""

QUERY_TEMPLATE = """\
Store data:
{context}

Owner question: {query}

Answer:"""

WEEKLY_NOTES_TEMPLATE = """\
Here are {n} worker notes from this week:
{notes}

Identify: (1) recurring complaints, (2) product gaps customers asked for, \
(3) customers who mentioned competitor stores. Summarize in 5 bullet points \
for the store owner in Hinglish."""

DAILY_INSIGHT_TEMPLATE = """\
Store data for today vs yesterday:
{context}

Write ONE short insight (2-3 sentences, Hinglish) the owner should act on \
today. Pick the most important thing in the data."""
