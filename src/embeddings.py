from __future__ import annotations
from typing import List
from openai import OpenAI

def embed_texts(texts: List[str], model: str, api_key: str) -> List[List[float]]:
    client = OpenAI(api_key=api_key)
    # OpenAI handles batching internally when we pass a list
    res = client.embeddings.create(model=model, input=texts)
    return [d.embedding for d in res.data]
