from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Dict, List
from pinecone import Pinecone, ServerlessSpec

@dataclass
class PineConf:
    api_key: str
    index: str
    cloud: str
    region: str

def get_index(conf: PineConf, dim: int):
    pc = Pinecone(api_key=conf.api_key)
    names = [ix.name for ix in pc.list_indexes()]
    if conf.index not in names:
        pc.create_index(
            name=conf.index,
            dimension=dim,
            metric="cosine",
            spec=ServerlessSpec(cloud=conf.cloud, region=conf.region),
        )
    return pc.Index(conf.index)

def upsert_vectors(index, namespace: str, items: List[Dict[str, Any]]):
    if not items:
        return
    index.upsert(vectors=items, namespace=namespace)

def fetch_ids(index, namespace: str, ids: list[str]) -> dict[str, dict]:
    """
    Return {id: record, ...} for any ids that exist.
    Works across SDK flavors (object or dict response).
    """
    if not ids:
        return {}
    resp = index.fetch(ids=ids, namespace=namespace)

    # Newer SDK: typed response with `.vectors`
    vectors = getattr(resp, "vectors", None)
    if vectors is not None:
        return vectors or {}

    # Dict-like fallback
    if isinstance(resp, dict):
        return resp.get("vectors", {}) or {}

    # Last resort
    to_dict = getattr(resp, "to_dict", None)
    if callable(to_dict):
        d = to_dict()
        if isinstance(d, dict):
            return d.get("vectors", {}) or {}

    return {}
