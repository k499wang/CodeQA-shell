from __future__ import annotations
from pathlib import Path
from typing import List, Dict, Any
from .filters import load_gitignore, should_skip, LANG_BY_EXT
from .chunkers import chunk_file, Chunk
from .embeddings import embed_texts
from .pine_store import PineConf, get_index, upsert_vectors, fetch_ids
from .utils import load_state, save_state, file_sha1, sha1_bytes

def _embed_payload(c: Chunk) -> str:
    header = (
        f"{c.symbol_kind.upper()} {c.symbol_name} in {Path(c.file_path).name} ({c.language})\n"
        f"Lines {c.start_line}-{c.end_line}\n"
    )
    return header + "\n" + c.text

def index_repo(
    root: Path,
    settings,
    force: bool = False,          # <- NEW
) -> None:
    state = load_state()
    gi = load_gitignore(root)
    namespace = sha1_bytes(str(root.resolve()).encode())[:12]
    pine = get_index(
        PineConf(settings.pinecone_api_key, settings.pinecone_index,
                 settings.pinecone_cloud, settings.pinecone_region),
        dim=3072  # keep whatever you already use; if you added a helper, call it here
    )

    # Discover candidate files
    candidates: List[Path] = []
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        if should_skip(p, root, settings.max_file_bytes, gi):
            continue
        if p.suffix.lower() not in LANG_BY_EXT:
            continue
        candidates.append(p)

    # Fast unchanged detection (mtime/size) — skip if both match and not forcing
    to_process: List[Path] = []
    for fp in candidates:
        fkey = str(fp)
        try:
            st = fp.stat()
            mtime = int(st.st_mtime_ns)
            size = int(st.st_size)
        except Exception:
            mtime, size = -1, -1

        prev = state.get("files", {}).get(fkey)
        if (not force) and prev and prev.get("mtime") == mtime and prev.get("size") == size:
            continue
        to_process.append(fp)

    # Nothing changed → early exit
    if not to_process and not force:
        save_state(state)
        return

    # Chunk and update state for changed files
    chunks: List[Chunk] = []
    for fp in to_process:
        lang = LANG_BY_EXT.get(fp.suffix.lower(), "text")
        cs = chunk_file(fp, lang)
        for c in cs:
            if len(c.text) > settings.max_chunk_chars:
                c.text = c.text[:settings.max_chunk_chars]
        chunks.extend(cs)

        # record metadata (sha1 + mtime/size) for future fast-skip
        try:
            st = fp.stat()
            mtime = int(st.st_mtime_ns)
            size = int(st.st_size)
        except Exception:
            mtime, size = -1, -1
        sh = file_sha1(fp)
        state.setdefault("files", {})[str(fp)] = {
            "sha1": sh,
            "mtime": mtime,
            "size": size,
            "nchunks": len(cs),
        }

    # Build IDs for new/changed chunks
    ids: List[str] = []
    for c in chunks:
        mid = sha1_bytes((c.file_path + c.symbol_kind + c.symbol_name + c.text).encode())[:16]
        ids.append(f"{c.file_path}:{c.start_line}-{c.end_line}:{mid}")

    # Skip upserts for chunks that already exist in Pinecone (unless forcing)
    existing_map = fetch_ids(pine, namespace, ids)  # returns {id: {...}}
    existing_ids = set(existing_map.keys())

    to_embed_payloads: List[str] = []
    upserts: List[Dict[str, Any]] = []
    for c, cid in zip(chunks, ids):
        if (not force) and (cid in existing_ids):
            continue
        to_embed_payloads.append(_embed_payload(c))
        upserts.append({
            "id": cid,
            "values": [],  # set after embedding
            "metadata": {
                "file": c.file_path,
                "lang": c.language,
                "kind": c.symbol_kind,
                "name": c.symbol_name,
                "start": c.start_line,
                "end": c.end_line,
                "text": c.text[:1000],
            }
        })

    # If nothing to embed, we’re done
    if not to_embed_payloads:
        save_state(state)
        return

    # Embed and upsert
    vecs = embed_texts(to_embed_payloads, settings.embed_model, settings.openai_api_key)
    for i, v in enumerate(vecs):
        upserts[i]["values"] = v
    upsert_vectors(pine, namespace, upserts)

    save_state(state)
