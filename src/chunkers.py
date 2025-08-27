# ragcode/chunkers.py
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import List
import re

# Tree-sitter (maintained bundle)
from tree_sitter_language_pack import get_parser  # pip install tree-sitter-language-pack

@dataclass
class Chunk:
    file_path: str
    language: str
    symbol_kind: str   # "function" | "class" | "misc"
    symbol_name: str
    start_line: int
    end_line: int
    text: str

def _node_text(src_bytes: bytes, node) -> str:
    return src_bytes[node.start_byte:node.end_byte].decode(errors="ignore")

# ---------- Python via Tree-sitter ----------
def _collect_python(source: str, file_path: str) -> List[Chunk]:
    parser = get_parser("python")
    tree = parser.parse(source.encode("utf-8"))
    root = tree.root_node
    out: List[Chunk] = []

    def add(node, kind: str, name: str):
        out.append(Chunk(
            file_path=file_path,
            language="python",
            symbol_kind=kind,
            symbol_name=name,
            start_line=node.start_point[0] + 1,
            end_line=node.end_point[0] + 1,
            text=_node_text(source.encode(), node),
        ))

    stack = [root]
    while stack:
        n = stack.pop()
        t = n.type
        if t == "function_definition":
            name = "anonymous"
            for c in n.children:
                if c.type == "identifier":
                    name = _node_text(source.encode(), c); break
            add(n, "function", name)
        elif t == "class_definition":
            name = "AnonymousClass"
            for c in n.children:
                if c.type == "identifier":
                    name = _node_text(source.encode(), c); break
            add(n, "class", name)
        stack.extend(n.children)

    if not out and source.strip():
        out = [Chunk(file_path, "python", "misc", "file", 1, source.count("\n")+1, source)]
    return out

# ---------- JavaScript / TypeScript / TSX via Tree-sitter ----------
def _collect_jsts(source: str, file_path: str, lang: str) -> List[Chunk]:
    # lang is one of "javascript" | "typescript" | "tsx"
    parser = get_parser(lang)
    tree = parser.parse(source.encode("utf-8"))
    root = tree.root_node
    out: List[Chunk] = []

    def add(node, kind: str, name: str):
        out.append(Chunk(
            file_path=file_path,
            language=lang,
            symbol_kind=kind,
            symbol_name=name,
            start_line=node.start_point[0] + 1,
            end_line=node.end_point[0] + 1,
            text=_node_text(source.encode(), node),
        ))

    stack = [root]
    while stack:
        n = stack.pop()
        t = n.type
        if t in ("function_declaration", "method_definition"):
            name = "anonymous"
            for c in n.children:
                if c.type in ("identifier", "property_identifier"):
                    name = _node_text(source.encode(), c); break
            add(n, "function", name)
        elif t in ("class_declaration", "class"):
            name = "AnonymousClass"
            for c in n.children:
                if c.type == "identifier":
                    name = _node_text(source.encode(), c); break
            add(n, "class", name)
        stack.extend(n.children)

    if not out and source.strip():
        out = [Chunk(file_path, lang, "misc", "file", 1, source.count("\n")+1, source)]
    return out

# ---------- Fallback splitter for unknown languages ----------
def _fallback_chunks(source: str, file_path: str, language: str) -> List[Chunk]:
    anchors = re.split(r"\n(?=(def |class |function |export function |interface |struct ))", source)
    if len(anchors) == 1:
        lines = source.splitlines()
        win = 400
        chunks: List[Chunk] = []
        for i in range(0, len(lines), win):
            seg = "\n".join(lines[i:i+win])
            chunks.append(Chunk(file_path, language, "misc", f"segment_{i//win}",
                                i+1, min(len(lines), i+win), seg))
        if not chunks and source.strip():
            chunks = [Chunk(file_path, language, "misc", "file", 1, len(lines) if lines else 1, source)]
        return chunks

    chunks = []
    cur = 1
    for i, p in enumerate(anchors):
        if not p.strip():
            continue
        ln = p.count("\n") + 1
        chunks.append(Chunk(file_path, language, "misc", f"part_{i}", cur, cur+ln-1, p))
        cur += ln
    return chunks

# ---------- Public API ----------
def chunk_file(file_path: Path, language: str) -> List[Chunk]:
    src = file_path.read_text(errors="ignore")
    if language == "python":
        return _collect_python(src, str(file_path))
    if language in ("javascript", "typescript", "tsx"):
        return _collect_jsts(src, str(file_path), language)
    return _fallback_chunks(src, str(file_path), language)
