# ragcode/cli.py
from __future__ import annotations
import sys  # readline for nicer UX on mac/linux
import typer
from pathlib import Path
from rich import print
from openai import OpenAI
from rapidfuzz import process
from .config import load_settings
from .indexer import index_repo
from .embeddings import embed_texts
from .pine_store import PineConf, get_index
from .utils import load_state, save_state, sha1_bytes
from .session import ChatSession

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.markdown import Markdown

app = typer.Typer(add_completion=False)

def _namespace_for(path: Path) -> str:
    return sha1_bytes(str(path.resolve()).encode())[:12]

def _ensure_indexed(repo: Path, s) -> None:
    # If we have zero tracked files, or user asks, re-index.
    st = load_state()
    if not st.get("files"):
        print("[yellow]No tracked files yet — indexing…[/yellow]")
        index_repo(repo, s)

@app.command()
def index(path: str = "."):
    """Index the repo at PATH (respects .gitignore; skips noise)."""
    s = load_settings()
    root = Path(path).resolve()
    print(f"[bold]Indexing[/bold] {root} …")
    index_repo(root, s)
    print(":sparkles: done")

@app.command()
def ask(q: str, path: str = "."):
    """Ask a single question about the repo at PATH (defaults to cwd)."""
    s = load_settings()
    print(_single_answer(q, Path(path), s))

def _retrieve_blocks(q: str, repo: Path, s) -> tuple[list, str]:
    ns = _namespace_for(repo)
    pine = get_index(PineConf(s.pinecone_api_key, s.pinecone_index, s.pinecone_cloud, s.pinecone_region), dim=3072)
    client = OpenAI(api_key=s.openai_api_key)

    # HyDE
    hyde_text = ""
    if s.hyde:
        hyde_text = client.chat.completions.create(
            model=s.chat_model,
            messages=[
                {"role":"system","content":"Write a short hypothetical answer or function outline to help retrieval."},
                {"role":"user","content":f"Query:\n{q}\n\nShort hypothetical answer (<=120 words):"}
            ],
            temperature=0.2
        ).choices[0].message.content or ""

    embeds = embed_texts(([q, hyde_text] if hyde_text else [q]), s.embed_model, s.openai_api_key)
    base_vec = embeds[0]
    res = pine.query(vector=base_vec, top_k=s.top_k, include_metadata=True, namespace=ns)
    matches = list(res.matches or [])

    if s.hyde and len(embeds) > 1:
        res2 = pine.query(vector=embeds[1], top_k=s.top_k, include_metadata=True, namespace=ns)
        pool = {}
        for m in (matches + list(res2.matches or [])):
            if m.id not in pool or m.score > pool[m.id].score:
                pool[m.id] = m
        matches = sorted(pool.values(), key=lambda m: m.score, reverse=True)[:s.top_k]

    # Optional LLM rerank
    if s.rerank and matches:
        client = OpenAI(api_key=s.openai_api_key)
        scored = []
        for m in matches:
            md = m.metadata or {}
            snippet = f"FILE: {md.get('file')} LINES: {md.get('start')}-{md.get('end')}\n{(md.get('text') or '')[:2000]}"
            r = client.chat.completions.create(
                model=s.chat_model,
                messages=[
                    {"role":"system","content":"Return only a number 1-5 for relevance."},
                    {"role":"user","content":f"Query:\n{q}\n\nSnippet:\n```\n{snippet}\n```\nScore (1-5):"}
                ],
                temperature=0.0
            ).choices[0].message.content.strip()
            try:
                scored.append((int(r), m))
            except:
                scored.append((3, m))
        matches = [m for _, m in sorted(scored, key=lambda x: x[0], reverse=True)]

    blocks = []
    for m in matches[: min(6, len(matches))]:
        md = m.metadata or {}
        blocks.append(
            f"FILE: {md.get('file')}\nLINES: {md.get('start')}-{md.get('end')}\n---\n{md.get('text','')}\n"
        )
    return blocks, "\n\n".join(blocks)

def _single_answer(q: str, repo: Path, s) -> str:
    _ensure_indexed(repo, s)
    blocks, context = _retrieve_blocks(q, repo, s)
    client = OpenAI(api_key=s.openai_api_key)
    answer = client.chat.completions.create(
        model=s.chat_model,
        messages=[
            {"role":"system","content":"You answer precisely and cite FILE + LINES."},
            {"role":"user","content":f"Question:\n{q}\n\nContext:\n{context}\n\nAnswer with references."}
        ],
        temperature=0.2
    ).choices[0].message.content
    return answer or "(no answer)"

def _stream_answer(messages, client: OpenAI, model: str):
    # Optional: if you want streaming output. Fallback to non-stream if not supported.
    try:
        stream = client.chat.completions.create(model=model, messages=messages, temperature=0.2, stream=True)
        out = []
        for chunk in stream:
            delta = chunk.choices[0].delta.content or ""
            out.append(delta)
            sys.stdout.write(delta); sys.stdout.flush()
        print()
        return "".join(out)
    except Exception:
        # fallback non-stream
        msg = client.chat.completions.create(model=model, messages=messages, temperature=0.2)
        text = msg.choices[0].message.content or ""
        print(text)
        return text

@app.command()
def chat(path: str = "."):
    """
    Claude Code–style REPL. Type a question, or:
      /reindex, /open file:10-60, /files needle, /quit
    """
    s = load_settings()
    repo = Path(path).resolve()
    _ensure_indexed(repo, s)

    # prime file list for /files
    st = load_state()
    file_list = sorted(st.get("files", {}).keys())

    session = ChatSession(api_key=s.openai_api_key, chat_model=s.chat_model)
    client = OpenAI(api_key=s.openai_api_key)
    console = Console()

    console.print(Panel.fit(
        f"[b]ragcode[/b] — {repo}\n[i]Type /help for commands[/i]",
        title="Chat",
        border_style="cyan",
    ))

    while True:
        try:
            q = Prompt.ask("[cyan]›[/cyan]").strip()  # pretty prompt, no raw tags
        except (EOFError, KeyboardInterrupt):
            # Silent exit—no "Bye." spam
            return

        if not q:
            continue

        # Slash commands
        if q in ("/help", "?"):
            console.print(Panel.fit(
                "/reindex — re-index the repo now\n"
                "/open <file>:<s>-<e> — print snippet (inclusive line range)\n"
                "/files <needle> — fuzzy search files by name\n"
                "/quit — exit",
                title="Help", border_style="cyan"
            ))
            continue

        if q == "/quit":
            return

        if q == "/reindex":
            index_repo(repo, s)  # no logging version
            st = load_state()
            file_list = sorted(st.get("files", {}).keys())
            console.print(Panel.fit(":sparkles: re-indexed", border_style="green"))
            continue

        if q.startswith("/open "):
            target = q.split(" ", 1)[1].strip()
            try:
                fname, rng = target.split(":")
                s_line, e_line = map(int, rng.split("-"))
                p = (repo / fname).resolve()
                lines = p.read_text().splitlines()
                snippet = "\n".join(f"{i+1:>5} │ {line}" for i, line in enumerate(lines[s_line-1:e_line], start=s_line-1))
                console.print(Panel(snippet, title=f"{fname}:{s_line}-{e_line}", border_style="magenta"))
            except Exception as ex:
                console.print(Panel.fit(f"[red]Usage:[/red] /open relative/path.ext:10-60\n{ex}", border_style="red"))
            continue

        if q.startswith("/files "):
            from rapidfuzz import process
            needle = q.split(" ", 1)[1].strip()
            choices = process.extract(needle, file_list, limit=20)
            if not choices:
                console.print(Panel.fit("No matches.", border_style="red"))
                continue
            table = "\n".join(f"{score:>3}  {name}" for name, score, _ in choices)
            console.print(Panel(table, title="Files", border_style="cyan"))
            continue

        # Normal question
        _ensure_indexed(repo, s)
        blocks, context = _retrieve_blocks(q, repo, s)

        msgs = [{"role":"system","content":"You answer precisely and cite FILE + LINES. Keep answers concise unless asked for depth."}]
        msgs += session.build_history_msgs()
        msgs.append({"role":"user","content":f"Question:\n{q}\n\nContext:\n{context}\n\nAnswer with references."})

        # Non-stream answer wrapped in a neat panel
        msg = client.chat.completions.create(model=s.chat_model, messages=msgs, temperature=0.2)
        answer = msg.choices[0].message.content or "(no answer)"
        session.add_turn(q, answer)
        session.maybe_update_summary()

        console.print(Panel(Markdown(answer), title="Answer", border_style="green"))

@app.command()
def stats(path: str = "."):
    """Show cached file count for PATH."""
    _ = path
    st = load_state()
    print(f"{len(st.get('files', {}))} tracked files")

@app.command()
def index(
    path: str = ".",
    force: bool = typer.Option(False, help="Force re-index even if nothing changed"),  # <- NEW
):
    """Index the repo at PATH (respects .gitignore; skips noise)."""
    s = load_settings()
    root = Path(path).resolve()
    index_repo(root, s, force=force)   # <- pass through
    print(":sparkles: done")

@app.command()
def ask(q: str, path: str = "."):
    """Ask a single question about the repo at PATH (defaults to cwd)."""
    s = load_settings()
    repo = Path(path).resolve()
    ans = _single_answer(q, repo, s)
    Console().print(Panel(Markdown(ans), title="Answer", border_style="green"))


@app.command()
def clear():
    """Clear local manifest (does not delete Pinecone vectors)."""
    save_state({"files": {}})
    print("Local state cleared.")

def _ensure_indexed(repo: Path, s) -> None:
    st = load_state()
    if not st.get("files"):
        print("No tracked files yet — indexing…")
        index_repo(repo, s)
        
if __name__ == "__main__":
    app()
