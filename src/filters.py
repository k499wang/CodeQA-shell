from __future__ import annotations
import re
from pathlib import Path
from pathspec import PathSpec

BINARY_EXTS = {
    ".png",".jpg",".jpeg",".gif",".webp",".pdf",".zip",".gz",".xz",".7z",
    ".jar",".class",".so",".dylib",".dll",".exe",".bin",".svg",".ico",
    ".woff",".woff2",".ttf"
}
SKIP_DIRS = {
    ".git","node_modules","dist","build",".next","out","coverage","target",
    "__pycache__",".venv","venv",".idea",".vscode"
}
SKIP_FILES_PAT = re.compile(
    r"(^|/)(package-lock\.json|pnpm-lock\.yaml|yarn\.lock|poetry\.lock|"
    r"Cargo\.lock|go\.sum|Pipfile\.lock|\.DS_Store|Thumbs\.db)$"
)
MINIFIED = re.compile(r"\.min\.(js|css)$", re.I)

def load_gitignore(root: Path) -> PathSpec | None:
    gi = root / ".gitignore"
    if gi.exists():
        return PathSpec.from_lines("gitwildmatch", gi.read_text().splitlines())
    return None

def is_text_file(path: Path) -> bool:
    try:
        with open(path, "rb") as f:
            chunk = f.read(4096)
        if not chunk:
            return True
        # heuristic
        bad = sum(b == 0 for b in chunk)
        return bad / len(chunk) < 0.02
    except Exception:
        return False

def should_skip(path: Path, root: Path, max_bytes: int, gi: PathSpec | None) -> bool:
    rel = path.relative_to(root)
    if any(part in SKIP_DIRS for part in rel.parts):
        return True
    if MINIFIED.search(path.name):
        return True
    if SKIP_FILES_PAT.search(str(rel)):
        return True
    if path.suffix.lower() in BINARY_EXTS:
        return True
    if gi and gi.match_file(str(rel)):
        return True
    try:
        if path.stat().st_size > max_bytes:
            return True
    except Exception:
        return True
    return not is_text_file(path)

LANG_BY_EXT = {
    ".py": "python",
    ".rs": "rust",
    ".java": "java",
    ".js": "javascript",
    ".ts": "typescript",
    ".tsx": "tsx",          
    ".jsx": "javascript",
    ".go": "go",
    ".c": "c", ".h": "c",
    ".cpp": "cpp", ".hpp": "cpp", ".cc": "cpp",
    ".md": "markdown",
}