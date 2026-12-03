"""Check every relative Markdown link and #anchor in the exam workspace (Handbook + Weekly-Projects).

    python tools/check_links.py      (from Handbook/)
Anchors use the GitHub/VS Code slug rule: lowercase, drop punctuation except '-' and '_', spaces -> '-'.
"""
import re
import sys
from pathlib import Path
from urllib.parse import unquote

ws = Path(__file__).resolve().parents[2]
files = [p for p in ws.rglob("*.md") if ".venv" not in p.parts]


def slug(text):
    text = re.sub(r"[`*_]{1,2}(.+?)[`*_]{1,2}", r"\1", text)  # strip inline formatting
    text = re.sub(r"\[(.+?)\]\(.+?\)", r"\1", text)
    s = re.sub(r"[^\w\- ]", "", text.strip().lower())
    return s.replace(" ", "-")


def anchors(path, cache={}):
    if path not in cache:
        seen, out = {}, set()
        in_code = False
        for line in path.read_text().splitlines():
            if line.startswith("```"):
                in_code = not in_code
            m = None if in_code else re.match(r"#{1,6}\s+(.*)", line)
            if m:
                s = slug(m.group(1))
                n = seen.get(s, 0)
                out.add(s if n == 0 else f"{s}-{n}")
                seen[s] = n + 1
        cache[path] = out
    return cache[path]


bad = 0
for f in files:
    text = re.sub(r"```.*?```", "", f.read_text(), flags=re.S)
    for link in re.findall(r"\]\(([^)\s]+)\)", text):
        if re.match(r"[a-z]+:", link):
            continue
        target, _, frag = link.partition("#")
        dest = (f.parent / unquote(target)).resolve() if target else f
        if not dest.exists():
            print(f"{f.relative_to(ws)}: missing file -> {link}"); bad += 1
        elif frag and dest.suffix == ".md" and unquote(frag) not in anchors(dest):
            print(f"{f.relative_to(ws)}: missing anchor -> {link}"); bad += 1
print(f"{len(files)} files checked, {bad} broken links")
sys.exit(1 if bad else 0)
