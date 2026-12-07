"""Turn a finished mock (EXAM.md + SOLUTIONS.md + ANSWER-KEY.csv) into a handbook page of
questions, answers and short justifications.

Usage (from Site/):
  ../.venv/bin/python tools/make_practice.py <EXAM.md> <SOLUTIONS.md> <ANSWER-KEY.csv> <mock number> <out.md>
"""
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

HEAD = re.compile(r"^## Question (\d+) · (.+?)(?: \((\d+)% of the test grade\))?\s*$", re.M)
WORD = {"C": "Correct", "W": "Wrong", "CORRECT": "Correct", "WRONG": "Wrong"}


def split(text):
    parts = {}
    ms = list(HEAD.finditer(text))
    for i, m in enumerate(ms):
        end = ms[i + 1].start() if i + 1 < len(ms) else len(text)
        parts[int(m.group(1))] = (m.group(2).strip(), m.group(3), text[m.end():end].strip())
    return parts


def answer_table(body, subs):
    """Replace the empty Correct/Wrong boxes of a grid with the key's answer."""
    out = []
    for line in body.splitlines():
        s = line.strip()
        if s.startswith("|") and "Correct" in s and "Wrong" in s and "☐" not in s:
            cells = [c.strip() for c in s.strip("|").split("|")]
            out.append("| " + " | ".join(cells[:-2] + ["Answer"]) + " |")
        elif re.match(r"^\|[\s:|-]+\|$", s) and s.count("|") >= 5:
            cells = s.strip("|").split("|")
            out.append("|" + "|".join(cells[:-1]) + "|")
        elif s.startswith("|") and s.count("☐") == 2:
            cells = [c.strip() for c in s.strip("|").split("|")]
            sub = cells[0].split(".")[-1]
            ans = WORD.get(subs.get(sub, "?").upper(), subs.get(sub, "?"))
            mark = "✅ **Correct**" if ans == "Correct" else "❌ **Wrong**"
            out.append("| " + " | ".join(cells[:-2] + [mark]) + " |")
        else:
            out.append(line)
    return "\n".join(out)


def main():
    exam_p, sol_p, key_p, n, out_p = sys.argv[1:6]
    exam, sols = split(Path(exam_p).read_text()), split(Path(sol_p).read_text())
    key = defaultdict(dict)
    meta = {}
    with open(key_p, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            q = int(r["question"])
            key[q][r["sub"]] = r["answer"]
            meta[q] = r
    lines = [
        "---",
        f'title: "Mock Exam {int(n):02d}: questions and answers"',
        f'nav_title: "Mock {int(n):02d} Q&A"',
        "section: Previous questions",
        f"order: {int(n)}",
        "search_kind: question",
        f'summary: "All 38 questions of Mock Exam {int(n):02d} with the correct answer, why it is right, why each other option is wrong, and the slides it comes from. Search finds these as <b>mock Q</b> results."',
        f'keywords: "mock exam {int(n)} previous questions answers solutions practice"',
        "---",
        "",
        "::: tip How to use this page",
        "Each question is shown as it was asked, followed by its answer. Grid questions have the answer filled in "
        "for every statement. The explanations are short; for the full theory, follow the slide reference to the topic chapter.",
        ":::",
        "",
    ]
    for q in sorted(exam):
        title, weight, body = exam[q]
        m = meta[q]
        week = int(m.get("week") or 0)
        subs = {k: v for k, v in key[q].items() if k}
        lines.append(f"## Q{q} · {title}")
        lines.append("")
        lines.append(f"*Mock {int(n):02d} · Week {week:02d} · {weight or m.get('weight')}%*")
        lines.append("")
        lines.append(answer_table(body, subs) if subs else body)
        lines.append("")
        sol = sols.get(q, ("", "", "(no solution text)"))[2]
        sol = re.sub(r"^\*\*Answer [A-E]\.\*\*\s*", "", sol).strip()
        label = f"Answer: {key[q]['']}" if "" in key[q] else "Answers: " + ", ".join(
            f"{k} {WORD.get(v.upper(), v)}" for k, v in sorted(subs.items(), key=lambda kv: float(kv[0])))
        lines.append(f"::: answer {label}")
        lines.append(sol)
        lines.append(":::")
        lines.append("")
    Path(out_p).write_text("\n".join(lines))
    print(f"wrote {out_p}: {len(exam)} questions")


if __name__ == "__main__":
    main()
