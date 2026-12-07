"""One-off: write images/slides/<deck>/text.json = {page: text} using pdftotext, for search."""
import json, re, subprocess
from pathlib import Path
root = Path(__file__).resolve().parents[1]
slides_pdf = root.parents[1] / "Lecture Slides"
for pdf in sorted(slides_pdf.glob("Week*.pdf")):
    m = re.match(r"Week (\d+) - (.*)\.pdf", pdf.name)
    slug = re.sub(r"[^a-z0-9]+", "-", f"w{m.group(1)}-{m.group(2)}".lower()).strip("-")
    out = root / "images" / "slides" / slug
    n = len(list(out.glob("p-*.png")))
    text = {}
    for p in range(1, n + 1):
        t = subprocess.run(["pdftotext", "-f", str(p), "-l", str(p), "-layout", str(pdf), "-"],
                           capture_output=True, text=True).stdout
        t = "\n".join(re.sub(r"\s{2,}", "  ", ln).strip() for ln in t.splitlines()
                      if ln.strip() and "Electrical and Photonics" not in ln)
        text[str(p)] = t
    (out / "text.json").write_text(json.dumps(text, ensure_ascii=False, indent=0))
    print(slug, n)
