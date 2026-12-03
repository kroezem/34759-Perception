"""Export every instructor notebook to a plain, searchable .py file.

Writes Weekly-Projects/Week-XX/Instructor-Solutions/code/<notebook name>.py. Markdown cells become
comments, IPython magics/shell lines are commented out, outputs are dropped. The notebooks
themselves are not modified. Re-run after adding notebooks:

    python tools/export_instructor_code.py      (from Handbook/)
"""
import json
import re
from pathlib import Path

root = Path(__file__).resolve().parents[2] / "Weekly-Projects"
count = 0
for nb_path in sorted(root.glob("Week-*/Instructor-Solutions/*.ipynb")):
    nb = json.loads(nb_path.read_text())
    week = nb_path.parts[-3]
    out = [f'"""{week} instructor solution: {nb_path.name}',
           "Auto-exported for searching (Cmd+Shift+F). Original notebook is unchanged next to this folder.",
           'Data paths refer to the original exercise folder."""', ""]
    for i, cell in enumerate(nb["cells"]):
        src = "".join(cell["source"]).rstrip()
        if not src:
            continue
        if cell["cell_type"] == "markdown":
            out.append("# " + "\n# ".join(src.splitlines()))
        elif cell["cell_type"] == "code":
            lines = [("# " + l) if re.match(r"\s*[!%]", l) else l for l in src.splitlines()]
            out.append(f"# %% [cell {i}]\n" + "\n".join(lines))
        out.append("")
    dest = nb_path.parent / "code" / (re.sub(r"[^\w.-]+", "_", nb_path.stem) + ".py")
    dest.parent.mkdir(exist_ok=True)
    dest.write_text("\n".join(out) + "\n")
    count += 1
    print(dest.relative_to(root.parent))
print(f"{count} notebooks exported")
