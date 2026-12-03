"""Run every top-level demonstration from the VS Code folder."""
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
# Run each example as a fresh script using the current interpreter. Separate processes prevent one
# demo's imports or global state affecting the next.
for script in sorted((root / "examples").glob("[0-9][0-9]_*.py")):
    # Skip the dataset CLI: unlike self-checking demos it requires a real command and files. Run
    # other examples from the handbook root so their relative paths agree.
    if script.name.endswith("_your_files.py"):
        continue
    print(f"\n--- {script.name}", flush=True)
    subprocess.run([sys.executable, str(script)], cwd=root, check=True, timeout=120)
# Then the copy-paste cookbook and the Markdown links/anchors.
for tool in ("check_cookbook.py", "check_links.py"):
    print(f"\n--- {tool}", flush=True)
    subprocess.run([sys.executable, str(root / "tools" / tool)], cwd=root, check=True, timeout=300)
print("\nAll example checks passed.")
