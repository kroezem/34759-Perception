"""Run every recipe in Site/recipes/ and fail loudly if any of them errors. Run after editing a recipe."""
import subprocess, sys
from pathlib import Path
root = Path(__file__).resolve().parents[1]
failed = []
for f in sorted((root / "recipes").glob("*.py")):
    r = subprocess.run([sys.executable, str(f)], capture_output=True, text=True, timeout=300, cwd=root / "recipes")
    print(("ok   " if r.returncode == 0 else "FAIL ") + f.name)
    if r.returncode:
        failed.append(f.name); print(r.stderr[-2000:])
sys.exit(1 if failed else 0)
