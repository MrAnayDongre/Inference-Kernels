"""AST syntax checker for all Python files in this repo.

This does not import Triton or run GPU kernels. It only verifies that the files
parse successfully.
"""

from __future__ import annotations

import ast
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    files = sorted(p for p in ROOT.rglob("*.py") if ".ipynb_checkpoints" not in str(p))
    failed = []
    for path in files:
        try:
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            print(f"OK {path.relative_to(ROOT)}")
        except SyntaxError as exc:
            failed.append((path, exc))
            print(f"FAIL {path.relative_to(ROOT)}: {exc}")
    if failed:
        raise SystemExit(1)
    print(f"Checked {len(files)} Python files.")


if __name__ == "__main__":
    main()
