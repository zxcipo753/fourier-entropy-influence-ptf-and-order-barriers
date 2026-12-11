#!/usr/bin/env python3
"""Master verification runner for all pure-stdlib FEI/FMEI checks."""
import ast
import os
import subprocess
import sys


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    scripts = ["verify_covers.py", "verify_obstructions.py", "verify_ptf_barriers.py"]
    for fn in scripts + ["verify_all.py"]:
        fp = os.path.join(here, fn)
        with open(fp, "r", encoding="utf-8") as f:
            tree = ast.parse(f.read())
        n_asserts = sum(1 for node in ast.walk(tree) if isinstance(node, ast.Assert))
        if n_asserts != 0:
            raise RuntimeError(f"Found {n_asserts} ast.Assert statements in {fn}")
    env = dict(os.environ, OMP_NUM_THREADS="1")
    flags = ["-O", "-I", "-B"] if not __debug__ else ["-I", "-B"]
    for fn in scripts:
        fp = os.path.join(here, fn)
        res = subprocess.run([sys.executable] + flags + [fp], capture_output=True, text=True, env=env)
        if res.returncode != 0:
            raise RuntimeError(f"{fn} failed:\n{res.stdout}\n{res.stderr}")
        print(f"=== {fn} ===\n{res.stdout.strip()}")
    print("PASS")


if __name__ == "__main__":
    main()
