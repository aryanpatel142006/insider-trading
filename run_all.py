"""Run the whole pipeline end to end:  python run_all.py  [--from STEP]

Steps are idempotent: downloads are cached under data/raw and SQL steps rebuild their tables.
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable

STEPS = [
    ("download_sec", [PY, "src/download_sec.py"]),
    ("load_sec", [PY, "src/load_sec.py"]),
    ("transform", ["sql", "transform.sql"]),
    ("events", ["sql", "events.sql"]),
    ("download_prices", [PY, "src/download_prices.py"]),
    ("retry_prices", [PY, "src/download_prices.py", "--retry-missing"]),
    ("download_factors", [PY, "src/download_factors.py"]),
    ("load_prices", [PY, "src/load_prices.py"]),
    ("labels", ["sql", "labels.sql"]),
    ("features", ["sql", "features.sql"]),
    ("checks", [PY, "-m", "pytest", "-q", "tests"]),
    ("event_study", [PY, "src/event_study.py"]),
    ("robustness", [PY, "src/robustness.py"]),
    ("ff_benchmark", [PY, "src/ff_benchmark.py"]),
    ("eda", [PY, "src/eda.py"]),
    ("train", [PY, "src/train.py"]),
    ("model_extras", [PY, "src/model_extras.py"]),
    ("backtest", [PY, "src/backtest.py"]),
    ("schema_diagram", [PY, "src/schema_diagram.py"]),
    ("report_stats", [PY, "src/report_stats.py"]),
    ("app_snapshot", [PY, "src/export_snapshot.py"]),
]


def main():
    names = [s[0] for s in STEPS]
    start = 0
    if "--from" in sys.argv:
        start = names.index(sys.argv[sys.argv.index("--from") + 1])
    for name, cmd in STEPS[start:]:
        t = time.time()
        print(f"==> {name}", flush=True)
        if cmd[0] == "sql":
            cmd = [PY, "-c", f"from src.db import run_sql_file; run_sql_file('{cmd[1]}')"]
        subprocess.run(cmd, cwd=ROOT, check=True)
        print(f"    {name} done in {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
