"""Run the whole project:  python run_all.py   (data must be in data/raw; see scripts/download_data.py)"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from config import CITIES  # noqa: E402  (includes Bangalore once scripts/extract_city.py has run)


def step(title, *cmd, cwd=ROOT / "src"):
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}", flush=True)
    subprocess.run([sys.executable, "-u", *cmd], cwd=cwd, check=True)


if __name__ == "__main__":
    step("Download / verify data", "scripts/download_data.py", cwd=ROOT)
    step("Preprocess", "preprocess.py")
    for city in CITIES:
        step(f"Train, tune and evaluate: {city}", "experiments.py", "--city", city)
    step("Figures", "figures.py")
    step("Export to website", "export_web.py")
    step("Fill result numbers into README / INTERVIEW", "scripts/fill_docs.py", cwd=ROOT)
    step("Browser parity test", "scripts/parity_test.py", "NYC", cwd=ROOT)
