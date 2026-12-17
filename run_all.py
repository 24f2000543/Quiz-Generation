"""One-command launcher for the Study Material & Quiz Generator.

Starts:
1. A2A Accuracy Reviewer server on http://127.0.0.1:8001
2. Main Orchestrator API on http://127.0.0.1:8000
3. Streamlit UI on http://localhost:8501
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def main() -> None:
    procs: list[subprocess.Popen] = []
    try:
        print("Starting A2A Accuracy Reviewer on http://127.0.0.1:8001 ...")
        procs.append(
            subprocess.Popen(
                [sys.executable, "-m", "uvicorn", "a2a_reviewer:app", "--host", "127.0.0.1", "--port", "8001"],
                cwd=BASE_DIR,
            )
        )
        time.sleep(1.5)

        print("Starting Main Orchestrator API on http://127.0.0.1:8000 ...")
        procs.append(
            subprocess.Popen(
                [sys.executable, "-m", "uvicorn", "main_api:app", "--host", "127.0.0.1", "--port", "8000"],
                cwd=BASE_DIR,
            )
        )
        time.sleep(1.5)

        print("Starting Streamlit UI on http://localhost:8501 ...")
        procs.append(
            subprocess.Popen(
                [sys.executable, "-m", "streamlit", "run", "app_ui.py", "--server.port", "8501"],
                cwd=BASE_DIR,
            )
        )

        print("\nAll services running! Press Ctrl+C to stop all services.\n")
        while True:
            for p in procs:
                if p.poll() is not None:
                    raise RuntimeError(f"A subprocess exited early with code {p.returncode}")
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\nShutting down services...")
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()
        for p in procs:
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()


if __name__ == "__main__":
    main()
