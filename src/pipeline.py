"""One-command pipeline.  Run:  python -m src.pipeline            (clean -> submission)
                              python -m src.pipeline --all      (also re-runs the model experiments)

Steps run strictly one after another; the run stops at the first failure.
"""
import subprocess
import sys
import time

STEPS = ["src.clean", "src.anomalies", "src.forecast", "src.make_submission"]


def main():
    steps = STEPS + (["src.experiments"] if "--all" in sys.argv else [])
    t0 = time.time()
    for s in steps:
        t = time.time()
        print(f"==> {s}", flush=True)
        r = subprocess.run([sys.executable, "-m", s])
        if r.returncode:
            sys.exit(f"step {s} failed (exit {r.returncode})")
        print(f"    done in {time.time() - t:.0f}s", flush=True)
    print(f"pipeline finished in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
