"""Smoke test: every dashboard page renders without an exception, unfiltered and filtered.
Run:  python tests/test_dashboard.py      (or: pytest tests/test_dashboard.py)"""
import sys
import time
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app" / "app.py"
PAGES = ["views/overview.py", "views/data_health.py", "views/explorer.py", "views/anomalies.py", "views/stockouts.py",
         "views/macro.py", "views/forecast.py", "views/whatif.py", "views/procurement.py", "views/lifecycle.py",
         "views/exceptions.py", "views/downloads.py", "views/method.py"]
SCOPES = {
    "unfiltered": {},
    "one family": {"f_Product_Family": ["Electrical Assemblies"]},
    "one series": {"f_SKU_ID": ["ELA-001"], "f_Region": ["India"]},
}


def run(page, state):
    at = AppTest.from_file(str(APP), default_timeout=240)
    for k, v in state.items():
        at.session_state[k] = v
    at.run()
    at.switch_page(page).run()
    return at


def test_pages():
    failures = []
    for scope, state in SCOPES.items():
        for p in PAGES:
            t = time.time()
            at = run(p, state)
            errs = [e.value for e in at.exception]
            print(f"{'FAIL' if errs else 'ok  '} {scope:11s} {p:26s} {time.time() - t:5.1f}s {errs[:1]}")
            if errs:
                failures.append((scope, p, errs))
    assert not failures, failures


if __name__ == "__main__":
    try:
        test_pages()
    except AssertionError:
        sys.exit(1)
