"""Project-wide settings."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RAW_SEC = DATA / "raw" / "sec"
RAW_PRICES = DATA / "raw" / "prices"
RAW_FACTORS = DATA / "raw" / "factors"
FIGURES = ROOT / "reports" / "figures"

DB_URL = "postgresql:///insider"


def sec_user_agent():
    """The SEC asks every automated request to identify itself with a name and contact email."""
    ua = os.environ.get("SEC_USER_AGENT")
    if not ua:
        raise SystemExit('Set SEC_USER_AGENT first, e.g. export SEC_USER_AGENT="Your Name you@example.com"')
    return ua


FIRST_QUARTER = (2010, 1)
LAST_QUARTER = (2025, 4)

HORIZON = 60  # trading days after the filing used for the label
