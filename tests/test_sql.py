"""Tests that run SQL against the project database (skipped if it is not available)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
psycopg = pytest.importorskip("psycopg")
from config import DB_URL, ROOT


@pytest.fixture(scope="module")
def conn():
    try:
        c = psycopg.connect(DB_URL, autocommit=True)
    except psycopg.OperationalError:
        pytest.skip("database not available")
    yield c
    c.close()


@pytest.mark.parametrize("title,ceo,cfo", [
    ("President & CEO", True, False),
    ("Chief Executive Officer", True, False),
    ("EVP & Chief Financial Officer", False, True),
    ("CFO and Treasurer", False, True),
    ("Director", False, False),
    ("Chief Operating Officer", False, False),
    ("CEOs Assistant", False, False),
])
def test_role_regex_matches_transform_sql(conn, title, ceo, cfo):
    # Same expressions as sql/transform.sql
    row = conn.execute(
        "SELECT %s ~* '(chief executive|\\mceo\\M)', %s ~* '(chief financial|\\mcfo\\M)'",
        (title, title)).fetchone()
    assert row == (ceo, cfo)


def test_all_data_checks_pass(conn):
    have = conn.execute("SELECT to_regclass('event_features') IS NOT NULL").fetchone()[0]
    if not have:
        pytest.skip("pipeline has not been run yet")
    rows = conn.execute((ROOT / "sql" / "checks.sql").read_text()).fetchall()
    failed = [(name, n) for name, n in rows if n]
    assert not failed, failed
