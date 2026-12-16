import os
import sys
import tempfile
from pathlib import Path

# Isolate ALL writable state before any project module is imported.
_TMP = tempfile.mkdtemp(prefix="sentinel_test_")
os.environ["SENTINEL_HOME"] = _TMP
os.environ["SENTINEL_DB"] = str(Path(_TMP) / "test.db")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest  # noqa: E402

import config  # noqa: E402
from src import database as db  # noqa: E402


@pytest.fixture(autouse=True)
def fresh_db():
    if Path(config.DB_PATH).exists():
        for suffix in ("", "-wal", "-shm"):
            Path(str(config.DB_PATH) + suffix).unlink(missing_ok=True)
    db.init_db()
    yield
