"""Check the coordinator's durable journal without starting a fit."""
import sqlite3

from parallel_supervisor import initialize_journal


def test_parallel_journal_is_idempotent(tmp_path):
    with sqlite3.connect(tmp_path / "journal.sqlite") as db:
        initialize_journal(db)
        db.execute("INSERT INTO completed VALUES (?, ?, ?)", ("main-test", "hash", 1.0))
        db.commit()
        initialize_journal(db)
        assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        assert db.execute("SELECT job FROM completed").fetchall() == [("main-test",)]
        assert {row[1] for row in db.execute("PRAGMA table_info(main_evaluations)")} == {
            "job", "block", "receipt"
        }
