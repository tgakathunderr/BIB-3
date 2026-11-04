import json

from arena.runner import load_journal, pending


def test_journal_restores_finished_runs_and_tolerates_a_torn_last_line(tmp_path):
    path = tmp_path / "journal.jsonl"
    done = {"agent": "dqn", "world": "pong", "seed": 0, "final": 1.0}
    path.write_text(json.dumps(done) + '\n{"agent": "ppo", "wor', encoding="utf-8")
    assert load_journal(path) == [done]


def test_missing_journal_means_nothing_is_finished(tmp_path):
    assert load_journal(tmp_path / "none.jsonl") == []


def test_pending_skips_only_finished_runs():
    tasks = [("dqn", "pong", 0), ("dqn", "pong", 1)]
    finished = [{"agent": "dqn", "world": "pong", "seed": 0}]
    assert pending(tasks, finished) == [("dqn", "pong", 1)]
