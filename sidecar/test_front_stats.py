"""front_stats.py on made-up session folders: setup from events.log, first-word and turn times, tokens, cost, and the
calibration that turns list price into a share of the 5-hour limit.
No models or Claude needed. Run: pytest test_front_stats.py"""

import json

import front_stats


def session(tmp_path, effort="--effort low "):
    d = tmp_path / "20261218-100000"
    (d / "raw").mkdir(parents=True)
    (d / "events.log").write_text(f"10:00:00.000 +    0.3s front:start    pid=1 cwd=/x args=--model sonnet {effort}"
                                  "--system-prompt-file /x/front-agent.md\n", encoding="utf-8")
    text = {"type": "stream_event", "event": {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Hi"}}}
    think = {"type": "stream_event", "event": {"type": "content_block_delta", "delta": {"type": "thinking_delta"}}}

    def result(cost, ms, out):
        return {"type": "result", "duration_ms": ms, "total_cost_usd": cost,
                "usage": {"input_tokens": 2, "cache_read_input_tokens": 1000, "cache_creation_input_tokens": 100,
                          "output_tokens": out, "output_tokens_details": {"thinking_tokens": 10}},
                "modelUsage": {"claude-sonnet-5-5": {}}}

    recs = [(1.0, "out", {"type": "user"}), (1.5, "in", think), (3.0, "in", text), (3.2, "in", text),
            (3.5, "in", result(0.01, 2500, 50)),
            (10.0, "out", {"type": "user"}), (11.0, "in", text), (11.2, "in", result(0.03, 1200, 30))]
    (d / "raw" / "front.jsonl").write_text("".join(json.dumps({"t": t, "dir": di, "data": m}) + "\n"
                                                   for t, di, m in recs) + "not json\n", encoding="utf-8")
    return d


def test_summarise_a_session(tmp_path):
    s = front_stats.summarise(str(session(tmp_path)))
    assert (s["model"], s["effort"], s["turns"]) == ("claude-sonnet-5-5", "low", 2)
    assert [round(x, 1) for x in s["first_word"]] == [2.0, 1.0]  # thinking doesn't count as the first word
    assert s["turn_s"] == [2.5, 1.2]
    assert s["tokens"] == {"in": 4, "cache_read": 2000, "cache_write": 200, "out": 80, "thinking": 20}
    assert s["cost"] == 0.03  # Claude Code's total is a running one: the last result's, not the sum


def test_no_effort_flag_reads_as_default(tmp_path):
    assert front_stats.summarise(str(session(tmp_path, effort="")))["effort"] == "default"


def limit(t, util, resets=1000):
    return json.dumps({"t": t, "dir": "in", "data": {"type": "rate_limit_event", "rate_limit_info": {
        "unifiedWindows": {"five_hour": {"utilization": util, "resetsAt": resets}}}}}) + "\n"


def spend(t, total):
    return json.dumps({"t": t, "dir": "in", "data": {"type": "result", "total_cost_usd": total}}) + "\n"


def busy_session(tmp_path, name, moved, usd):
    """A session whose task spent `usd` dollars (in two processes) while the 5-hour reading rose by `moved` percent."""
    d = tmp_path / name
    (d / "raw").mkdir(parents=True)
    (d / "raw" / "task-t1.jsonl").write_text(
        limit(1, 0.10) + spend(2, usd * .25) + spend(3, usd * .5) + spend(4, usd * .1) + spend(4.5, usd * .5)
        + limit(5, 0.10 + moved / 100) + spend(6, 99),
        encoding="utf-8")  # the step down at 4 is a new process; 6 comes after the last reading
    return d


def test_calibration_points_follow_the_window_and_the_running_totals(tmp_path):
    d = busy_session(tmp_path, "a", 20, 4.0)
    [(moved, usd)] = front_stats.calibration_points(str(d))
    assert round(moved) == 20 and round(usd, 6) == 4.0


def test_calibrate_takes_the_lower_quartile_of_big_enough_windows(tmp_path):
    dirs = [str(busy_session(tmp_path, n, m, u)) for n, m, u in
            [("a", 12, 4.0), ("b", 20, 4.0), ("c", 24, 4.0), ("d", 40, 4.0), ("e", 50, 1.0)]]  # e: too little spent
    rate, windows = front_stats.calibrate(dirs)
    assert windows == 4 and round(rate, 1) == 5.0  # rates 3, 5, 6, 10: the lower quartile


def test_a_capped_window_says_nothing(tmp_path):
    d = tmp_path / "capped"
    (d / "raw").mkdir(parents=True)
    (d / "raw" / "task-t1.jsonl").write_text(limit(1, 0.5) + spend(2, 5) + limit(3, 1.0), encoding="utf-8")
    assert front_stats.calibration_points(str(d)) == []


def test_report_and_main(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(front_stats, "logs_dir", lambda: str(tmp_path))
    d = session(tmp_path)
    assert front_stats.main([str(d)]) == 0
    out = capsys.readouterr().out
    assert "sonnet-5-5 @ low: 1 sessions, 2 turns" in out and "first word median 1.5s" in out
    assert "$0.015 of the 5-hour limit a turn" in out and "costs are list price" in out  # nothing to calibrate on
    busy_session(tmp_path, "20261218-090000", 20, 4.0)  # 5% a dollar
    assert front_stats.main([str(d)]) == 0
    out = capsys.readouterr().out
    assert "0.15%" in out and "0.08% of the 5-hour limit a turn" in out and "5.0% per list-price dollar" in out
    assert front_stats.main([str(tmp_path / "missing")]) == 1


def test_percentile():
    assert front_stats.pct([], 90) is None
    assert front_stats.pct([5, 1, 3, 2, 4], 90) == 5 and front_stats.pct([5, 1, 3, 2, 4], 50) == 3
