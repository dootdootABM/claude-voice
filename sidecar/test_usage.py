"""usage.py: token counting, limits and how they read, without any UI.

Run: pytest test_usage.py
"""

import time

import usage


def msg(mid="m1", out=1, content=(), model="claude-opus-5-5"):
    return {"id": mid, "model": model, "content": list(content),
            "usage": {"input_tokens": 2, "cache_read_input_tokens": 900, "cache_creation_input_tokens": 100,
                      "output_tokens": out}}


def test_msg_usage_estimates_the_output_from_what_the_message_carries():
    u = usage.msg_usage(msg(content=[{"type": "text", "text": "x" * 400}]))
    assert u == {"model": "claude-opus-5-5", "in": 2, "cache_read": 900, "cache_write": 100, "out": 100}
    assert usage.msg_usage(msg(out=500, content=[{"type": "text", "text": "hi"}]))["out"] == 500  # counted: kept
    assert usage.msg_usage(msg(model="<synthetic>")) is None
    assert usage.msg_usage({"id": "m", "content": []}) is None  # no usage at all


def test_a_message_seen_again_is_counted_once():
    t = usage.Totals()
    t.add("main", "m1", usage.msg_usage(msg(out=1)))
    t.add("main", "m1", usage.msg_usage(msg(out=300)))  # the same message, a later block
    t.add("a1", "s1", usage.msg_usage(msg("s1", model="claude-haiku-5-5")))
    assert t.agent("main")["calls"] == 1 and t.agent("main")["out"] == 300
    assert t.agent("a1")["model"] == "claude-haiku-5-5" and t.keys() == ["main", "a1"]
    assert t.total() == {"in": 4, "cache_read": 1800, "cache_write": 200, "out": 301}
    assert usage.cache_pct(t.total()) == 90


def test_settle_replaces_the_estimate_with_the_exact_numbers():
    t = usage.Totals()
    t.add("main", "m1", usage.msg_usage(msg(out=10)))
    t.settle({"claude-opus-5-5": {"in": 2, "cache_read": 900, "cache_write": 100, "out": 4000}})
    assert t.total()["out"] == 4000  # exact, not 4010
    t.add("main", "m2", usage.msg_usage(msg("m2", out=50)))  # the next round, live again
    assert t.total()["out"] == 4050
    assert t.agent("main")["out"] == 60  # per agent: still the estimates
    t.add_exact("checker", "claude-sonnet-5-5", {"in": 1, "cache_read": 0, "cache_write": 0, "out": 7})
    assert t.total()["out"] == 4057 and t.agent("checker")["calls"] == 1


def test_round_delta_starts_over_with_a_new_process():
    a = {"opus": {"in": 10, "cache_read": 0, "cache_write": 0, "out": 5}}
    b = {"opus": {"in": 30, "cache_read": 0, "cache_write": 0, "out": 9},
         "haiku": {"in": 1, "cache_read": 0, "cache_write": 0, "out": 1}}
    assert usage.round_delta(b, a) == {"opus": {"in": 20, "cache_read": 0, "cache_write": 0, "out": 4},
                                       "haiku": {"in": 1, "cache_read": 0, "cache_write": 0, "out": 1}}
    assert usage.round_delta(a, b) == a  # went down: a fresh process, counted from zero
    assert usage.round_delta(a, a) == {}


def rate_limit(five=0.23, week=0.5, status="allowed"):
    return {"type": "rate_limit_event", "rate_limit_info": {"status": status, "unifiedWindows": {
        "five_hour": {"utilization": five, "resetsAt": 1795183200, "status": "allowed"},
        "seven_day": {"utilization": week, "resetsAt": 1795201200, "status": "allowed"}}}}


def test_parse_limits():
    lim = usage.parse_limits(rate_limit())
    assert lim["five_hour"]["pct"] == 23 and lim["seven_day"]["pct"] == 50 and lim["status"] == "allowed"
    assert usage.parse_limits({"type": "rate_limit_event", "rate_limit_info": {}}) is None
    assert usage.parse_limits({"type": "assistant"}) is None
    assert usage.same_limits(lim, usage.parse_limits(rate_limit()))
    assert not usage.same_limits(lim, usage.parse_limits(rate_limit(five=0.24)))


def test_limits_read_well():
    now = 1795180000
    lim = usage.parse_limits(rate_limit())
    today = time.strftime("%H:%M", time.localtime(1795183200))
    assert usage.fmt_limits(lim, now).startswith(f"5h 23% ↻{today} · week 50% ↻")
    spoken = usage.spoken_limits(lim, now)
    assert spoken.startswith(f"Used 23% of the five-hour limit (it resets at {today}) and 50% of the weekly limit")
    assert "reached" in usage.spoken_limits(usage.parse_limits(rate_limit(five=1, status="rejected")), now)
    assert usage.spoken_limits(None) == "" and usage.fmt_limits(None) == ""
    assert usage.warn(80) and not usage.warn(79) and not usage.warn(None)


def test_fmt_tokens_and_models():
    assert [usage.fmt_tokens(n) for n in (0, 999, 1500, 18_400, 1_234_567)] == ["0", "999", "1.5k", "18k", "1.2M"]
    assert usage.short_model("claude-opus-5-5") == "opus 5.5"
    assert usage.short_model("claude-haiku-4-5-20251001") == "haiku 4.5"
    assert usage.short_model("sonnet") == "sonnet" and usage.short_model(None) == ""
