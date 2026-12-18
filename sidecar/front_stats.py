"""How quickly the voice front end answered, and how much of the 5-hour usage limit it took, per session, from cv's
session logs. Standard library only.

  python front_stats.py              every session still in the logs folder (cv keeps the newest 15)
  python front_stats.py --last 3     only the newest three
  python front_stats.py DIR ...      these session folders

For each session: the front's model and effort, how many turns it took, the time from a message reaching it to the
first word of its reply (what you hear as the pause; speech starts at the first sentence), the whole turn's time, its
output tokens, and its share of the 5-hour limit. A summary groups the sessions by model and effort, for comparing one
setup with another.

The share of the limit is an estimate. The limit's reading in the logs (rate_limit_event) is the whole account's, in
whole percent, so the front's own few hundredths of a percent a turn never show in it directly. Instead the logs
calibrate a rate: in each 5-hour window a session saw move, how many percent it moved per dollar of list price that
cv's Claude processes (the front and its tasks) reported meanwhile. Anything else using the account then (another
Claude Code session, cv's step checker, which isn't in these logs) only pushes that rate up, so the lower quartile is
taken, not the median. The front's own list price times that rate is its share. This assumes the limit counts usage
roughly in proportion to list price across models; Anthropic doesn't publish how it's weighted.
"""

import argparse
import glob
import json
import os
import re
import statistics
import sys

import platform_util

MIN_CALIBRATION_USD = 2.0  # windows where cv spent less than this say too little (the reading is in whole percent)


def logs_dir():
    return os.path.join(platform_util.state_dir(), "logs")


def pct(values, p):
    """The p-th percentile (nearest rank), or None for no values."""
    if not values:
        return None
    s = sorted(values)
    return s[min(len(s) - 1, int(len(s) * p / 100))]


def records(path):
    """(t, dir, message) for each line of a raw log, skipping lines that aren't JSON."""
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            yield rec.get("t"), rec.get("dir"), rec.get("data") or {}


def setup(session_dir):
    """(model, effort) from the events.log front:start line: what cv asked for ("" when it set no effort)."""
    try:
        with open(os.path.join(session_dir, "events.log"), encoding="utf-8", errors="replace") as f:
            for line in f:
                if " front:start " in line:
                    model = re.search(r"--model (\S+)", line)
                    effort = re.search(r"--effort (\S+)", line)
                    return (model.group(1) if model else "?"), (effort.group(1) if effort else "")
    except OSError:
        pass
    return "?", ""


def spending(path):
    """[(t, dollars)] for each finished turn in one raw log. Claude Code reports a running total per process, so each
    turn's share is the step up; a drop means a new process, whose first total is all new."""
    out, prev = [], 0.0
    for t, _, msg in records(path):
        if msg.get("type") == "result" and msg.get("total_cost_usd") is not None:
            total = msg["total_cost_usd"]
            out.append((t, total - prev if total >= prev else total))
            prev = total
    return out


def calibration_points(session_dir):
    """[(percent moved, dollars cv spent)] for each 5-hour window this session saw at least twice."""
    readings, spent = {}, []
    for path in glob.glob(os.path.join(session_dir, "raw", "*.jsonl")):
        spent += spending(path)
        for t, _, msg in records(path):
            if msg.get("type") == "rate_limit_event":
                w = ((msg.get("rate_limit_info") or {}).get("unifiedWindows") or {}).get("five_hour") or {}
                if isinstance(w.get("utilization"), (int, float)) and t is not None:
                    readings.setdefault(w.get("resetsAt"), []).append((t, 100 * w["utilization"]))
    points = []
    for rs in readings.values():
        rs.sort()
        (t0, u0), (t1, u1) = rs[0], rs[-1]
        if t1 > t0 and u1 < 100:  # at the cap it stops counting
            points.append((u1 - u0, sum(d for t, d in spent if t is not None and t0 < t <= t1)))
    return points


def calibrate(dirs):
    """(percent of the 5-hour limit per list-price dollar, how many windows it rests on), or (None, 0)."""
    rates = [moved / usd for d in dirs for moved, usd in calibration_points(d) if usd >= MIN_CALIBRATION_USD]
    return (pct(rates, 25), len(rates)) if rates else (None, 0)


def summarise(session_dir):
    """Stats for one session folder, or None when it has no front log with a finished turn."""
    path = os.path.join(session_dir, "raw", "front.jsonl")
    if not os.path.exists(path):
        return None
    asked, effort = setup(session_dir)
    first_word, turn_s, models = [], [], set()
    tokens = {"in": 0, "cache_read": 0, "cache_write": 0, "out": 0, "thinking": 0}
    sent = None  # when the latest message went to the front, until its reply's first text arrives
    for t, direction, msg in records(path):
        kind = msg.get("type")
        if kind == "user" and direction == "out":
            sent = t
        elif kind == "stream_event" and sent is not None and t is not None:
            ev = msg.get("event") or {}
            if ev.get("type") == "content_block_delta" and (ev.get("delta") or {}).get("type") == "text_delta":
                first_word.append(t - sent)
                sent = None
        elif kind == "result":
            u = msg.get("usage") or {}
            tokens["in"] += u.get("input_tokens") or 0
            tokens["cache_read"] += u.get("cache_read_input_tokens") or 0
            tokens["cache_write"] += u.get("cache_creation_input_tokens") or 0
            tokens["out"] += u.get("output_tokens") or 0
            tokens["thinking"] += (u.get("output_tokens_details") or {}).get("thinking_tokens") or 0
            if msg.get("duration_ms") is not None:
                turn_s.append(msg["duration_ms"] / 1000)
            models.update(msg.get("modelUsage") or {})
    if not turn_s:
        return None
    return {"session": os.path.basename(os.path.normpath(session_dir)),
            "model": ", ".join(sorted(models)) or asked, "effort": effort or "default", "turns": len(turn_s),
            "first_word": first_word, "turn_s": turn_s, "tokens": tokens,
            "cost": sum(d for _, d in spending(path))}


def fmt(x, unit="s"):
    return "-" if x is None else f"{x:.1f}{unit}"


def share(usd, rate):
    """A list-price amount as a share of the 5-hour limit ("0.12%"), or in dollars when there's no rate."""
    if rate is None:
        return f"${usd:.3f}"
    p = usd * rate
    return f"{p:.2f}%" if p >= 0.01 else f"{p:.3f}%"


def short(model):
    return model.removeprefix("claude-")


def report(stats, rate, windows, out=None):
    out = out or sys.stdout
    w = max([len(short(s["model"])) for s in stats] + [5])
    print(f"{'session':<16} {'model':<{w}} {'effort':<8} {'turns':>5}  {'1st word med/p90':>16}  "
          f"{'turn med/p90':>13}  {'out (think)':>13}  {'of 5h' if rate else 'cost':>7}", file=out)
    for s in stats:
        fw, ts, tk = s["first_word"], s["turn_s"], s["tokens"]
        print(f"{s['session']:<16} {short(s['model']):<{w}} {s['effort']:<8} {s['turns']:>5}  "
              f"{fmt(statistics.median(fw) if fw else None):>7} /{fmt(pct(fw, 90)):>7}  "
              f"{fmt(statistics.median(ts)):>5} /{fmt(pct(ts, 90)):>6}  "
              f"{tk['out']:>6} ({tk['thinking']:>5})  {share(s['cost'], rate):>7}", file=out)
    groups = {}
    for s in stats:
        groups.setdefault((s["model"], s["effort"]), []).append(s)
    print("\nBy setup (all turns pooled):", file=out)
    for (model, effort), ss in sorted(groups.items()):
        fw = [x for s in ss for x in s["first_word"]]
        ts = [x for s in ss for x in s["turn_s"]]
        turns = sum(s["turns"] for s in ss)
        out_tok = sum(s["tokens"]["out"] for s in ss)
        think = sum(s["tokens"]["thinking"] for s in ss)
        cost = sum(s["cost"] for s in ss)
        print(f"  {short(model)} @ {effort}: {len(ss)} sessions, {turns} turns | first word median "
              f"{fmt(statistics.median(fw) if fw else None)}, p90 {fmt(pct(fw, 90))} | turn median "
              f"{fmt(statistics.median(ts))}, p90 {fmt(pct(ts, 90))} | {out_tok / turns:.0f} out tokens a turn "
              f"({think / max(out_tok, 1):.0%} thinking) | {share(cost / turns, rate)} of the 5-hour limit a turn, "
              f"{share(cost / len(ss), rate)} a session", file=out)
    if rate:
        print(f"\nShare of the 5-hour limit: estimated at {rate:.1f}% per list-price dollar, from {windows} "
              f"window{'s' if windows != 1 else ''} in "
              "these logs (see the top of front_stats.py).", file=out)
    else:
        print("\nNo 5-hour window in these logs moved enough to estimate shares of the limit; costs are list price.",
              file=out)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="front-stats",
                                 description="Latency and share of the 5-hour limit of the voice front end, per session.")
    ap.add_argument("sessions", nargs="*", help="session folders (default: all in the logs folder)")
    ap.add_argument("--last", type=int, metavar="N", help="only the newest N sessions")
    opts = ap.parse_args(argv)
    every = sorted(d for d in glob.glob(os.path.join(logs_dir(), "*"))
                   if os.path.isdir(d) and os.path.basename(d) != "latest")
    dirs = opts.sessions or every
    if opts.last:
        dirs = dirs[-opts.last:]
    stats = [s for s in map(summarise, dirs) if s]
    if not stats:
        print(f"front-stats: no front logs with a finished turn in {', '.join(dirs) or logs_dir()}", file=sys.stderr)
        return 1
    rate, windows = calibrate(sorted(set(every) | set(dirs)))  # calibrate on everything there is, not just the shown
    report(stats, rate, windows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
