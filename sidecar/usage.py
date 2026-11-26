"""Token usage and the subscription's limits, as Claude Code's stream reports them. Pure: no UI, no files.

What the stream gives (checked against real logs):
- every assistant message, a subagent's too (it carries parent_tool_use_id), has message.model and message.usage:
  input_tokens, cache_creation_input_tokens, cache_read_input_tokens, output_tokens. A message comes once per content
  block, each time with the usage so far. The input side is right; output_tokens is only what was counted when the
  block was sent (often 1 or 2), so the output here is an estimate from the text and tool input the message carries
  (OUT_CHARS characters a token) until the round's result settles it.
- result.modelUsage: per model, the process's totals so far (inputTokens, outputTokens, cacheReadInputTokens,
  cacheCreationInputTokens), exact. It is cumulative for one claude process, so the writer turns it into the round's
  share (round_delta) before logging it.
- rate_limit_event: rate_limit_info.unifiedWindows.{five_hour, seven_day}.{utilization (0-1), resetsAt (unix),
  status}, and an overall status (allowed, allowed_warning, rejected).

Tokens and limits only: no money is shown or spoken anywhere.
"""

import json
import math
import re
import time

OUT_CHARS = 4  # characters a token, for the live estimate of a message's output
WARN_PCT = 80  # limits and caps are drawn as a warning from here
WINDOWS = (("five_hour", "5h"), ("seven_day", "week"))
FIELDS = ("in", "cache_read", "cache_write", "out")


# ---- one assistant message -------------------------------------------------------------------------------------
def msg_usage(message):
    """→ {model, in, cache_read, cache_write, out} of one assistant message (out estimated, see above), or None."""
    if not isinstance(message, dict) or not isinstance(message.get("usage"), dict):
        return None
    u = message["usage"]
    model = message.get("model")
    if model == "<synthetic>":  # Claude Code's own stand-in messages: no model call
        return None
    chars = 0
    for b in message.get("content") or []:
        if not isinstance(b, dict):
            continue
        if b.get("type") == "text":
            chars += len(b.get("text") or "")
        elif b.get("type") == "tool_use":
            chars += len(json.dumps(b.get("input") or {}, ensure_ascii=False))
        elif b.get("type") == "thinking":
            chars += len(b.get("thinking") or "")
    return {"model": model, "in": _int(u.get("input_tokens")), "cache_read": _int(u.get("cache_read_input_tokens")),
            "cache_write": _int(u.get("cache_creation_input_tokens")),
            "out": max(_int(u.get("output_tokens")), math.ceil(chars / OUT_CHARS))}


def _int(x):
    return x if isinstance(x, int) and x > 0 else 0


def merge(old, new):
    """The same message seen again: each field at its highest (blocks come one by one; a later one knows more)."""
    if not old:
        return dict(new)
    out = {k: max(old.get(k, 0), new.get(k, 0)) for k in FIELDS}
    out["model"] = new.get("model") or old.get("model")
    return out


# ---- result.modelUsage -----------------------------------------------------------------------------------------
def model_usage(mu):
    """result.modelUsage → {model: {in, cache_read, cache_write, out}} (tokens only)."""
    out = {}
    for model, v in (mu or {}).items() if isinstance(mu, dict) else ():
        if isinstance(v, dict):
            out[model] = {"in": _int(v.get("inputTokens")), "cache_read": _int(v.get("cacheReadInputTokens")),
                          "cache_write": _int(v.get("cacheCreationInputTokens")), "out": _int(v.get("outputTokens"))}
    return out


def round_delta(now, before):
    """This round's share of a process's cumulative model usage. A total that went down means a new process: then
    everything counts from zero."""
    if any(now.get(m, {}).get(k, 0) < v.get(k, 0) for m, v in before.items() for k in FIELDS):
        before = {}
    out = {}
    for m, v in now.items():
        d = {k: v.get(k, 0) - before.get(m, {}).get(k, 0) for k in FIELDS}
        if any(d.values()):
            out[m] = d
    return out


# ---- running totals --------------------------------------------------------------------------------------------
class Totals:
    """Usage by agent (a key: "main", an Agent call's tool_use id, "checker"), counted once per message id.

    add() keeps the live estimate per message. settle(per_model) replaces the estimate of every message added so far
    with the exact per-model numbers of the round that just ended; the per-agent rows stay estimates (Claude Code only
    gives exact numbers per model)."""

    def __init__(self):
        self.msgs = {}  # (key, msg id) → usage
        self.models = {}  # key → model
        self.settled = {}  # model → exact usage of finished rounds
        self.live = set()  # (key, msg id) not yet covered by settled

    def add(self, key, msg_id, u):
        if not u:
            return
        k = (key or "main", msg_id)
        self.msgs[k] = merge(self.msgs.get(k), u)
        self.live.add(k)
        if u.get("model"):
            self.models[key or "main"] = u["model"]

    def add_exact(self, key, model, u, msg_id=None):
        """One call whose numbers are exact (a step check): counted as settled straight away."""
        k = (key, msg_id if msg_id is not None else f"exact-{len(self.msgs)}")
        self.msgs[k] = {**{f: u.get(f, 0) for f in FIELDS}, "model": model}
        self.models[key] = model or self.models.get(key)
        s = self.settled.setdefault(model or "?", dict.fromkeys(FIELDS, 0))
        for f in FIELDS:
            s[f] += u.get(f, 0)

    def settle(self, per_model):
        if not per_model:
            return
        for model, u in per_model.items():
            s = self.settled.setdefault(model, dict.fromkeys(FIELDS, 0))
            for f in FIELDS:
                s[f] += u.get(f, 0)
        self.live.clear()

    def agent(self, key):
        """→ {model, calls, in, cache_read, cache_write, out} of one agent (estimates)."""
        rows = [u for (k, _), u in self.msgs.items() if k == key]
        out = {f: sum(u.get(f, 0) for u in rows) for f in FIELDS}
        out["calls"] = len(rows)
        out["model"] = self.models.get(key)
        return out

    def keys(self):
        return list(dict.fromkeys(k for k, _ in self.msgs))

    def total(self):
        """→ {in, cache_read, cache_write, out}: the settled rounds, plus the live estimate of the round running."""
        out = dict.fromkeys(FIELDS, 0)
        for u in self.settled.values():
            for f in FIELDS:
                out[f] += u.get(f, 0)
        for k in self.live:
            for f in FIELDS:
                out[f] += self.msgs[k].get(f, 0)
        return out

    def __bool__(self):
        return bool(self.msgs) or bool(self.settled)


def read_tokens(u):
    """All the input a call read: new, from the cache and written to it."""
    return u.get("in", 0) + u.get("cache_read", 0) + u.get("cache_write", 0)


def cache_pct(u):
    total = read_tokens(u)
    return round(100 * u.get("cache_read", 0) / total) if total else None


# ---- limits ----------------------------------------------------------------------------------------------------
def parse_limits(ev):
    """A rate_limit_event → {five_hour: {pct, resets}, seven_day: {pct, resets}, status}, else None."""
    if not isinstance(ev, dict) or ev.get("type") != "rate_limit_event":
        return None
    info = ev.get("rate_limit_info") or {}
    windows = info.get("unifiedWindows") or {}
    out = {}
    for key, _ in WINDOWS:
        w = windows.get(key)
        if isinstance(w, dict) and isinstance(w.get("utilization"), (int, float)):
            out[key] = {"pct": round(100 * w["utilization"]), "resets": w.get("resetsAt"),
                        "status": w.get("status")}
    if not out:
        return None
    out["status"] = info.get("status")
    return out


def same_limits(a, b):
    """Equal as far as anything shows (the percentages, resets and status)."""
    return (a or {}) == (b or {})


def warn(pct):
    return pct is not None and pct >= WARN_PCT


def fmt_reset(ts, now=None):
    """18:00 today, else Thu 18:00."""
    if not ts:
        return ""
    now = time.time() if now is None else now
    lt, ln = time.localtime(ts), time.localtime(now)
    return time.strftime("%H:%M" if lt.tm_yday == ln.tm_yday and lt.tm_year == ln.tm_year else "%a %H:%M", lt)


def fmt_tokens(n):
    n = n or 0
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M"
    if n >= 1000:
        return f"{n / 1000:.1f}k" if n < 10_000 else f"{round(n / 1000)}k"
    return str(n)


def short_model(model):
    """claude-opus-5-5 → opus 5.5, claude-haiku-4-5-20251001 → haiku 4.5; an alias (sonnet) stays as it is."""
    if not model:
        return ""
    m = re.fullmatch(r"(?:claude-)?([a-z]+)-(\d+)-(\d+)(?:-\d{8})?(\[1m\])?", str(model))
    return f"{m.group(1)} {m.group(2)}.{m.group(3)}{m.group(4) or ''}" if m else str(model)


def limit_parts(limits, now=None):
    """→ [(text, pct)] of the windows: ("5h 23% ↻18:00", 23), ("week 50% ↻Thu 09:00", 50)."""
    out = []
    for key, label in WINDOWS:
        w = (limits or {}).get(key)
        if w:
            r = fmt_reset(w.get("resets"), now)
            out.append((f"{label} {w['pct']}%" + (f" ↻{r}" if r else ""), w["pct"]))
    return out


def fmt_limits(limits, now=None):
    return " · ".join(t for t, _ in limit_parts(limits, now))


def spoken_limits(limits, now=None):
    """For the voice: "You've used 23% of the five-hour limit (it resets at 18:00) and 50% of the weekly one (it
    resets Thu 09:00)." Empty when nothing is known yet."""
    names = {"five_hour": "the five-hour limit", "seven_day": "the weekly limit"}
    bits = []
    for key, _ in WINDOWS:
        w = (limits or {}).get(key)
        if w:
            r = fmt_reset(w.get("resets"), now)
            bits.append(f"{w['pct']}% of {names[key]}" + (f" (it resets {'at ' if ':' in r and ' ' not in r else ''}"
                                                         f"{r})" if r else ""))
    if not bits:
        return ""
    s = "Used " + " and ".join(bits) + "."
    if (limits or {}).get("status") == "rejected":
        s += " The limit is reached right now."
    return s
