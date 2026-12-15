"""Claude Code skills, so the voice agent knows what it can start ("in thesis, use proposal-ideate").

Skills live in ~/.claude/skills/<name>/SKILL.md (the user's own) and <project>/.claude/skills/<name>/SKILL.md (a
project's). Plugin skills have no fixed folder: a task learns them from Claude Code's initialize response, and the app
keeps them for the session (App.plugin_skills). This module reads the first two kinds from disk; nothing here runs a
model.

It also holds the direct line's exit phrases (leaves_dialogue): the words that take the user from a dialogue skill back
to the voice agent.
"""

import os
import pathlib
import re

import yaml

_cache = {}  # SKILL.md path → (mtime, entry or None)


def _home():
    return pathlib.Path(os.path.expanduser("~"))


def _frontmatter(text):
    """The YAML block between the opening and closing --- lines, as a dict ({} if there is none or it's broken)."""
    if not text.startswith("---"):
        return {}
    end = text.find("\n---", 3)
    if end < 0:
        return {}
    block = text[3:end]
    try:
        data = yaml.safe_load(block)
    except yaml.YAMLError:
        data = None
    return data if isinstance(data, dict) else _loose(block)


def _loose(block):
    """Frontmatter that isn't valid YAML, read the forgiving way Claude Code does: `key: the rest of the line`, plus
    indented lines that continue it. (An unquoted description with "Query: …" in it is common.)"""
    out, key = {}, None
    for line in block.splitlines():
        m = re.match(r"^([A-Za-z][\w-]*):\s?(.*)$", line)
        if m:
            key = m.group(1)
            out[key] = m.group(2).strip().strip("'\"") if m.group(2).strip() not in ("|", ">", "|-", ">-") else ""
        elif key and line.startswith((" ", "\t")):
            out[key] = (out[key] + " " + line.strip()).strip()
    return out


def _read(path, scope):
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return None
    hit = _cache.get(path)
    if hit and hit[0] == mtime:
        return hit[1]
    entry = None
    try:
        meta = _frontmatter(path.read_text(encoding="utf-8", errors="replace"))
    except OSError:
        meta = {}
    name = str(meta.get("name") or "").strip()
    if not re.fullmatch(r"[\w][\w:.-]*", name):  # missing or mangled: Claude Code goes by the folder then
        name = path.parent.name
    if name:
        entry = {"name": name, "description": " ".join(str(meta.get("description") or "").split()), "scope": scope}
    _cache[path] = (mtime, entry)
    return entry


def _scan_dir(base, scope):
    try:
        dirs = sorted(p for p in base.iterdir() if p.is_dir())
    except OSError:
        return []
    return [e for d in dirs if (e := _read(d / "SKILL.md", scope))]


def scan(project_dir=None, plugin=()):
    """→ [{"name", "description", "scope": "project" | "user" | "plugin"}], project skills first. A project skill hides
    a user or plugin skill of the same name (Claude Code does the same). `plugin`: entries learned from a task."""
    home = _home()
    found = []
    if project_dir:
        proj = pathlib.Path(os.path.expanduser(project_dir)).resolve()
        if proj != home.resolve():  # ~/.claude/skills would be read twice, as "project" skills of ~
            found += _scan_dir(proj / ".claude" / "skills", "project")
    found += _scan_dir(home / ".claude" / "skills", "user")
    found += [{"name": p["name"], "description": " ".join(str(p.get("description") or "").split()), "scope": "plugin"}
              for p in plugin if p.get("name")]
    seen, out = set(), []
    for e in found:
        if e["name"] not in seen:
            seen.add(e["name"])
            out.append(e)
    return out


def project_skills(project_dir):
    """Only the project's own skills (none for ~)."""
    return [e for e in scan(project_dir) if e["scope"] == "project"]


def find(name, project_dir=None, plugin=()):
    """The entry for `name` (case and a leading / ignored), or None."""
    key = (name or "").strip().lstrip("/").lower()
    return next((e for e in scan(project_dir, plugin) if e["name"].lower() == key), None)


def short(description, limit=120):
    """The first sentence of a description, at most `limit` characters, for prompts."""
    d = " ".join((description or "").split())
    m = re.match(r"(.+?[.!?])(\s|$)", d)
    s = m.group(1) if m else d
    return s if len(s) <= limit else s[:limit - 1].rstrip() + "…"


def describe(entries, limit=120):
    """One line per skill: "- name: what it does"."""
    return "\n".join(f"- {e['name']}: {short(e['description'], limit)}" for e in entries)


# ---- the direct line ------------------------------------------------------------------------------------------
_CV = r"(?:cv|c\.v\.|c v|claude voice|see\s?vee)"
_LEAVE = [
    rf"^\W*(?:hey|ok|okay|hi)?\W*{_CV}\b",  # "cv, how much usage is left?" / "hey cv"
    rf"\bback\s+to\s+{_CV}\b",
    r"\b(?:stop|end|leave|exit|quit|pause|close|finish)\s+(?:the\s+|this\s+|our\s+)?(?:conversation|dialogue|dialog|direct\s+line|chat)\b",
    r"\b(?:out\s+of|get\s+me\s+out\s+of)\s+(?:the\s+|this\s+)?(?:conversation|dialogue|dialog|direct\s+line)\b",
]
_LEAVE_RE = [re.compile(p, re.I) for p in _LEAVE]


def leaves_dialogue(text):
    """True when the user is talking to the voice agent rather than the skill: "back to cv", "cv, …", "stop the
    conversation". Wrapping up the topic itself ("enough, let's wrap up") stays in the dialogue: the skill ends it."""
    return any(r.search(text or "") for r in _LEAVE_RE)


END_MARK = "[end-dialogue]"
_MD = [(re.compile(r"```.*?```", re.S), " "), (re.compile(r"`([^`]*)`"), r"\1"), (re.compile(r"\*\*|__|\*|~~"), ""),
       (re.compile(r"^\s{0,3}#{1,6}\s*", re.M), ""), (re.compile(r"^\s*(?:[-+•]|\d+[.)])\s+", re.M), ""),
       (re.compile(r"\[([^\]]+)\]\([^)]+\)"), r"\1"), (re.compile(r"^\s*>\s?", re.M), "")]


def spoken(text):
    """A dialogue reply as it should be read out: Markdown and the end mark removed. → (text, ended)."""
    ended = END_MARK in (text or "")
    t = (text or "").replace(END_MARK, "")
    for pat, rep in _MD:
        t = pat.sub(rep, t)
    return re.sub(r"[ \t]+", " ", re.sub(r"\n{2,}", "\n", t)).strip(), ended
