"""The Haiku voice front end, back-end Claude Code tasks, and the decisions that gate everything.

Haiku is the only voice. When the back end needs a decision (its plan, or permission for a step), the app tells Haiku,
which explains it out loud and passes on the user's spoken answer with the `decide` tool. The app only accepts an
answer that quotes words from the user's latest message, so Haiku can't approve anything on its own.
"""

import asyncio
import collections
import contextvars
import difflib
import json
import ntpath
import os
import pathlib
import re
import shlex
import subprocess
import sys
import tempfile
import time
import uuid

import config
import cvlog
import live
import platform_util
import scratch
from audio import SentenceSplitter
from projects import find_projects, named_project
import sessions
import skills
import usage
from claude_proto import ClaudeProc, SdkMcpServer

ROOT = pathlib.Path(__file__).resolve().parent.parent
STATE_DIR = cvlog.state_dir()
TASKS_FILE = os.path.join(STATE_DIR, "tasks.json")  # open tasks, so a later launch can resume them
RESTART_FILE = os.path.join(STATE_DIR, "restart.json")  # a restart a task asked for (read by scripts/cv's loop)
RESTART_EXIT = 75  # exit code meaning "restart me" to scripts/cv
OUTPUT_DIR = os.path.join(STATE_DIR, "outputs")  # each round's full result, as Markdown, for the output window
KEEP_OUTPUTS = 50
TOKENS_STEP = 100  # the live log's running token count is written when it has grown by this much
BRIEF_MAX = 4000  # characters of a subagent's prompt kept in the live log
QUIET_TOOLS = {"Read", "Glob", "Grep", "LS", "ToolSearch", "TodoWrite", "NotebookRead"}  # no permission line when allowed
_decided_by = contextvars.ContextVar("decided_by", default=None)  # {"by": ...} of the permission request being answered


def log_round(task, text, queued=False):
    """A message went to the task's session: log it as the start of a round (queued: it arrives mid-round)."""
    if not queued:
        task.round_t0 = time.monotonic()
    live.emit(task.live_key, "round_start", prompt=text, queued=True if queued else None,
              cwd=getattr(task, "project_dir", None), model=getattr(task, "model", None),
              role="orchestrator" if getattr(task, "kind", None) == "job" else "backend")


def decided_by(who):
    """Record who is deciding the permission request being answered: user | auto | step_checker | rules | read_only."""
    box = _decided_by.get()
    if box is not None:
        box["by"] = who
HANDOVER_DIR = os.path.join(STATE_DIR, "handovers")  # notes carried from a long conversation into a fresh one
# A conversation this long gets slower, pricier and less focused (well before Sonnet's 1M window): suggest starting
# fresh at each of these sizes, once.
CONTEXT_NUDGES = (sessions.LONG, 300_000)
SAVED_DAYS = 7  # saved tasks older than this are dropped
IDLE_CLOSE_S = 600  # an idle task's claude process is closed after this long (it stays resumable)
# Tasks never speak; Haiku sums up each round of their work, at the length behaviour.verbosity asks for.
SUMMARY = {"quiet": "Tell the user what happened in one short sentence.",
           "normal": "Tell the user what was done, what's next, and anything that needs them, in one to three natural "
                     "sentences.",
           "chatty": "Tell the user what was done, the notable steps along the way, what's next and anything that "
                     "needs them, in up to five natural sentences."}
QUOTE = {"type": "string", "description": "The user's own words from their latest message that give this answer, "
                                          "copied exactly (e.g. \"yes go ahead\")."}
GO_AHEAD = {"type": "boolean", "description": "True when the request itself is a clear, specific instruction to do "
             "this (\"restart cv\", \"commit the changes\", \"run the tests\", \"push it\"), or a question or "
             "lookup that changes nothing (\"explain how X works\"), so asking again would be redundant: it starts at once without a plan or step checks. False for open-ended or design work, "
             "or if anything is unclear. Needs user_quote."}
SHOW = {"type": "boolean", "description": "True when the user wants a detailed answer to read, not just hear: an "
         "explanation, walkthrough, review, comparison or write-up (\"explain how X works\", \"walk me through\", "
         "\"show me\"). The full answer then opens in a window on their screen when it's ready."}
ROUTE = {"type": "string", "enum": ["quick", "job"], "description": "quick (default): one step, one question, "
          "an explanation, one area of the code; one session does it. job: several parts, a design choice or more "
          "than one area; an orchestrator plans it (the user approves the plan), hands each piece to a worker and "
          "checks every step. Takes longer, more accurate. ALWAYS a job: a request to read a file of instructions or a "
          "brief and carry it out; several separate changes or features; anything the user calls a job, a plan or "
          "a list of changes; anything touching more than one area of the code. Ask the user if it could go either way."}
SKILL = {"type": "string", "description": "The exact name of a Claude Code skill to run for this (see Skills): the "
         "user's own, listed in your context, or the project's, from find_project. Omit when no skill fits."}
DIALOGUE = {"type": "boolean", "description": "With skill: true when the skill is a conversation (Socratic, a thinking "
            "partner, an interview, brainstorming) or the user wants to talk it through. The user then talks straight "
            "to it until they say \"back to cv\"."}
BUDGET = {"type": "number", "description": "A job's usage cap (default 10; 20 = twice as much), only if the user "
          "asked for a bigger or smaller one. It's subscription usage, not money."}
TASK_SCHEMA = {
    "type": "object",
    "properties": {
        "task_id": {"type": "string", "description": "Omit for a new task; reuse an id to revise that draft."},
        "title": {"type": "string"},
        "prompt": {"type": "string", "description": "Complete, self-contained instructions for doing the work."},
        "project_dir": {"type": "string", "description": "Absolute path or ~/path of the project."},
        "backend_model": {"type": "string", "enum": ["sonnet", "opus", "haiku", "fable"],
                          "description": "Usually omit it: the user's default (sonnet) runs the task. opus: hard "
                          "reasoning where a wrong answer is costly (architecture or design decisions, a bug that is "
                          "hard to pin down or a fix that already failed, subtle algorithms or maths, security-"
                          "sensitive changes, a large refactor). haiku: only tiny mechanical quick tasks (run the "
                          "tests, commit, push, a simple lookup), never a job. fable: only when the user asks for Fable by name. The user "
                          "naming a model always wins."},
        "spoken_summary": {"type": "string", "description": "One sentence to say out loud."},
        "go_ahead": GO_AHEAD,
        "show_output": SHOW,
        "route": ROUTE,
        "budget_usd": BUDGET,
        "skill": SKILL,
        "dialogue": DIALOGUE,
        "user_quote": QUOTE,
    },
    "required": ["title", "prompt", "project_dir", "spoken_summary"],
}
BACKEND_MODELS = ("sonnet", "opus", "haiku", "fable")


def pick_backend_model(args, user_text, default_job_model):
    """Clean up propose_task's backend_model in place: a stray spelling ("Opus 4", "claude-sonnet") becomes its alias,
    anything unknown is dropped (the configured default applies), and a job on haiku goes back to the job default
    unless the user asked for haiku themselves. Returns a note for the front agent, or ""."""
    raw = args.get("backend_model")
    if not raw:
        return ""
    name = next((m for m in BACKEND_MODELS if m in str(raw).lower()), None)
    if name is None:
        args.pop("backend_model")
        return f" (backend_model {raw!r} isn't one of {', '.join(BACKEND_MODELS)}; using the default.)"
    args["backend_model"] = name
    if name == "haiku" and args.get("route") == "job" and "haiku" not in words(user_text):
        args["backend_model"] = default_job_model
        return f" (A job doesn't run on haiku unless the user asks for it; using {default_job_model}.)"
    return ""


DECIDE_SCHEMA = {
    "type": "object",
    "properties": {
        "decision_id": {"type": "string"},
        "approve": {"type": "boolean"},
        "user_quote": QUOTE,
        "note": {"type": "string", "description": "Changes the user asked for, or their reason for saying no."},
        "scope": {"type": "string", "enum": ["once", "rest_of_task"],
                  "description": "rest_of_task only if the user said to stop asking about file edits for this task."},
    },
    "required": ["decision_id", "approve", "user_quote"],
}
CONTINUE_SCHEMA = {
    "type": "object",
    "properties": {
        "task_id": {"type": "string"},
        "message": {"type": "string", "description": "The follow-up, extra instruction or question, in the user's "
                                                     "terms. The work keeps its full context, so be brief."},
        "same_topic": {"type": "boolean", "description": "True only if this continues that task's own topic: a "
                       "follow-up, a clarification, a fix or next step for what it did. A different subject is false, "
                       "even in the same project (\"now explain the orb\" after a chat about the restart loop): that "
                       "gets a fresh conversation with propose_task."},
        "size": {"type": "string", "enum": ["small", "large"],
                 "description": "small: a follow-up, fix, question or status check on what that task did. large: "
                                "new work with several parts (several changes or features, a brief or file of "
                                "instructions to carry out); a quick task refuses it, start a job with propose_task."},
        "budget_usd": BUDGET,
        "plan_first": {"type": "boolean",
                       "description": "True if the user wants a plan to approve before any changes (\"let's plan "
                                      "first\", \"make a plan\", \"plan it out\")."},
        "go_ahead": GO_AHEAD,
        "show_output": SHOW,
        "skill": {"type": "string", "description": "Load this skill for the follow-up (a next step such as "
                  "proposal-review after proposal-check). Omit to carry on as it is."},
        "dialogue": {"type": "boolean", "description": "True to go back into a dialogue with this task (the user "
                     "talks straight to it again), or to start one with the skill given here."},
        "user_quote": QUOTE,
    },
    "required": ["task_id", "message", "same_topic", "size", "user_quote"],
}
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "decision_id": {"type": "string"},
        "answers": {"type": "array", "items": {"type": "string"},
                    "description": "One answer per question, in order: an option label or the user's own words."},
        "user_quote": QUOTE,
    },
    "required": ["decision_id", "answers", "user_quote"],
}


MODE_SCHEMA = {
    "type": "object",
    "properties": {
        "mode": {"type": "string", "enum": ["ask", "edits", "auto"],  # MODES
                 "description": "ask: check each new task, plan and change. edits (accept edits): file edits run "
                                "without asking, commands that change things still ask. auto: everything runs "
                                "without asking except risky steps the checker can't approve, and job plans."},
        "user_quote": QUOTE,
    },
    "required": ["mode", "user_quote"],
}

SOUND_SCHEMA = {
    "type": "object",
    "properties": {
        "on": {"type": "boolean", "description": "false: stop speaking out loud (replies show on screen only); true: "
                                               "speak again."},
        "user_quote": QUOTE,
    },
    "required": ["on", "user_quote"],
}

# These need a yes even in auto mode (some go to the step checker there, see CHECKABLE_RISKS): hard to undo, outside the project, or outward-facing.
RISKY_COMMANDS = [
    (r"\bsudo\b|\bdoas\b", "it needs root"),
    (r"\b(kill|pkill|killall)\b", "it stops running processes"),
    # pacman/yay/paru only when they change something (not -Q, -Ss, -Si, -Sl, -Sg, -F); yay or paru alone upgrades
    (r"\b(pacman|yay|paru)\s+-(?!Q|S[sigl]+\b|F(?![a-zA-Z]*y)|V\b|h\b)|\b(yay|paru)\s*($|[;&|\n])"
     r"|\b(apt(-get)?|dnf|zypper)\s+(install|reinstall|remove|purge|erase|upgrade|full-upgrade|dist-upgrade|update"
     r"|autoremove)\b|\bpip3?\s+install\s+--break|\bnpm\s+i(nstall)?\s+-g\b|\bflatpak\s+(install|uninstall|update)\b",
     "it installs or removes packages"),
    (r"\bgit\s+(push|reset\s+--hard|clean\s+-[a-zA-Z]*f|checkout\s+--\s|branch\s+-D|rebase)", "it rewrites or publishes git history"),
    (r"\b(npm|cargo|uv|twine)\s+publish\b", "it publishes a package"),
    (r"\bsystemctl\b[^;&|]*\b(enable|disable|start|stop|restart|mask|daemon-reload)\b|\bloginctl\b",
     "it changes system services"),
    (r"\b(curl|wget)\b[^|;&]*\|\s*(ba|z)?sh\b", "it runs a downloaded script"),
    # dd only with an if=/of= operand, so a shell variable or loop word named dd (`for dd in ...; $dd`) isn't one
    (r"(?<![\w$./-])dd\s+[^;&|\n]*\b(if|of)=|\b(mkfs\S*|fdisk|parted|wipefs|shutdown|reboot|poweroff)\b"
     r"|>\s*/dev/(sd|hd|vd|xvd|nvme|mmcblk|disk|dm-|mapper/|loop)", "it's a disk or power command"),
    (r"\bchmod\s+-R|\bchown\s+-R|>\s*/(etc|usr|boot)/", "it changes system files or permissions"),
]
# Windows (cmd and PowerShell) counterparts, matched case-insensitively and on any host: a model can emit them
# anywhere. They reuse the reasons above so IMPLIED_BY treats them alike. Deletes are handled in deletes().
_AT_COMMAND = (r"(?:^|[;&|(\n{}]|\bcmd(?:\.exe)?(?:\s+/[a-z])*?\s+/[ck]\s+|\s-c(?:ommand)?\s+"
               r"|\b(?:do|then|else|try)\s+|\bif\s+(?:not\s+)?(?:exist|defined)\s+\S+\s+|\berrorlevel\s+\d+\s+"
               r"|\)\s*)[\s\"']*")
_PS = r"(?:powershell|pwsh)(?:\.exe)?"
WINDOWS_RISKY_COMMANDS = [(re.compile(pat, re.I), why) for pat, why in [
    (_AT_COMMAND + r"(taskkill|Stop-Process)\b", "it stops running processes"),
    (_AT_COMMAND + r"wmic\b[^;&|]*\b(terminate|delete)\b", "it stops running processes"),
    (_AT_COMMAND + r"Start-Process\b[^;&|]*-Verb\s+RunAs\b", "it needs root"),
    (r"\b(winget|choco|scoop)(\.exe)?\s+(install|uninstall|remove|upgrade|update)\b", "it installs or removes packages"),
    (r"\bInvoke-Expression\b|" + _AT_COMMAND + r"iex\b|\bDownloadString\b|\b(irm|iwr|Invoke-RestMethod|Invoke-WebRequest)\b[^;&]*\|",
     "it runs a downloaded script"),
    # an encoded command or script file hides what it runs, so it can't be judged: ask
    (_AT_COMMAND + _PS + r"(?:\s+-(?!c\b|command\b)[A-Za-z]+(?::\S+)?(?:\s+[^-\s]\S*)?)*?\s+-(?:e|ec|en[a-z]*|f|fi[a-z]*)\b",
     "it runs a downloaded script"),
    (r"\bschtasks(\.exe)?\b|" + _AT_COMMAND + r"(sc(\.exe)?\s+(delete|stop|config|create)\b"
     r"|(Stop|Restart)-Service\b|net(\.exe)?\s+stop\b)", "it changes system services"),
    (_AT_COMMAND + r"(Set-ExecutionPolicy\b|netsh(\.exe)?\s+advfirewall\b|net(\.exe)?\s+user\b)",
     "it changes system files or permissions"),
    (_AT_COMMAND + r"(format(\.com)?\s+[A-Za-z]:|diskpart\b)|\b(bcdedit|cipher\s+/w|Format-Volume|Clear-Disk)\b"
     r"|\bshutdown(\.exe)?\s+/|\b(Restart|Stop)-Computer\b", "it's a disk or power command"),
    (r"\breg(\.exe)?\s+delete\b|\b(takeown|icacls)(\.exe)?\b", "it changes system files or permissions"),
]]
EDIT_TOOLS = ("Write", "Edit", "MultiEdit", "NotebookEdit")
SHELL_TOOLS = ("Bash", "PowerShell")  # PowerShell is the shell tool's name in Claude Code on Windows
SENSITIVE_DIRS = ("~/.ssh", "~/.gnupg", "/etc", "/usr", "/boot", "/var")
BOUNDARY_SENSITIVE_DIRS = ("~/.aws", "~/.azure")  # new entries use the boundary-safe match
# Windows locations, compared with ntpath semantics (case-insensitive, / or \, `..` collapsed) and a path-boundary
# check: the directory itself or something under it, never a sibling that merely shares a prefix.
WINDOWS_SENSITIVE_DIRS = (r"C:\Windows", r"C:\Program Files", r"C:\Program Files (x86)", r"C:\ProgramData")
WINDOWS_SENSITIVE_ENV = ("SystemRoot", "ProgramFiles", "ProgramFiles(x86)", "ProgramData", "APPDATA", "LOCALAPPDATA")
WINDOWS_SENSITIVE_HOME = (".ssh", ".gnupg", ".aws", ".azure")
WINDOWS_PATH = re.compile(r"^[A-Za-z]:|^\\\\|^//")  # a drive or UNC path, whatever the host


def _win_norm(p):
    return ntpath.normcase(ntpath.normpath(p))


def _win_under(p, d):
    """Boundary check on normalised Windows paths: d itself or anything below it."""
    return p == d or p.startswith(d.rstrip("\\") + "\\")


def _win_sensitive(path, env=None, state_dir=STATE_DIR):
    """True for a Windows system, program, app-data or key location. The app's own state dir (under
    %LOCALAPPDATA%) is carved out, so a write there gets the plain "outside the project" ask, as on Linux."""
    env = os.environ if env is None else env
    p = _win_norm(path)
    if state_dir and _win_under(p, _win_norm(state_dir)):
        return False
    dirs = list(WINDOWS_SENSITIVE_DIRS) + [env[k] for k in WINDOWS_SENSITIVE_ENV if env.get(k)]
    home = env.get("USERPROFILE") or os.path.expanduser("~")
    dirs += [ntpath.join(home, h) for h in WINDOWS_SENSITIVE_HOME]
    return any(_win_under(p, _win_norm(d)) for d in dirs)


def posix_scratch_dirs(env=None):
    """POSIX scratch folders: /tmp, plus $TMPDIR when it's a folder of its own (absolute, and not /, home, an
    ancestor of home or a system folder). mktemp and Claude Code's scratchpad both live under $TMPDIR."""
    env = os.environ if env is None else env
    dirs = ["/tmp"]
    t = env.get("TMPDIR", "")
    if t.startswith("/") and ".." not in t:
        t = os.path.normpath(t)
        home = os.path.normpath(env.get("HOME") or os.path.expanduser("~"))
        if (t not in ("/", "/home", "/root", "/etc", "/usr", "/boot", "/var", "/tmp")
                and not (home + "/").startswith(t + "/")):
            dirs.append(t)
    return dirs


def _tmp_only(paths, tempdir=None, win=False, scratch=None):
    """Every path is scratch space: strictly under /tmp/ or a dedicated $TMPDIR (POSIX, posix_scratch_dirs), or on
    Windows under the system temp dir (case-insensitive, boundary-safe); never with `..`. `win`/`tempdir` let the
    Windows form run on any host; `scratch` replaces the POSIX folders (tests)."""
    winmode = win or os.name == "nt"
    if tempdir is None and winmode:
        tempdir = tempfile.gettempdir()
    scratch = posix_scratch_dirs() if scratch is None else scratch

    def ok(p):
        if ".." in p:
            return False
        if not win:
            q = os.path.expanduser(p) if p.startswith("~/") else p
            if any(q.startswith(d.rstrip("/") + "/") and len(q) > len(d.rstrip("/")) + 1 for d in scratch):
                return True
        return winmode and bool(tempdir) and _win_norm(p) != _win_norm(tempdir) \
            and _win_under(_win_norm(p), _win_norm(tempdir))
    return bool(paths) and all(ok(p) for p in paths)


# A delete verb anywhere in a segment (after `if exist x`, `do`, `{`, `(`, `cmd /c`, any powershell options...), not
# as part of a longer word, path or option. `ri` is PowerShell's alias for Remove-Item.
_WIN_DELETE = re.compile(r"(?<![\w\-./\\$%:])(del|erase|rd|rmdir|ri|remove-item)(?![\w\-.\\:])", re.I)
_DOTNET_DELETE = re.compile(r"\[(?:System\.)?IO\.(?:File|Directory)\]::Delete\(", re.I)
_WIN_OPT_WITH_VALUE = ("include", "exclude", "filter", "stream", "credential")


def _win_delete(cmd, rest, project_dir, tempdir):
    """Why a cmd/PowerShell delete (del, erase, rd /s, Remove-Item) needs a yes, or None. Judged like the POSIX
    ones: scratch space is fine, forced or recursive deletes elsewhere ask, and a plain delete asks unless every
    target is inside the project and not in a sensitive location."""
    cmd = cmd.lower()
    if cmd == "ri":
        cmd = "remove-item"
    if cmd in ("rd", "rmdir") and not re.search(r"(^|\s)/s\b", rest, re.I):
        return None  # without /s it only removes an empty directory, as rmdir on Linux
    try:
        tok = shlex.split(rest, posix=False)
    except ValueError:
        tok = rest.split()
    tok = [t.strip("\"'") for t in tok]
    targets, forced, skip = [], cmd in ("rd", "rmdir"), False
    for i, t in enumerate(tok):
        if skip:
            skip = False
        elif t.startswith("-") and len(t) > 1:  # PowerShell parameter
            name = t.lstrip("-").split(":")[0].lower()
            if name and any(w.startswith(name) for w in ("recurse", "force")):
                forced = True
            elif name and any(w.startswith(name) for w in ("path", "literalpath")) and i + 1 < len(tok):
                targets.append(tok[i + 1])
                skip = True
            elif name in _WIN_OPT_WITH_VALUE:
                skip = True
        elif re.fullmatch(r"/[A-Za-z?](:\S*)?", t):  # cmd switch such as /q /s /f /a:h
            forced = forced or t[1].lower() in "sqf"
        else:
            targets.append(t)
    tmp = _tmp_only(targets, tempdir, win=True)
    if forced:
        return None if tmp else "it deletes files recursively or forcibly"

    def inside(t):
        if not project_dir or re.search(r"[%$~(]|\.\.", t):
            return False
        base = _win_norm(project_dir)
        full = _win_norm(ntpath.join(project_dir, t))
        return full != base and _win_under(full, base) and not _win_sensitive(full)
    if tmp or (targets and all(inside(t) for t in targets)):
        return None
    return "it deletes files outside the project"


def _is_scratch(p):
    return _tmp_only([p])


def deletes(cmd, project_dir=None, tempdir=None):
    """Why a shell command deletes files in a way that needs a yes, or None. Recursive/forced `rm` (flags in any
    position), `git rm`, `find -delete`/`-exec rm` and deletes from Python count; deleting only scratch files
    (under /tmp or a dedicated $TMPDIR, or Python caches) doesn't, judged by scratch.Shell through the command's own
    variables and cds. One that looks like scratch but can't be proven gives SCRATCH_MAYBE, which in auto mode the
    step checker judges. cmd/PowerShell deletes (del, rd /s, Remove-Item) are judged by _win_delete."""
    if _DOTNET_DELETE.search(cmd):
        return "it deletes files from a script"
    for seg in re.split(r"&&|\|\||[;&|\n]", cmd):  # cmd also chains with a single &
        if re.match(r"\s*[\"']?(echo|printf|grep|egrep|fgrep|rg|man|which|Write-Host|Write-Output)\b", seg, re.I) and not re.search(r"[({`$]", seg):
            continue  # the delete words are just text here (`echo rd /s`)
        for m in _WIN_DELETE.finditer(seg):
            rest = seg[m.end():].split("}")[0].strip().rstrip(")}").strip()
            if why := _win_delete(m.group(1), rest, project_dir, tempdir):
                return why
    worst = scratch.OK
    py = scratch.script_deletes(cmd, _is_scratch)
    if py == scratch.HARD:
        return "it deletes files from a script"
    sh = scratch.Shell(cmd, _is_scratch)
    # A lone & ends a command too (`cd /tmp & rm -rf ~/x` is two), but not the & of 2>&1, &> or |&.
    parts = re.split(r"(&&|\|\||[;|\n]|(?<![>&|])&(?![>&]))", cmd)
    segs, seps = parts[0::2], parts[1::2]
    cds, cwd, sure, at = 0, None, False, 0
    toks = []
    for k, seg in enumerate(segs):  # first pass: the top-level `cd`s, so a relative target can be placed
        try:
            tok = shlex.split(seg, comments=True)
        except ValueError:
            tok = seg.split()
        toks.append((tok, at))
        if tok[:1] == ["cd"] and sh._plain_prefix(cmd[:at]):
            cds += 1
        at += len(seg) + (len(seps[k]) if k < len(seps) else 0)
    track = scratch.cwd_trackable(cmd, cds)
    roots = {os.path.normpath(d) for d in posix_scratch_dirs() if os.path.isdir(d)}
    anchored = False  # the shell is in a temp folder itself (/tmp, $TMPDIR): a cd there doesn't fail
    for k, (tok, at) in enumerate(toks):
        if k and seps[k - 1] != "&&" and not (anchored and seps[k - 1] in (";", "\n")):
            sure = False  # the cd before may have failed, leaving the folder it started in
        if tok[:1] == ["cd"]:
            cwd = sh.cd_target(tok, at) if track and sh._plain_prefix(cmd[:at]) else None
            sure = cwd is not None
            after = seps[k] if k < len(seps) else None
            if after in ("&", "|"):  # in the background or a pipeline the cd happens in a subshell of its own
                cwd, sure = None, False
            anchored = (cwd in roots and len(tok) == 2 and after != "||"
                        and (k == 0 or seps[k - 1] in (";", "\n")))  # ran for sure, and nothing undoes it
            continue
        for i, t in enumerate(tok):
            git = t == "rm" and i > 0 and tok[i - 1] == "git"
            if t == "find":
                v = sh.find_verdict(tok, i, at, cwd, sure)
                if v == scratch.HARD:
                    return "it deletes files (find -delete)"
                worst = max(worst, v or scratch.OK)
            if t not in ("rm", "rmdir") or (t == "rmdir" and not git):
                continue
            if i and tok[i - 1] in ("-exec", "-execdir", "-ok", "-okdir"):
                continue  # judged with its find
            args = tok[i + 1:]
            opts = [a for a in args if a.startswith("-")]
            targets = [a for a in args if not a.startswith("-")]
            if git:
                if "--cached" not in opts and not all(sh.judge(a, at, cwd, sure) == scratch.OK for a in targets):
                    return "it deletes files from the project (git rm)"
                continue
            forced = any(o in ("--recursive", "--force") or (not o.startswith("--") and re.search(r"[rRf]", o))
                         for o in opts)
            if not forced:
                continue
            if not targets:
                return "it deletes files recursively or forcibly"  # rm -rf with what? ($(...) | xargs, ...)
            recursive = any(o == "--recursive" or (not o.startswith("--") and re.search(r"[rR]", o)) for o in opts)
            v = max(sh.judge(a, at, cwd, sure, recursive) for a in targets)
            if v == scratch.HARD:
                return "it deletes files recursively or forcibly"
            worst = max(worst, v)
    return SCRATCH_MAYBE if worst == scratch.SOFT else None


# A risky step still goes ahead without asking when the user's own request named it ("restart cv" → the restart,
# "push it" → git push). Reasons not listed here (downloaded scripts, disks, files outside the project) always ask.
# deletes() for a delete that looks like scratch space but can't be proven (a value made in a function or loop):
# the step checker may judge it in auto mode (CHECKABLE_RISKS)
SCRATCH_MAYBE = "it deletes what look like scratch files"


def temp_dirs():
    """The temp folders, as the checker is told them: /tmp and a dedicated $TMPDIR, or Windows' temp folder."""
    return [tempfile.gettempdir()] if os.name == "nt" else posix_scratch_dirs()


def scratch_rule():
    """What the step checker hears with a SCRATCH_MAYBE step: in auto mode, temp-folder deletes never ask."""
    return (f"THE USER'S RULE: in auto mode, deleting anything inside a temp folder ({', '.join(temp_dirs())}) is always "
            "fine, whoever made it and with globs too; only the temp folder itself isn't. Allow this step if every "
            "path it deletes lands inside one of them; refuse only when one could land elsewhere (a cd that may have "
            "failed, a value that may be empty or point outside).")
DELETE_WORDS = {"delete", "remove", "rm", "clean", "cleanup", "wipe"}
IMPLIED_BY = {
    "it restarts the voice app": {"restart", "relaunch", "reload"},
    "it needs root": {"sudo", "root", "install", "uninstall", "upgrade", "update"},
    "it stops running processes": {"kill", "stop", "quit"},
    "it installs or removes packages": {"install", "uninstall", "remove", "upgrade", "update"},
    "it rewrites or publishes git history": {"push", "reset", "rebase"},
    "it publishes a package": {"publish", "release"},
    "it changes system services": {"service", "systemctl", "enable", "disable", "start", "stop", "restart"},
    "it changes system files or permissions": {"chmod", "chown", "permissions"},
    "it deletes files from a script": DELETE_WORDS,
    "it deletes files (find -delete)": DELETE_WORDS,
    "it deletes files from the project (git rm)": DELETE_WORDS,
    "it deletes files recursively or forcibly": DELETE_WORDS,
    "it deletes files outside the project": DELETE_WORDS,
    SCRATCH_MAYBE: DELETE_WORDS,
}


# Approval modes, as in Claude Code: ask (the default) → edits (accept edits) → auto. Shift+Tab in the orb cycles
# them, the front agent switches them by voice, and the choice is kept across restarts.
MODES = ("ask", "edits", "auto")
MODE_NAMES = {"ask": "ask", "edits": "accept edits", "auto": "auto"}
MODE_FILE = os.path.join(STATE_DIR, "approval.json")
# In auto mode the step checker may let these risky steps through. Every other reason (root, git push or history
# rewrites, publishing, disk or power, downloaded scripts, system or key files, deleting outside the project or from a
# script, restarting cv) always comes to the user.
CHECKABLE_RISKS = {SCRATCH_MAYBE, "it installs or removes packages", "it stops running processes", "it changes system services",
                   "it changes a file outside the project"}
DELETE_RISKS = {"it deletes files recursively or forcibly", "it deletes files (find -delete)",
                "it deletes files from the project (git rm)"}


def load_mode():
    try:
        with open(MODE_FILE, encoding="utf-8") as f:
            mode = json.load(f).get("mode")
    except (OSError, ValueError, AttributeError):
        return "ask"
    return mode if mode in MODES else "ask"


def save_mode(mode):
    try:
        os.makedirs(STATE_DIR, exist_ok=True)
        tmp = MODE_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"mode": mode}, f)
        os.replace(tmp, MODE_FILE)
    except OSError as e:
        cvlog.log.event("mode-save-error", repr(e))


def deletes_inside(cmd, project_dir, nt=None):
    """True when every rm / git rm / find -delete target in a shell command is strictly inside the project folder
    (never the folder itself, home or the drive's root), so in auto mode the step checker may judge it. nt: judge
    Windows paths (backslashes kept, case-insensitive); defaults to this machine's kind."""
    nt = os.name == "nt" if nt is None else nt
    pm = ntpath if nt else os.path

    def full(p, base=None):
        p = pm.expanduser(p)
        p = pm.join(base, p) if base else p
        return pm.normcase(pm.abspath(p) if nt else os.path.realpath(p))

    root, home = full(project_dir), full("~")
    found = False
    for seg in re.split(r"&&|\|\||[;|\n]", cmd):
        try:
            tok = shlex.split(seg, comments=True, posix=not nt)
        except ValueError:
            return False
        if nt:
            tok = [t[1:-1] if len(t) > 1 and t[0] == t[-1] and t[0] in "'\"" else t for t in tok]
        for i, t in enumerate(tok):
            if t not in ("rm", "find"):
                continue
            if t == "find" and "-delete" not in tok[i:]:
                continue
            targets = [a for a in tok[i + 1:] if not a.startswith("-")]
            if t == "find":
                targets = targets[:1]
            if not targets:
                return False
            for a in targets:
                if "$" in a or "`" in a or "%" in a:
                    return False
                real = full(a, root)
                drive_root = pm.normcase(pm.splitdrive(real)[0] + pm.sep)
                if real in (root, home, drive_root, pm.sep) or not real.startswith(root.rstrip(pm.sep) + pm.sep):
                    return False
                found = True
    return found


SECRET_DIRS = ("~/.ssh", "~/.gnupg", "~/.aws", "~/.azure", "~/.password-store")


def reads_secrets(inp):
    """A Read/Grep/Glob of a key or credential folder: that still needs a yes."""
    path = inp.get("file_path") or inp.get("path") or inp.get("notebook_path") or ""
    if not path:
        return False
    real = os.path.realpath(os.path.expanduser(path))
    dirs = [os.path.realpath(os.path.expanduser(d)) for d in SECRET_DIRS]
    return any(real == d or real.startswith(d + os.sep) for d in dirs)


def checker_may_judge(why, name, inp, project_dir):
    """In auto mode: is this risky step one the step checker may approve, rather than always asking the user?"""
    if why in CHECKABLE_RISKS:
        return True
    return why in DELETE_RISKS and name in SHELL_TOOLS and deletes_inside(inp.get("command", ""), project_dir)


def risk(name, inp, project_dir):
    """Why this step needs a yes even in auto mode, or None (in auto mode some reasons go to the step checker)."""
    if name.endswith("restart_voice_app"):
        return "it restarts the voice app"
    if name in SHELL_TOOLS:
        cmd = inp.get("command", "")
        return (deletes(cmd, project_dir)
                or next((why for pat, why in RISKY_COMMANDS if re.search(pat, cmd)), None)
                or next((why for pat, why in WINDOWS_RISKY_COMMANDS if pat.search(cmd)), None))
    path = inp.get("file_path") or inp.get("notebook_path")
    if name in EDIT_TOOLS and path:
        real = os.path.realpath(os.path.expanduser(path))
        if any(os.path.normcase(real).startswith(os.path.normcase(os.path.realpath(os.path.expanduser(d))))
               for d in SENSITIVE_DIRS):
            return "it changes a sensitive system or key file"
        home_dirs = [os.path.normcase(os.path.realpath(os.path.expanduser(d))) for d in BOUNDARY_SENSITIVE_DIRS]
        if any(os.path.normcase(real) == d or os.path.normcase(real).startswith(d + os.sep) for d in home_dirs):
            return "it changes a sensitive system or key file"
        if (os.name == "nt" or WINDOWS_PATH.match(path)) and _win_sensitive(real if os.name == "nt" else path):
            return "it changes a sensitive system or key file"
        if not os.path.normcase(real).startswith(os.path.normcase(os.path.realpath(project_dir)) + os.sep):
            return "it changes a file outside the project"
    return None


EXIT_SCHEMA = {
    "type": "object",
    "properties": {
        "stop_running_work": {"type": "boolean",
                              "description": "True only after the user confirmed they want to quit even though work "
                                             "is still running."},
        "user_quote": QUOTE,
    },
    "required": ["user_quote"],
}


FIND_SCHEMA = {
    "type": "object",
    "properties": {"query": {"type": "string", "description": "Project name as the user said it, e.g. \"rmpc\"."}},
    "required": ["query"],
}
SESSIONS_SCHEMA = {
    "type": "object",
    "properties": {
        "project_dir": {"type": "string"},
        "query": {"type": "string", "description": "What the user wants to pick up, in their words."},
    },
    "required": ["project_dir"],
}
RESUME_SCHEMA = {
    "type": "object",
    "properties": {
        "session_id": {"type": "string", "description": "From find_sessions (or a propose_task reply)."},
        "project_dir": {"type": "string"},
        "title": {"type": "string", "description": "Short title for the task, e.g. \"thesis pretraining\"."},
        "message": {"type": "string", "description": "What the user wants now, to send into that conversation."},
        "plan_first": CONTINUE_SCHEMA["properties"]["plan_first"],
        "go_ahead": GO_AHEAD,
        "show_output": SHOW,
        "user_quote": QUOTE,
    },
    "required": ["session_id", "project_dir", "title", "message", "user_quote"],
}
CLOSE_SCHEMA = {
    "type": "object",
    "properties": {"task_id": {"type": "string"}, "user_quote": QUOTE},
    "required": ["task_id", "user_quote"],
}
START_OVER_SCHEMA = {
    "type": "object",
    "properties": {
        "task_id": {"type": "string", "description": "The task to wipe; \"all\" closes every open or saved task."},
        "user_quote": QUOTE,
    },
    "required": ["task_id", "user_quote"],
}
USAGE_SCHEMA = {"type": "object", "properties": {}}
SHOW_SCHEMA = {
    "type": "object",
    "properties": {"task_id": {"type": "string", "description": "The task whose output to show; omit for the latest."}},
}
FRESH_SCHEMA = {
    "type": "object",
    "properties": {
        "task_id": {"type": "string"},
        "keep": {"type": "string", "description": "Anything the user said to be sure to carry over (optional)."},
        "user_quote": QUOTE,
    },
    "required": ["task_id", "user_quote"],
}
RESTART_SCHEMA = {
    "type": "object",
    "properties": {
        "reason": {"type": "string", "description": "Why, in a few plain words (shown to the user)."},
        "run_while_down": {"type": "string", "description": "Optional shell command to run while the app is "
                                                            "stopped, e.g. a benchmark. Its output comes back to you."},
        "timeout_s": {"type": "integer", "description": "Limit for run_while_down, in seconds (default 600)."},
    },
    "required": ["reason"],
}


def prompt_note(key, **extra):
    """A prompt from the config, set off from the text it is appended to."""
    return "\n\n" + config.prompt(key, **extra)


def voice():
    """The assistant's voice (tasks never speak: their work shows in the live window, and Haiku reports on it)."""
    return config.get().voice_spec()


def front_context():
    """The context prompt from the config (who the user is, where things are) plus, unless user.load_global_claude_md
    is false, the user's global ~/.claude/CLAUDE.md, read fresh at every start.

    The global file is added by hand rather than via --setting-sources user, which would also load the user's hooks
    (e.g. VoiceCode's MessageDisplay hook, which would read Haiku's replies aloud a second time).
    """
    parts = [config.prompt("front_context")]
    global_md = pathlib.Path.home() / ".claude/CLAUDE.md"
    if config.get()["user"]["load_global_claude_md"] and global_md.exists():
        parts.append("# The user's global instructions (~/.claude/CLAUDE.md)\n\n" + global_md.read_text(encoding="utf-8"))
    if own := skills.scan():
        parts.append("# The user's skills (set skill on propose_task; a project's own skills show up when you find or "
                     "propose work in it)\n\n" + skills.describe(own))
    return "\n\n".join(parts)


def front_args(model, effort=""):
    """The `claude` arguments for the voice front end. Its system prompt is the config's front_agent text, written to
    a file (a long prompt on the command line can hit Windows' length limit). `effort` ("" = the model's default) comes
    right after the model, so the log's front:start line shows both (front_stats.py reads them there)."""
    os.makedirs(STATE_DIR, exist_ok=True)
    prompt_file = os.path.join(STATE_DIR, "front-agent.md")
    with open(prompt_file, "w", encoding="utf-8") as f:
        f.write(config.prompt("front_agent") + "\n")
    return ["--model", model, *(["--effort", effort] if effort else []), "--system-prompt-file", prompt_file,
            "--append-system-prompt", front_context(), "--tools", "",
            "--allowedTools", "mcp__voice__propose_task,mcp__voice__decide,mcp__voice__continue_task,"
                              "mcp__voice__answer_question,mcp__voice__set_approval_mode,mcp__voice__close_task,"
                              "mcp__voice__find_project,mcp__voice__show_output,mcp__voice__find_sessions,"
                              "mcp__voice__resume_session,mcp__voice__fresh_start,mcp__voice__start_over,"
                              "mcp__voice__end_session,mcp__voice__set_sound",
            "--strict-mcp-config", "--disable-slash-commands", "--setting-sources", "",
            "--include-partial-messages", "--no-session-persistence"]


def words(text):
    return re.findall(r"[a-z0-9']+", text.lower())


BIG_WORK_REFUSAL = ("Not sent: this is new multi-part work, so it gets its own job. Call propose_task with route job "
                    "(same project_dir), mentioning task {id}'s last result if it builds on it.")
_DO_VERB = re.compile(r"\b(?:carry\s+out|execute|implement|follow(?!\s+up\b)|apply|do|work\s+through)\s+"
                      r"(?:(?:the|those|these|all|of|its|their|every|each|my)\s+){0,3}"
                      r"(?:instructions|prompt|plan|brief|changes|tasks|steps|list|everything|all)\b", re.I)
_FILE_REF = re.compile(r"\.(?:md|markdown|txt)\b|\b(?:markdown|text)\s+file\b|\bchanges?\s+file\b", re.I)


def make_new_project(path):
    """A task for a new project ({new_project_dir}/<name>, where the front prompt puts new projects) gets its folder made,
    along with the projects folder itself if that's missing too (~/src often is on a fresh machine). Any other missing
    folder is left alone, so a mistyped path still fails. → True if it made it."""
    base = os.path.realpath(os.path.expanduser(config.get()["user"]["project_dirs"][0]))
    path = os.path.realpath(os.path.expanduser(path))
    if os.path.normcase(os.path.dirname(path)) != os.path.normcase(base) or os.path.basename(path) in ("", ".", ".."):
        return False
    try:
        os.makedirs(path)
    except OSError:
        return False
    return True


def asks_to_carry_out_file(message):
    """True when the message tells the work to carry out the instructions/plan/changes in a md/txt file (narrow on
    purpose: reading a file to answer a question, or a small task that merely mentions a file, doesn't match)."""
    return bool(_DO_VERB.search(message or "") and _FILE_REF.search(message or ""))


def plan_announce(d, t, plan, restored=False):
    """What Haiku hears when a plan needs the user's answer."""
    again = (" (cv restarted while it waited; the plan is unchanged and still needs their answer, so remind them "
             "of it)") if restored else ""
    return (f"[Decision {d.id} needed: your plan for task {t.id} ({t.title}) is ready{again}.\nPLAN:\n{plan[:4000]}\n]"
            " Tell the user your plan in two or three natural sentences and check they're happy for you to go"
            " ahead, in your own words. The full plan is in its output window. Answer follow-up questions from the"
            " plan. Never read code aloud.")


class Decision:
    """Something only the user can answer. kind: task | plan | tool | question."""

    def __init__(self, did, kind, title, body, task, asked_at):
        self.id, self.kind, self.title, self.body, self.task = did, kind, title, body, task
        self.asked_at = asked_at  # count of user messages when it was raised; the answer must come after
        self.answers = []  # for kind == "question"
        self.questions = []  # for kind == "question": the question texts, set by Backend._ask_user
        self.future = asyncio.get_running_loop().create_future()

    def resolve(self, approved, note="", scope="once"):
        if not self.future.done():
            self.future.set_result((approved, note, scope))


class Task:
    def __init__(self, tid, args):
        self.id = tid
        self.uid = uuid.uuid4().hex[:8]  # this instance of the id (ids are reused by later launches); kept when saved
        self.update(args)
        # draft → planning → building ⇄ idle (finished a round; session kept open for follow-ups) → closed,
        # or rejected / failed / stopped
        self.state = "draft"
        self.backend = None
        self.steps = 0
        self.auto_edits = False  # the user said to stop asking about edits; lasts for the whole task
        self.review_next_plan = False  # "plan first" asked for: show the plan even in auto mode
        self.pending_plan = None  # {"id", "text"}: a plan waiting for the user's answer; survives a cv restart
        self.plans = 0  # plans presented so far, for unique decision ids (t3-plan, t3-plan2) across restarts
        self.go_ahead = set()  # words of a request that was its own go-ahead ("commit it"); lasts one round
        self.digest = collections.deque(maxlen=12)
        self.session_id = None  # the Claude Code session, so the work can be resumed later
        self.fork = False  # resume into a copy of the session (it may be open elsewhere)
        self.context = 0  # tokens the conversation carries (from its latest model call)
        self.usage = usage.Totals()  # tokens by agent, this launch (main window, usage_status)
        self.nudged = 0  # how many of CONTEXT_NUDGES were passed on to Haiku
        self.idle_since = None  # monotonic time it went idle (set when a round ends)
        self.handover = None  # a Future while this conversation writes its handover note (see Front._fresh)
        self.fresh_from = ""  # this task carries on from that one via a handover
        self.fresh_after = None  # fresh_start asked while workers ran: its "keep", until they finish
        # jobs (orchestrator.py): spending so far (closed processes, step checks), the approved plan
        self.spent_before = self.check_cost = 0.0
        self.budget_warned = False
        self.plan = ""
        self.handed_back = ""
        self.go_ahead_words = set()  # a job's go-ahead, kept for a hand-back to a quick task
        self.last_asked = ""  # the user's latest request to it, so Haiku can tell a follow-up from a new topic
        self.skill_seen = ""  # the skill it last loaded itself (Skill tool), for the orb's skill badge
        self.last_result = ""
        self.output = ""  # file with the latest round's full result (see Backend._save_output)
        self.show_next = False  # open the output window when this round finishes
        self.was = ""  # for a task saved by an earlier launch: its state back then
        self.saved_at = time.time()

    @property
    def spent(self):
        """A job's usage so far: closed processes, step checks and the running process."""
        return self.spent_before + self.check_cost + (getattr(self.backend, "proc_cost", 0) or 0)

    def raise_budget(self, asked):
        """continue_task's budget_usd. A cap at or below what's already used would just block again, and that's never
        what the user meant by "raise the cap" (Haiku doesn't know the numbers and guessed 20, then 40, for a job that
        had used 45), so then the number counts as headroom on top of the usage so far. Returns the new cap."""
        asked = float(asked)
        self.budget = asked if asked > self.spent else self.spent + asked
        self.budget_warned = False
        return self.budget

    @property
    def live_key(self):
        """What names this task's live log and window (live.py): the id plus the instance, so a later task that
        reuses the id never shares them."""
        return f"{self.id}-{self.uid}"

    SAVED_STATES = ("planning", "building", "idle", "saved")

    def to_dict(self):
        return {"id": self.id, "uid": self.uid, "title": self.title, "project_dir": self.project_dir, "model": self.model,
                "session_id": self.session_id, "state": self.was if self.state == "saved" else self.state,
                "auto_edits": self.auto_edits, "go_ahead": sorted(self.go_ahead), "last_result": self.last_result[:400],
                "output": self.output, "context": self.context, "nudged": self.nudged,
                "kind": self.kind, "budget": self.budget, "plan": self.plan, "last_asked": self.last_asked,
                "pending_plan": self.pending_plan, "plans": self.plans,
                "spent_before": self.spent, "skill": self.skill, "dialogue": self.dialogue,
                "digest": list(self.digest)[-4:], "saved_at": time.time() if self.state != "saved" else self.saved_at}

    @classmethod
    def from_dict(cls, d):
        t = cls(d["id"], {"title": d["title"], "project_dir": d["project_dir"], "backend_model": d["model"]})
        t.uid = d.get("uid") or t.uid
        t.state, t.was = "saved", d.get("state", "idle")
        t.session_id, t.auto_edits = d.get("session_id"), d.get("auto_edits", False)
        t.go_ahead = set(d.get("go_ahead", []))  # survives a restart the request itself asked for
        t.last_result, t.saved_at = d.get("last_result", ""), d.get("saved_at", time.time())
        t.output = d.get("output", "")
        t.context, t.nudged = d.get("context", 0), d.get("nudged", 0)
        t.kind, t.budget, t.plan = d.get("kind", "quick"), d.get("budget", 10.0), d.get("plan", "")
        t.spent_before = d.get("spent_before", 0.0)
        t.last_asked = d.get("last_asked", "")
        pending = d.get("pending_plan")
        t.pending_plan = pending if isinstance(pending, dict) and pending.get("id") and pending.get("text") else None
        t.plans = d.get("plans", 0)
        t.skill, t.dialogue = d.get("skill", ""), bool(d.get("dialogue", False))
        t.digest.extend(d.get("digest", []))
        return t

    def update(self, args):
        self.title = args.get("title", getattr(self, "title", ""))
        self.prompt = args.get("prompt", getattr(self, "prompt", ""))
        self.project_dir = os.path.expanduser(args.get("project_dir", getattr(self, "project_dir", "~")))
        self.kind = args.get("route") or getattr(self, "kind", "quick")
        models = config.get()["models"]
        self.model = args.get("backend_model") or getattr(self, "model", models["job"] if self.kind == "job" else models["backend"])
        self.budget = float(args.get("budget_usd") or getattr(self, "budget", 10.0))
        self.skill = args.get("skill") or getattr(self, "skill", "")  # a Claude Code skill it runs (see skills.py)
        self.dialogue = bool(args.get("dialogue", getattr(self, "dialogue", False)))  # replies spoken word for word

    @property
    def asked_note(self):
        return f"; last asked: {self.last_asked[:80]!r}" if self.last_asked else ""

    @property
    def size_note(self):
        return f"; long conversation, {self.context // 1000}k tokens" if self.context >= CONTEXT_NUDGES[0] else ""

    @property
    def active(self):
        return self.state in ("planning", "building")

    @property
    def open(self):
        return self.active or self.state == "idle"


class App:
    """Shared state: the UI, speech, tasks, pending decisions, and notes queued for Haiku's next turn."""

    def __init__(self, ui, tts, front_model="haiku", front_effort=""):
        self.ui, self.tts = ui, tts
        self.tasks = {}
        self.decisions = collections.deque()
        self.front_notes = []  # outcomes Haiku should hear on its next turn (costs nothing until you speak)
        self.verbosity = "normal"  # quiet | normal | chatty
        self.mode = load_mode()  # approval mode: ask | edits | auto (MODES), kept across restarts
        self.user_speaking = lambda: False  # replaced by the voice UI
        self.on_exit = lambda: None  # set by the UI: close the app
        self.exit_requested = False
        self.restart_requested = False  # exit with RESTART_EXIT so scripts/cv relaunches the app
        self.front = Front(self, front_model, front_effort)
        self.output_was_open = False  # the last show_output found the task's window already open
        self.limits = None  # the subscription's limits (usage.parse_limits), from whichever stream saw them last
        self.plugin_skills = []  # [{"name", "description"}] from a task's initialize response (skills.scan's plugin)
        self.dialogue = None  # id of the task on the direct line: the user's words go to it, its replies are read out

    def note_limits(self, ev):
        """A rate_limit_event from any claude process. → the limits when they changed, else None."""
        lim = usage.parse_limits(ev)
        if lim is None or usage.same_limits(lim, self.limits):
            return None
        self.limits = lim
        return lim

    def usage_status(self):
        """What usage_status says: the limits, and each open task's tokens and model. Tokens only, no money."""
        lines = [usage.spoken_limits(self.limits) or "The limits aren't known yet (they come with the next reply)."]
        for t in self.tasks.values():
            if not (t.open or t.state == "saved") or not t.usage:
                continue
            tot = t.usage.total()
            line = (f"{t.id} ({t.kind}, {t.model}, {t.state}): {usage.fmt_tokens(usage.read_tokens(tot))} tokens "
                    f"read, {usage.cache_pct(tot) or 0}% of them from the cache, about {usage.fmt_tokens(tot['out'])} "
                    "written")
            if t.kind == "job" and getattr(t, "budget", None):
                line += f"; {round(100 * t.spent / t.budget)}% of its usage cap"
            lines.append(line + ".")
        return "\n".join(lines)

    # ---- approval mode ---------------------------------------------------------------------------------
    @property
    def full_approval(self):
        """Auto mode: work starts without a review card and runs without asking, except the risky steps."""
        return self.mode == "auto"

    @full_approval.setter
    def full_approval(self, on):
        self.mode = "auto" if on else "ask"

    def set_mode(self, mode, by="voice"):
        """Switch the approval mode; applies to running tasks at their next step. → the mode, or None if unknown."""
        mode = {"full": "auto", "accept_edits": "edits", "accept edits": "edits", "default": "ask"}.get(mode, mode)
        if mode not in MODES:
            return None
        changed, self.mode = mode != self.mode, mode
        save_mode(mode)
        cvlog.log.event("approval-mode", f"{mode} (by {by})")
        self.ui.status(f"approval mode: {MODE_NAMES[mode]}")
        if changed and by != "voice":  # Haiku switched it itself otherwise, so it knows
            self.front_notes.append(f"[The user switched the approval mode to {MODE_NAMES[mode]} with the keyboard.]")
        return mode

    def cycle_mode(self):
        """Shift+Tab: ask → accept edits → auto → ask."""
        return self.set_mode(MODES[(MODES.index(self.mode) + 1) % len(MODES)], by="keyboard")

    # ---- saved tasks -----------------------------------------------------------------------------------
    def next_task_id(self):
        nums = [int(t[1:]) for t in self.tasks if t[1:].isdigit()]
        return f"t{max(nums, default=0) + 1}"

    def save_tasks(self):
        keep = [t.to_dict() for t in self.tasks.values() if t.state in Task.SAVED_STATES and t.session_id]
        os.makedirs(STATE_DIR, exist_ok=True)
        tmp = TASKS_FILE + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(keep, f, indent=1)
        os.replace(tmp, TASKS_FILE)
        cvlog.log.event("tasks-saved", ", ".join(f"{d['id']}:{d['state']}" for d in keep) or "none")

    def load_saved_tasks(self):
        """Tasks left open by an earlier launch come back as state 'saved' (no session running until resumed)."""
        try:
            with open(TASKS_FILE, encoding="utf-8") as f:
                saved = json.load(f)
        except (OSError, ValueError):
            return []
        cutoff = time.time() - SAVED_DAYS * 86400
        tasks = [Task.from_dict(d) for d in saved if d.get("saved_at", 0) > cutoff and d.get("session_id")]
        for t in tasks:
            self.tasks[t.id] = t
        live.prune(t.live_key for t in self.tasks.values())  # no log of a task that is gone
        cvlog.log.event("tasks-loaded", ", ".join(f"{t.id}:{t.was} {t.title}" for t in tasks) or "none")
        return tasks

    def request_restart(self, task, args):
        """A task asked to restart the app (approved by the user): save everything, then exit for scripts/cv."""
        req = {"task_id": task.id, "session_id": task.session_id, "project_dir": task.project_dir,
               "reason": args.get("reason", ""), "command": (args.get("run_while_down") or "").strip(),
               "timeout_s": int(args.get("timeout_s") or 600), "requested_at": time.time()}
        os.makedirs(STATE_DIR, exist_ok=True)
        cvlog.log.event("restart-request", json.dumps(req))
        with open(RESTART_FILE, "w", encoding="utf-8") as f:
            json.dump(req, f, indent=1)
        self.save_tasks()
        self.ui.status(f"restarting for {task.id}: {req['reason']}")
        self.tts.say("Restarting now, back in a moment.", voice())
        self.exit_requested = self.restart_requested = True
        self.front.events.clear()

        async def go():
            for _ in range(60):  # let the line above play
                if not self.tts.speaking:
                    break
                await asyncio.sleep(0.1)
            self.on_exit()

        asyncio.create_task(go())

    # ---- skills and the direct line -----------------------------------------------------------------------
    def find_skill(self, name, project_dir):
        """The skill `name` as Claude Code would find it in `project_dir`, or None."""
        return skills.find(name, project_dir, self.plugin_skills)

    def skill_names(self, project_dir):
        return [e["name"] for e in skills.scan(project_dir, self.plugin_skills)]

    @property
    def dialogue_task(self):
        """The task on the direct line, or None. A task that was closed, stopped or failed drops the line; one saved
        after sitting idle keeps it (the next thing said resumes it)."""
        t = self.tasks.get(self.dialogue) if self.dialogue else None
        if t is None or not (t.open or t.state == "saved"):
            if self.dialogue:
                self.close_dialogue()
            return None
        return t

    @property
    def sound_off(self):
        return bool(getattr(self.tts, "silenced", False))

    def set_sound(self, on, by="voice"):
        """Sound on or off. Off: cv keeps listening and working, but says nothing out loud; replies (Haiku's and a
        dialogue skill's) still show on screen. Not the microphone mute. → True if it changed."""
        if self.tts is None or self.sound_off != on:
            return False
        self.tts.silenced = not on
        if not on:
            self.tts.stop()  # whatever is being said stops now
        cvlog.log.event("sound", f"{'on' if on else 'off'} by {by}")
        self.ui.status("sound on" if on else "sound off: replies show on screen only (s, or say \"sound on\")")
        return True

    def skill_activity(self):
        """What the orb's skill badge shows: [{"task", "skill", "kind"}], kind conversation (the direct line, in any
        state), needs you (a decision of its is waiting) or working. The dialogue first, then by task id; a one-off
        skill task that finished its round isn't listed."""
        out = []
        talk = self.dialogue_task
        if talk:
            out.append({"task": talk.id, "skill": talk.skill or talk.skill_seen or talk.title, "kind": "conversation"})
        waiting = {d.task.id for d in self.decisions if getattr(d, "task", None) is not None}
        for t in sorted(self.tasks.values(), key=lambda t: (len(t.id), t.id)):
            name = t.skill or t.skill_seen
            if t is talk or not name or not t.active:
                continue
            out.append({"task": t.id, "skill": name, "kind": "needs you" if t.id in waiting else "working"})
        return out

    def open_dialogue(self, task):
        if self.dialogue == task.id:
            return
        self.dialogue = task.id
        self.ui.status(f"in conversation with {task.id}" + (f" · {task.skill}" if task.skill else "")
                       + ": you're talking to it directly; say \"back to cv\" to leave")

    DIALOGUE_NOTES = 8  # lines of a dialogue kept for Haiku's next turn (the latest exchanges)

    def note_dialogue(self, task, line):
        """Keep Haiku in the picture about the direct line without a turn of its own: the latest lines go in front of
        what the user next says to it."""
        tag = f"[dialogue with {task.id}"
        self.front_notes.append(f"{tag}] {line}")
        mine = [n for n in self.front_notes if n.startswith(tag)]
        for old in mine[:-self.DIALOGUE_NOTES]:
            self.front_notes.remove(old)

    def close_dialogue(self, note=""):
        if not self.dialogue:
            return
        tid, self.dialogue = self.dialogue, None
        self.ui.status(f"conversation with {tid} ended; you're talking to cv again")
        if note:
            self.front_notes.append(note)

    def show_output(self, task=None):
        """Open a task's live output window (default: the task with the newest activity). One window per task: if it
        is already open nothing happens; if it was closed, the new one replays the whole log. → error or None"""
        if task is None:
            def newest(t):
                paths = [p for p in (live.path_for(t.live_key), t.output) if p and os.path.exists(p)]
                return max((os.path.getmtime(p) for p in paths), default=None)

            task = max((t for t in self.tasks.values() if newest(t) is not None), key=newest, default=None)
        saved = task.output if task and task.output and os.path.exists(task.output) else None
        if not task or not (live.has_events(task.live_key) or saved):
            return "There's no output to show yet."
        file = None if live.has_events(task.live_key) else saved  # no live log (a restored task): its saved Markdown
        # A new window rather than cv's own: it tiles in the current workspace and closes with q.
        try:
            opened = live.open_window(task.live_key, file=file, title=f"cv · {task.id} · {task.title}",
                                      cwd=task.project_dir if os.path.isdir(task.project_dir) else None)
        except OSError as e:
            self.ui.error(f"couldn't open the output window: {e}")
            return f"Couldn't open the window ({e})."
        cvlog.log.event("show-output", f"{task.id} {'opened' if opened else 'already open'}")
        self.output_was_open = not opened
        if opened:
            self.ui.status(f"{task.id}: output opened in a new window")
        return None

    # ---- decisions -------------------------------------------------------------------------------------
    async def ask(self, d, announce=None):
        cvlog.log.event("decision-open", f"{d.id} [{d.kind}] {d.title}")
        self.decisions.append(d)
        if len(self.decisions) == 1:
            self.ui.card(d)
        if announce:
            self.front.notify(announce)
        try:
            result = await d.future
            cvlog.log.event("decision-closed", f"{d.id} -> {result}")
            return result
        finally:
            self.decisions.remove(d)
            if self.decisions:
                self.ui.card(self.decisions[0])

    def drop_decisions(self, task):
        """A closed task's pending decisions go away (its plan won't be answered any more)."""
        task.pending_plan = None
        for d in list(self.decisions):
            if d.task is task:
                d.resolve(False, "(task closed)")

    def restore_pending_plans(self):
        """Plans an earlier launch left waiting for an answer come back as decisions (card, window, Haiku told).
        Answering one resumes the saved session: approved, it carries out the plan; declined, it revises it.
        → the tasks with a restored plan. Call it once the event loop runs."""
        tasks = [t for t in self.tasks.values() if t.state == "saved" and t.pending_plan]
        for t in tasks:
            asyncio.create_task(self._saved_plan(t))
        return tasks

    async def _saved_plan(self, t):
        p = t.pending_plan
        d = self.new_decision(p["id"], "plan", f"{p['id']} · plan for {t.title}", p["text"], t)
        self.show_output(t)
        ok, note, scope = await self.ask(d, announce=plan_announce(d, t, p["text"], restored=True))
        if t.state != "saved" or t.pending_plan is not p:
            return  # closed, or picked up another way in the meantime
        t.pending_plan = None
        live.emit(t.live_key, "plan", id=p["id"], status="approved" if ok else "declined", note=note or None)
        why = "(cv restarted while your plan waited for the user's answer, so the answer comes as this message.)"
        if ok:
            t.auto_edits |= scope == "rest_of_task"
            t.backend = self.backend_for(t, resume=True)
            if t.kind == "job":
                t.backend.plan_approved(p["text"])
            t.state = "building"
            message = (f"{why} The user approved your plan" + (f", with this note: {note}" if note else "") +
                       ". You're out of plan mode: carry it out now.")
        else:
            t.review_next_plan = True
            t.backend = self.backend_for(t, resume=True, plan=True)
            t.state = "planning"
            message = (f"{why} The user wants changes to your plan: {note or 'revise it'}. Revise the plan and "
                       "present it again with ExitPlanMode.")
        self.save_tasks()
        await t.backend.start(message)
        self.ui.status(f"{t.id}: resumed with your answer to {p['id']}")

    def new_decision(self, did, kind, title, body, task):
        return Decision(did, kind, title, body, task, self.front.user_turns)

    def find(self, did):
        return next((d for d in self.decisions if d.id == did), None)

    def resolve_by_keyboard(self, d, approved, note=""):
        cvlog.log.event("decision-key", f"{d.id} approved={approved} note={note!r}")
        d.resolve(approved, note)
        if note != "__edited__":
            self.front_notes.append(f"[{d.id} {'approved' if approved else 'declined'} by the user on the keyboard"
                                    f"{': ' + note if note else ''}]")

    @property
    def pending(self):
        return self.decisions[0] if self.decisions else None

    # ---- tasks -----------------------------------------------------------------------------------------
    def backend_for(self, task, **kw):
        if task.kind == "job":
            from orchestrator import JobBackend  # imports this module, so only once it's loaded
            return JobBackend(self, task, **kw)
        return Backend(self, task, **kw)

    async def review_task(self, task):
        if task.kind == "job":  # no review card: the orchestrator's plan is what the user approves
            self.ui.status(f"{task.id}: job started — the plan comes to you for approval — {task.title}")
            return await self._start(task)
        if task.go_ahead:
            self.ui.status(f"{task.id}: starting — your request was the go-ahead — {task.title}")
            return await self._start(task)
        if self.full_approval:
            self.ui.status(f"{task.id}: starting (auto mode) — {task.title}")
            return await self._start(task)
        while True:
            body = f"project: {task.project_dir}   back end: {task.model}\n\n{task.prompt}"
            d = self.new_decision(f"{task.id}-review", "task", f"Task {task.id}: {task.title}", body, task)
            approved, note, _ = await self.ask(d)
            if note == "__edited__":
                continue  # the prompt was edited in place; show the updated card again
            if approved:
                if note:  # e.g. "yes, but use SQLite": part of what to do, so it goes into the prompt
                    task.prompt += f"\n\nThe user's note when approving: {note}"
                await self._start(task)
            else:
                task.state = "rejected"
            return

    async def _start(self, task):
        for other in self.tasks.values():
            if (other is not task and other.state == "idle" and other.project_dir == task.project_dir
                    and not other.backend.running_workers()):
                await other.backend.close()
        task.state = "planning" if task.kind == "job" or not (self.mode != "ask" or task.go_ahead) else "building"
        task.backend = self.backend_for(task)
        await task.backend.start()
        if config.get()["behaviour"]["auto_show_output"]:
            self.show_output(task)

    # ---- what Haiku sees -------------------------------------------------------------------------------
    def context_prefix(self):
        lines, self.front_notes = self.front_notes, []
        for t in self.tasks.values():
            if t.active and t.digest:
                lines.append(f"[task {t.id} ({t.state}) recent activity: " + " | ".join(t.digest) + "]")
        idle = [f"{t.id} in {t.project_dir} ({t.title}{t.size_note}{t.asked_note})" for t in self.tasks.values()
                if t.state == "idle"]
        if idle:
            lines.append("[open for follow-ups: " + "; ".join(idle) + "]")
        saved = [f"{t.id} in {t.project_dir} ({t.title}{t.size_note}{t.asked_note})" for t in self.tasks.values()
                 if t.state == "saved"]
        if saved:
            lines.append("[saved from an earlier session, resumable with continue_task: " + "; ".join(saved) + "]")
        if self.decisions:
            lines.append("[waiting on the user: " + ", ".join(f"{d.id} ({d.title})" for d in self.decisions) + "]")
        if self.sound_off:
            lines.append("[sound off: the user can't hear you, they read your replies on screen]")
        if self.dialogue:
            lines.append(f"[in a conversation with task {self.dialogue}: once nothing is waiting on the user, what they "
                         "say goes straight to it until they say \"back to cv\"]")
        if self.mode == "auto":
            lines.append("[approval mode: auto. Work starts and runs without asking; only risky steps and job plans "
                         "come back. Only report results]")
        elif self.mode == "edits":
            lines.append("[approval mode: accept edits. File edits run without asking; commands that change things "
                         "still come back]")
        return "\n".join(lines)


class Front:
    """Haiku with a tiny system prompt and three tools. It presents the work as its own, but Claude Code does it."""

    def __init__(self, app, model="haiku", effort=""):
        self.app = app
        self.splitter = SentenceSplitter()
        # Busy/interrupt tracking uses times, not counts: Claude Code can fold messages sent while it's busy into
        # one turn (one result for two sends), which made a counter drift so Haiku looked busy forever and every
        # later reply was dropped as "interrupted".
        self._sent = self._ended = self._activity = 0.0  # last message sent / turn ended / stream event
        self._discard_at = None  # set by an interrupt: drop that turn's leftover text (see _discarding)
        self.closing = False
        self.user_turns = 0
        self.last_user_text = ""
        self._home_nudged = -1  # user turn in which a task drafted in ~ was redirected to a named project
        self._sessions_nudged = -1  # user turn in which a new task was pointed at earlier conversations
        self._skills_nudged = -1  # user turn in which a new task was pointed at its folder's skills
        self.events = collections.deque()  # app → Haiku announcements, sent when nobody is talking
        self.wake = asyncio.Event()
        tools = SdkMcpServer("voice", {
            "propose_task": ("Draft a piece of work you will do once the user approves it. Nothing runs until then.",
                             TASK_SCHEMA, self._propose),
            "decide": ("Pass on the user's spoken answer to a pending decision (task review, plan, or step).",
                       DECIDE_SCHEMA, self._decide),
            "continue_task": ("Send a follow-up, extra instruction or question to an open task (running, or "
                              "finished but open). It continues with everything it already knows.",
                              CONTINUE_SCHEMA, self._continue),
            "answer_question": ("Pass on the user's answer to a question you asked them during your work.",
                                ANSWER_SCHEMA, self._answer),
            "find_sessions": ("List earlier conversations in a project folder (yours and ones the user had in a "
                              "terminal), best match first. Use it when they pick up a project or earlier work.",
                              SESSIONS_SCHEMA, self._find_sessions),
            "resume_session": ("Carry on an earlier conversation from find_sessions with what the user wants now. "
                               "It continues with everything that conversation knew.", RESUME_SCHEMA, self._resume),
            "find_project": ("Find a project folder on the user's machine by name. Use it whenever they mention a "
                             "project without a path; never ask them where it is.", FIND_SCHEMA, self._find),
            "fresh_start": ("Carry a task on in a fresh conversation: it writes a handover note of what's worth "
                            "keeping, closes, and a new task starts from the note. For long conversations, when the "
                            "user agrees.", FRESH_SCHEMA, self._fresh_start),
            "start_over": ("Clean slate: close a task (or \"all\") with no handover and no resume offer, so the next "
                           "task starts with empty context and uses no old history. For \"new task, forget the old one\".",
                           START_OVER_SCHEMA, self._start_over),
            "close_task": ("Close an open or saved task the user is done with (\"forget it\", \"close that\").",
                           CLOSE_SCHEMA, self._close),
            "set_approval_mode": ("Switch the approval mode, like Claude Code's: ask, edits (accept edits) or auto. It stays until changed.",
                                  MODE_SCHEMA, self._set_mode),
            "set_sound": ("Turn your voice off (you keep listening and working; replies show on screen only) or back "
                          "on.", SOUND_SCHEMA, self._set_sound),
            "show_output": ("Open a task's window on the user's screen: its full output when a round is finished, "
                            "or its work live while it runs. For when they want to read, see or watch it (\"show "
                            "me\", \"put that on screen\", \"let me read it\", \"open the live output\").",
                            SHOW_SCHEMA, self._show),
            "usage_status": ("How much of the user's subscription limits is used (five-hour and weekly) and how "
                             "many tokens each open task has used. For \"how much usage is left\", \"am I near my "
                             "limit\", \"how expensive was that job\".", USAGE_SCHEMA, self._usage_status),
            "end_session": ("Close the voice assistant when the user says goodbye or asks to exit or quit.",
                            EXIT_SCHEMA, self._end_session),
        })
        self.proc = ClaudeProc(
            front_args(model, effort),
            cwd=str(pathlib.Path.home()), sdk_servers=[tools], on_event=self._on_event, name="front",
            # No auto-memory and no automatic CLAUDE.md discovery: Haiku's context is exactly front_context().
            # Project knowledge loads in the Claude Code session for that project, when work happens there.
            env={"CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1", "CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1"})

    async def start(self):
        await self.proc.start()
        asyncio.create_task(self._results())
        asyncio.create_task(self._pump())

    async def say(self, text, from_user=True):
        if from_user:
            self.user_turns += 1
            self.last_user_text = text
        prefix = self.app.context_prefix()
        self._sent = time.monotonic()
        await self.proc.send(f"{prefix}\n{text}" if prefix else text)

    STALL_S = 30  # busy with no output for this long: assume the turn is over, so nothing waits on it forever

    @property
    def generating(self):
        now = time.monotonic()
        if self._sent <= self._ended:
            return False
        if now - max(self._sent, self._activity) > self.STALL_S:
            self._ended = now
            self._discard_at = None
            self.app.ui.dim("(Haiku went quiet; carrying on)")
            return False
        return True

    def notify(self, text):
        """Queue an announcement (a decision to explain, a task result) for Haiku to speak about."""
        if self.app.exit_requested:
            cvlog.log.event("notify-dropped", text[:300])
            return  # saying goodbye: drop late task results and decisions
        cvlog.log.event("notify", text[:500])
        self.events.append(text)
        self.wake.set()

    async def _pump(self):
        while True:
            await self.wake.wait()
            self.wake.clear()
            while self.events:
                while self.generating or self.app.user_speaking():
                    await asyncio.sleep(0.1)
                if self.app.exit_requested or not self.events:
                    self.events.clear()
                    break
                await self.say(self.events.popleft(), from_user=False)

    async def interrupt(self):
        if self.generating:
            # Text from the interrupted turn keeps arriving for a moment (and its leftover is flushed when it ends);
            # drop all of it so it isn't spoken after you finish talking.
            self._discard_at = time.monotonic()
            self.splitter = SentenceSplitter()
            try:
                await self.proc.interrupt()
            except Exception:  # noqa: BLE001 - already finished
                pass

    @property
    def _discarding(self):
        """True while the interrupted turn's leftovers arrive. Ends at its result, when a reply to a newer message
        starts (see _on_event), or after 10 s at most, so it can never swallow later replies."""
        if self._discard_at is not None and time.monotonic() - self._discard_at > 10:
            self._discard_at = None
        return self._discard_at is not None

    def _speak(self, sentences):
        if self._discarding:
            return
        for s in sentences:
            self.app.ui.agent("haiku", s)
            self.app.tts.say(s, voice(), "haiku")

    def speak_direct(self, text, skill="skill"):
        """Read out a dialogue task's reply as it is (no Haiku turn), in the same voice, so it sounds like one
        assistant. The transcript and the orb's status line name the skill as the speaker."""
        who = f"skill:{skill}"
        splitter = SentenceSplitter()
        for s in splitter.feed(text) + splitter.flush():
            self.app.ui.agent(who, s)
            self.app.tts.say(s, voice(), who)

    def _on_event(self, ev):
        if ev.get("type") == "rate_limit_event":
            self.app.note_limits(ev)
        if ev.get("type") == "stream_event":
            e = ev["event"]
            now = self._activity = time.monotonic()
            if e.get("type") == "message_start":
                if self._sent <= self._ended:
                    self._sent = now  # a reply is streaming, so it's busy even if we didn't just send
                if self._discard_at is not None and self._sent > self._discard_at:
                    self._discard_at = None  # this is the reply to what you said after interrupting
            if e.get("type") == "content_block_delta" and e["delta"].get("type") == "text_delta":
                self._speak(self.splitter.feed(e["delta"]["text"]))
            elif e.get("type") == "message_stop":
                self._speak(self.splitter.flush())

    async def _results(self):
        while (res := await self.proc.results.get()) is not None:
            if self._discarding:
                self.app.ui.dim("(interrupted)")
            self._speak(self.splitter.flush())
            self.splitter = SentenceSplitter()  # next reply gets the early first chunk again
            self._discard_at = None
            self._ended = time.monotonic()
            if self.app.exit_requested and not self.generating:
                asyncio.create_task(self._exit_after_goodbye())
            u = res.get("usage", {})
            self.app.ui.dim(f"haiku turn: in {u.get('input_tokens', 0)} + cache {u.get('cache_read_input_tokens', 0)}"
                            f"/{u.get('cache_creation_input_tokens', 0)}, out {u.get('output_tokens', 0)}")
        if not self.closing:  # a normal quit closes it on purpose
            self.app.ui.error("the Haiku process exited")

    # ---- tools -----------------------------------------------------------------------------------------
    def _check_quote(self, quote, asked_at=-1):
        """The user's latest message must contain the quoted words, and it must be newer than the question."""
        q = words(quote or "")
        said = set(words(self.last_user_text))
        if not q or not set(q) <= said:
            return "Rejected: user_quote isn't in the user's latest message. Ask them and wait for a clear answer."
        if self.user_turns <= asked_at:
            return "Rejected: the user hasn't answered since this was raised. Ask them first."
        return None

    async def _propose(self, args):
        args = dict(args)
        note = pick_backend_model(args, self.last_user_text, config.get()["models"]["job"])
        if note:
            self.app.ui.status("back-end model:" + note)
        return await self._propose_task(args) + note

    async def _propose_task(self, args):
        tid = args.get("task_id")
        # Safety net for "work on my luffy project" drafted in plain ~: point Haiku at the project before anything
        # starts (in auto mode it would start straight away). A second call in ~ goes through.
        home = os.path.realpath(os.path.expanduser("~"))
        if (os.path.realpath(os.path.expanduser(args.get("project_dir", "~"))) == home
                and self._home_nudged != self.user_turns):
            if found := await asyncio.to_thread(named_project, self.last_user_text):
                self._home_nudged = self.user_turns
                self.app.ui.status(f"project folder: suggesting {found} instead of ~")
                return (f"Not created yet: the user named a project, and {found} is that project's folder. Call "
                        f"propose_task again with project_dir {found}. (If ~ really is right, call it again unchanged.)")
        if err := self._check_skill(args, tid):
            return err
        if args.get("route") == "job" and not tid:
            tid = self.app.next_task_id()
            task = self.app.tasks[tid] = self._new_task(tid, args)
            if args.get("go_ahead") and not self._check_quote(args.get("user_quote")):
                task.go_ahead_words = set(words(self.last_user_text))  # for a hand-back to a quick task
            asyncio.create_task(self.app.review_task(task))
            return (f"Started job {tid}: you're working out the plan, which comes to the user for approval before "
                    "anything changes. Say in a few words that you're on it; then stay quiet until the plan is ready.")
        # Earlier conversations in this folder (cv's or the user's own): offer them once before starting from zero.
        if not tid and self._sessions_nudged != self.user_turns:
            self._sessions_nudged = self.user_turns
            found = await self._earlier(args.get("project_dir", "~"), self.last_user_text, limit=4)
            if os.path.realpath(os.path.expanduser(args.get("project_dir", "~"))) == home:
                found = [x for x in found if x["score"] >= 2]  # ~ holds every general chat: only clear topic matches
            if found:
                self.app.ui.status(f"earlier conversations in {args.get('project_dir')}: offering {len(found)}")
                return ("Not created yet. There are earlier conversations in this folder, best match first:\n"
                        + "\n".join(map(sessions.describe, found)) + "\nIf one is clearly the work they're picking up "
                        "or building on, call resume_session with it (same go_ahead/show_output/plan_first), so it "
                        "carries on with what it already knows. If two could fit, ask in a few words which. If it's "
                        "new, unrelated work, call propose_task again unchanged.")
        go = bool(args.get("go_ahead"))
        if go and (err := self._check_quote(args.get("user_quote"))):
            return err + " (Needed for go_ahead; or propose it without go_ahead.)"
        if (self.app.full_approval or go) and not tid:
            tid = self.app.next_task_id()
            task = self.app.tasks[tid] = self._new_task(tid, args)
            if go:
                task.go_ahead = set(words(self.last_user_text))
                task.prompt += prompt_note("go_note")
            asyncio.create_task(self.app.review_task(task))
            return (f"Started task {tid} right away ({'their request was the go-ahead' if go else 'auto mode'}). "
                    "Say in a few words that you're on it, without repeating what they asked; don't ask for approval.")
        if tid in self.app.tasks and self.app.tasks[tid].state == "draft":
            self.app.tasks[tid].update(args)
            self._apply_show(self.app.tasks[tid], args)
            for d in self.app.decisions:  # refresh the open review card
                if d.task is self.app.tasks[tid]:
                    d.resolve(False, "__edited__")
            return f"Draft {tid} updated; still waiting for decision {tid}-review. Nothing has run."
        tid = self.app.next_task_id()
        task = self.app.tasks[tid] = self._new_task(tid, args)
        asyncio.create_task(self.app.review_task(task))
        return (f"Draft {tid} is waiting for the user's decision {tid}-review. Nothing has run. Check they want you to "
                "start, briefly and without repeating their request (for complex work, one sentence on your approach).")

    def _check_skill(self, args, tid=None, task=None):
        """Settle propose_task's (or continue_task's) skill in place: its exact name, and dialogue per the config's
        skills lists. → a refusal for Haiku, or None. A new task in a folder with skills of its own, proposed without
        one, is pointed at them once."""
        project_dir = task.project_dir if task else args.get("project_dir", "~")
        name = (args.get("skill") or "").strip()
        if not name:
            args.pop("skill", None)
            if task or tid or self._skills_nudged == self.user_turns:
                return None
            own = skills.project_skills(project_dir)
            if not own:
                return None
            self._skills_nudged = self.user_turns
            self.app.ui.status(f"skills in {project_dir}: offering {', '.join(e['name'] for e in own)}")
            return ("Not created yet. This folder has skills of its own:\n" + skills.describe(own) + "\nIf one fits "
                    "the request, call propose_task again with skill set (and dialogue if it's a conversation). If none "
                    "fits, call it again unchanged.")
        entry = self.app.find_skill(name, project_dir)
        if entry is None:
            known = self.app.skill_names(project_dir)
            return (f"Not {'sent' if task else 'created'}: there's no skill called {name!r} in {project_dir}. "
                    + (f"Skills there: {', '.join(known)}. " if known else "There are no skills there. ")
                    + "Use one of those names, or leave skill out.")
        if args.get("route") == "job" or (task and task.kind == "job"):
            return ("Not created: a skill runs in a quick task, never a job (its steps happen in one conversation). "
                    "Call it again without route job." if not task else
                    "Not sent: a job can't run a skill. Start a quick task for it with propose_task (same project_dir).")
        args["skill"] = entry["name"]
        lists = config.get()["skills"]
        if entry["name"] in lists["dialogue"]:
            args["dialogue"] = True
        elif entry["name"] in lists["never_dialogue"]:
            args["dialogue"] = False
        return None

    def _new_task(self, tid, args):
        task = Task(tid, args)
        task.last_asked = self.last_user_text
        return self._apply_show(task, args)

    @staticmethod
    def _apply_show(task, args):
        """show_output asked for: open the result in a window, and have the work write it as a full answer."""
        task.show_next = bool(args.get("show_output"))
        if task.show_next:
            task.prompt += prompt_note("show_note")
        return task

    async def _decide(self, args):
        d = self.app.find(args.get("decision_id", ""))
        if not d:
            return "No such pending decision. " + (self.app.context_prefix() or "Nothing is waiting.")
        if err := self._check_quote(args.get("user_quote"), d.asked_at):
            return err
        approve, note = bool(args.get("approve")), args.get("note", "")
        d.resolve(approve, note, args.get("scope", "once"))
        self.app.ui.status(f"{d.id}: {'approved' if approve else 'declined'} by voice "
                           f"(\"{args.get('user_quote')}\"){' — ' + note if note else ''}")
        if d.kind == "task":
            return (f"Task {d.task.id} approved; you're planning it now and will be told when your plan is ready."
                    if approve else f"Task {d.task.id} dropped.")
        if d.kind == "plan":
            return "Plan approved; you're building it now." if approve else "You'll revise the plan with their changes."
        return "Done." if approve else "Okay, that step is skipped."

    async def _continue(self, args, from_tool=True):
        task = self.app.tasks.get(args.get("task_id", ""))
        if not task or not (task.open or task.state == "saved"):
            return "That task isn't open any more. For more work there, draft a new task with propose_task."
        if err := self._check_quote(args.get("user_quote")):
            return err
        if not args.get("same_topic"):
            # A new subject gets its own conversation; the old one stays open (or resumable) for its own topic.
            return ("Not sent: that's a different topic from what this task is about, so it gets a fresh "
                    "conversation. Call propose_task for it instead (same project_dir is fine). If it really is the "
                    "same topic, call continue_task again with same_topic true.")
        if from_tool and task.kind != "job" and (args.get("size") == "large" or asks_to_carry_out_file(args.get("message", ""))):
            return BIG_WORK_REFUSAL.format(id=task.id)  # a quick task never grows into a job
        said = args["message"]  # their words, for the status lines (the notes below are for the work only)
        task.last_asked = said
        if args.get("budget_usd"):
            was = task.spent >= task.budget
            cap = task.raise_budget(args["budget_usd"])
            self.app.ui.status(f"{task.id}: usage cap now {cap:.0f} ({task.spent / cap:.0%} used)")
            if was:  # it was told the cap stopped it and can't change the cap itself, so say it's lifted
                args = {**args, "message": args["message"] + "\n\n(The job's usage cap has been raised, so commands "
                        "will run again: carry on.)"}
        if (task.kind == "job" and not task.active and task.context >= CONTEXT_NUDGES[0]
                and not (task.backend and task.backend.running_workers())):
            # A long orchestrator starts over from its state file and done list instead of carrying its history.
            if task.backend:
                await task.backend.close()
            task.session_id, task.context, task.nudged = None, 0, 0
            task.backend = self.app.backend_for(task)
            task.state = "planning"
            await task.backend.start(task.backend.opening(f"(follow-up) {said}"))
            self.app.ui.status(f"{task.id}: fresh orchestrator from the saved state: \"{said}\"")
            return "Carrying on with that job now." + " " + config.prompt("short_ack")
        if args.get("skill"):  # the next skill on the same work ("now review it")
            if err := self._check_skill(args, task=task):
                return err
            task.skill = args["skill"]
            args = {**args, "message": args["message"] + prompt_note("skill_note", skill=task.skill)}
        elif args.get("dialogue") and task.skill and (err := self._check_skill({"skill": task.skill}, task=task)):
            return err
        if args.get("dialogue") and task.kind != "job":
            if not task.dialogue and task.state != "saved":
                # Its system prompt was set at start without the dialogue rules (a resumed one gets them there).
                args = {**args, "message": args["message"] + prompt_note("dialogue_narration")}
            task.dialogue = True
            self.app.open_dialogue(task)
        go = bool(args.get("go_ahead")) and not args.get("plan_first")
        if go:
            task.go_ahead = set(words(self.last_user_text))
            args = {**args, "message": args["message"] + prompt_note("go_note")}
        if args.get("show_output"):
            task.show_next = True
            args = {**args, "message": args["message"] + prompt_note("show_note")}
        waiting = [d for d in self.app.decisions if d.task is task and d.kind != "task"]
        if waiting:
            # The task is paused inside that step/plan/question and won't read a new message until it's answered
            # (that froze a session for 2 minutes), so decline it and let the instruction ride along as the note.
            for d in waiting:
                d.resolve(False, f"(said by voice) {args['message']}")
                self.app.ui.status(f"{d.id}: declined so your new instruction gets through")
            if args.get("plan_first"):
                task.review_next_plan = True
            return (f"The waiting {', '.join(d.id for d in waiting)} was declined, and the instruction went to the "
                    "work with it, so it's acting on it now. Tell the user that in a few words.")
        how = await self._send_to_task(task, args["message"], said, plan_first=bool(args.get("plan_first")), go=go)
        if how == "resumed":
            return "Resumed that work where it left off, with everything it knew. Say so in a few words."
        if how == "planning":
            return "Planning that now; you'll present the plan for approval before anything changes."
        return ("Continuing that work now." if how == "continuing" else "Added to the work in progress.") + " " + config.prompt("short_ack")

    async def _send_to_task(self, task, text, said, plan_first=False, go=False):
        """Hand the user's words to an open or saved task. → "resumed" | "planning" | "continuing" | "added"."""
        message = f"The user says (by voice): {text}"
        if task.state == "saved":  # from an earlier launch: resume its Claude Code session with full context
            # Saved while still planning (its plan never got an answer): go back to planning, so the plan is
            # presented again rather than the work starting unapproved.
            plan = plan_first or (task.was == "planning" and not go)
            if plan:
                task.review_next_plan = True
                message += "\n\nPlan this first, then present a plan for approval before changing anything."
            task.backend = self.app.backend_for(task, resume=True, plan=plan)
            task.state = "planning" if plan else "building"
            await task.backend.start(message)
            self.app.ui.status(f"{task.id}: resumed: \"{said}\"")
            return "resumed"
        task.digest.append(f"user said: {said[:80]}")
        was_idle = task.state == "idle"
        if plan_first:
            task.review_next_plan = True
            # Back into plan mode in the same session: it plans with everything it already knows, and the new plan
            # comes back as a decision like the first one did.
            await task.backend.proc.control({"subtype": "set_permission_mode", "mode": "plan"})
            task.state = "planning"
            message += "\n\nPlan this first: investigate as needed, then present a plan for approval before changing anything."
        elif was_idle:
            task.state = "building"
        # Arrives between steps if it's mid-work; starts a new round if it was idle. Edits/commands still ask.
        log_round(task, message, queued=not was_idle)
        await task.backend.proc.send(message)
        how = "planning" if plan_first else "continuing" if was_idle else "added"
        self.app.ui.status(f"{task.id}: {'added to the running work' if how == 'added' else how}: \"{said}\"")
        return how

    async def relay(self, task, text):
        """The direct line: the user's words go to the dialogue task as they are, without a Haiku turn. Haiku hears
        about it on its next turn, from the notes."""
        self.user_turns += 1
        self.last_user_text = text
        task.last_asked = text
        self.app.note_dialogue(task, f"the user: {text[:200]}")
        await self._send_to_task(task, text, text)

    async def _end_session(self, args):
        if err := self._check_quote(args.get("user_quote")):
            return err
        running = [t for t in self.app.tasks.values() if t.active]
        if running and not args.get("stop_running_work"):
            names = ", ".join(f"{t.id} ({t.title})" for t in running)
            return (f"Not closing yet: still working on {names}. Ask the user whether to stop that and quit, or wait "
                    "for it to finish. If they confirm, call end_session again with stop_running_work=true.")
        self.app.exit_requested = True  # from here on, nothing new reaches Haiku (see notify and _pump)
        self.events.clear()
        self.app.ui.status(f"closing (\"{args.get('user_quote')}\")")
        for t in running:  # stop the work now, so its last messages don't keep the conversation going
            await t.backend.stop()
        return "Closing after this reply. Say a short, natural goodbye (a few words), nothing else."

    async def _exit_after_goodbye(self):
        # Let the goodbye finish playing (capped, in case speech is stuck), then close the app.
        for _ in range(100):
            if not self.app.tts.speaking:
                break
            await asyncio.sleep(0.1)
        self.app.on_exit()

    async def _set_sound(self, args):
        if err := self._check_quote(args.get("user_quote")):
            return err
        on = bool(args.get("on"))
        if not self.app.set_sound(on, by="voice"):
            return f"Sound is already {'on' if on else 'off'}."
        if on:
            return "Sound is back on. Say so in a few words."
        return "Sound is off: they read your replies on screen now. Reply in a few words (it shows, isn't spoken)."

    async def _set_mode(self, args):
        if err := self._check_quote(args.get("user_quote")):
            return err
        mode = self.app.set_mode(args.get("mode", ""))
        if mode is None:
            return f"Unknown mode {args.get('mode')!r}: use one of {', '.join(MODES)}."
        self.app.ui.status(f"approval mode: {MODE_NAMES[mode]} (\"{args.get('user_quote')}\")")
        if mode == "auto":
            return ("Auto mode is on, and stays on (also after a restart) until they change it. Work starts as soon as "
                    "you propose it and runs without checking in; just report results. A checker approves risky steps "
                    "that clearly serve the request (installing packages, services, stopping processes, files outside "
                    "the project, deleting inside it). Root, git push or history rewrites, deleting outside the "
                    "project, disk or power commands, publishing and restarting cv still come to them, and so does a "
                    "job's plan. Confirm in a sentence.")
        if mode == "edits":
            return ("Accept-edits mode is on: file edits run without asking and quick tasks skip the plan; a new task "
                    "still needs their yes, and commands that change things still come to them. Confirm in a few words.")
        return "Back to ask mode: you check each new task, its plan and each change with them. Confirm in a few words."

    async def _find(self, args):
        hits = await asyncio.to_thread(find_projects, args.get("query", ""))
        self.app.ui.status(f"find_project {args.get('query', '')!r}: " + (", ".join(h["path"] for h in hits[:3]) or "nothing"))
        if not hits:
            return ("No folder by that name under ~ (checked ~/src, ~ and ~/.config). If it's new, create it in ~/src. "
                    "Otherwise ask for another name, or make it a task in ~ to search more widely.")
        def line(h):
            own = skills.project_skills(h["path"])
            return (f"- {h['path']}  [{', '.join(h['markers']) or 'no project files'}]  {h['modified']}"
                    + (f"  skills: {', '.join(e['name'] for e in own)}" if own else ""))
        return "Best matches first (folder, project files, last modified):\n" + "\n".join(map(line, hits))

    async def _earlier(self, project_dir, query, limit=6):
        """Earlier conversations in a folder, minus the ones open as tasks right now (those take continue_task)."""
        live = {t.session_id for t in self.app.tasks.values() if t.open and t.session_id}
        return await asyncio.to_thread(sessions.sessions, project_dir, query, limit, live)

    async def _find_sessions(self, args):
        found = await self._earlier(args.get("project_dir", "~"), args.get("query") or self.last_user_text)
        self.app.ui.status(f"find_sessions {args.get('project_dir')}: {len(found)} found")
        if not found:
            return "No earlier conversations in that folder. Start new work with propose_task."
        saved = {t.session_id: t.id for t in self.app.tasks.values() if t.state == "saved"}
        return "Best match first:\n" + "\n".join(
            sessions.describe(s) + (f" [saved task {saved[s['id']]}]" if s["id"] in saved else "") for s in found)

    async def _resume(self, args):
        sid = args.get("session_id", "")
        if err := self._check_quote(args.get("user_quote")):
            return err
        if task := next((t for t in self.app.tasks.values() if t.session_id == sid), None):
            return await self._continue({**args, "task_id": task.id, "same_topic": True}, from_tool=False)  # one cv already knows
        found = {s["id"]: s for s in await asyncio.to_thread(sessions.sessions, args.get("project_dir", "~"), "", 200)}
        if sid not in found:
            return "No conversation with that id in that folder. Check find_sessions."
        tid = self.app.next_task_id()
        task = self.app.tasks[tid] = Task(tid, args)
        task.state, task.was, task.session_id = "saved", "idle", sid
        task.fork = found[sid]["busy"]  # maybe open in a terminal right now: carry on in a copy, not the same file
        self.app.ui.status(f"{tid}: picking up {found[sid]['title'] or sid[:8]!r}" + (" (as a copy)" if task.fork else ""))
        return await self._continue({**args, "task_id": tid, "same_topic": True}, from_tool=False)

    async def _usage_status(self, args):
        return (self.app.usage_status() + "\n(Answer in a sentence or two, in percent and rough token counts. "
                "It's subscription usage: never mention money or dollars.)")

    async def _show(self, args):
        task = None
        if tid := args.get("task_id"):
            if not (task := self.app.tasks.get(tid)):
                return "No such task."
        if err := self.app.show_output(task):
            return err
        if self.app.output_was_open:
            return ("Its window was already open, so it was brought to the front (it may be on another workspace). "
                    "Say so in a few words; don't claim anything new appeared in it.")
        return "It's open in a window on their screen now. Say so in a few words."

    async def _fresh_start(self, args):
        task = self.app.tasks.get(args.get("task_id", ""))
        if not task or not task.session_id or not (task.open or task.state == "saved"):
            return "No open or saved task by that id."
        if err := self._check_quote(args.get("user_quote")):
            return err
        if task.active or task.handover:
            return "It's still working. Start fresh once this round finishes; tell the user that."
        if busy := task.backend and task.backend.running_workers():
            # Closing the session now would kill them; Backend._results starts fresh once they've finished.
            task.fresh_after = args.get("keep", "")
            return (f"Its {' and '.join(busy)} is still working, so the fresh start waits until that "
                    "finishes, then happens by itself. Say so in a few words.")
        asyncio.create_task(self._fresh(task, args.get("keep", "")))
        return "Writing a handover note, then starting a fresh conversation from it. Say so in a few words."

    async def _fresh(self, old, keep):
        ask = config.prompt("handover_ask") + (f"\n\nThe user especially wants to keep: {keep}" if keep else "")
        old.handover = asyncio.get_running_loop().create_future()
        self.app.ui.status(f"{old.id}: writing a handover ({old.context // 1000}k tokens so far)")
        try:
            if old.state == "saved":
                old.backend = self.app.backend_for(old, resume=True)
                old.state = "building"
                await old.backend.start(ask)
            else:
                old.state = "building"
                log_round(old, ask)
                await old.backend.proc.send(ask)
            note = (await asyncio.wait_for(old.handover, 600)).strip()
        except asyncio.TimeoutError:
            note = ""
        finally:
            old.handover = None
        if not note:
            old.state = "idle"
            self.notify(f"[The handover for {old.id} didn't come through, so it's still the same conversation.] "
                        "Tell the user in one sentence.")
            return
        os.makedirs(HANDOVER_DIR, exist_ok=True)
        path = os.path.join(HANDOVER_DIR, f"{time.strftime('%Y%m%d-%H%M%S')}-{old.id}.md")
        with open(path, "w", encoding="utf-8") as f:
            f.write(f"# Handover from {old.id} · {old.title}\n\n*{old.project_dir}, session {old.session_id}*\n\n{note}\n")
        if old.backend:
            await old.backend.close()
        old.state = "closed"
        tid = self.app.next_task_id()
        start = "handover_job" if old.kind == "job" else "handover_start"
        new = self.app.tasks[tid] = Task(tid, {"title": old.title, "project_dir": old.project_dir,
                                               "backend_model": old.model, "route": old.kind,
                                               "prompt": config.prompt(start, project=old.project_dir, note=note)})
        if old.kind == "job":  # the same job: its cap and spending carry over
            new.budget, new.plan = old.budget, old.plan
            new.spent_before = old.spent_before + old.check_cost
        new.fresh_from = old.id
        new.go_ahead = {"handover"}  # straight in, no plan review: it only reads the note
        self.app.ui.status(f"{tid}: fresh conversation for {old.title!r} from {old.id}'s handover ({path})")
        await self.app._start(new)

    async def _start_over(self, args):
        tid = args.get("task_id", "")
        if err := self._check_quote(args.get("user_quote")):
            return err
        if tid == "all":
            targets = [t for t in self.app.tasks.values() if t.open or t.state == "saved"]
        else:
            targets = [t for t in [self.app.tasks.get(tid)] if t]
        if not targets:
            return "No such task."
        for t in targets:
            if t.backend and t.open:
                await t.backend.close()
            t.state = "closed"
            self.app.drop_decisions(t)
            live.close_task(t.live_key)
        self.app.save_tasks()
        self._sessions_nudged = self.user_turns  # the new task must not be pointed back at the old conversations
        return (f"Wiped {', '.join(t.id for t in targets)}: nothing carries over. Now call propose_task for what "
                "they want to do, with a fresh start. Say so in a few words.")

    async def _close(self, args):
        task = self.app.tasks.get(args.get("task_id", ""))
        if not task:
            return "No such task."
        if err := self._check_quote(args.get("user_quote")):
            return err
        if task.backend and task.open:
            await task.backend.close()
        task.state = "closed"
        self.app.drop_decisions(task)
        live.close_task(task.live_key)
        self.app.save_tasks()
        return f"Closed {task.id}."

    async def _answer(self, args):
        d = self.app.find(args.get("decision_id", ""))
        if not d or d.kind != "question":
            return "No such pending question. " + (self.app.context_prefix() or "Nothing is waiting.")
        if err := self._check_quote(args.get("user_quote"), d.asked_at):
            return err
        answers = [str(a) for a in args.get("answers") or [] if str(a).strip()]
        qs = d.questions
        if len(answers) < len(qs):  # before, missing answers went to the task as empty strings
            missing = "; ".join(f"Q{i + 1}: {q}" for i, q in enumerate(qs) if i >= len(answers))
            return (f"Not sent: {len(qs)} questions need {len(qs)} answers, in order, and you gave {len(answers)}. "
                    f"Still unanswered: {missing}. Ask the user about those, then call answer_question again "
                    "with every answer.")
        d.answers = answers
        d.resolve(True)
        self.app.ui.status(f"{d.id}: answered by voice: {'; '.join(d.answers)}")
        return "Got it, carrying on."


class Backend:
    """One Claude Code session per task: plan mode first, then every edit or command needs the user's yes."""

    @property
    def system_prompt(self):  # appended to Claude Code's own (orchestrator.JobBackend has its own)
        return config.prompt("dialogue_narration" if self.task.dialogue else "narration")

    def __init__(self, app, task, resume=False, plan=False):
        self.app, self.task = app, task
        self.agents = {}  # subagent task_id → its type, while it runs (a background one outlives the round)
        # In auto or accept-edits mode (or for a request that was its own go-ahead) it skips the separate planning
        # round (it still thinks before acting); in ask mode, plan mode first, so the plan can be reviewed. Never the
        # CLI's own acceptEdits: in that mode Claude
        # Code also runs rm/mv/mkdir in the project by itself, so they'd skip the app's risk check. Auto-approval
        # happens here, in _permission.
        # A resumed session (earlier launch, or after a restart) carries on in default mode unless a plan is wanted.
        mode = self._mode(plan, resume)
        args = ["--model", task.model, "--permission-mode", mode, "--append-system-prompt", self.system_prompt]
        args += self._extra_args()
        if resume and task.session_id:
            args += ["--resume", task.session_id] + (["--fork-session"] if task.fork else [])
            task.fork = False  # the copy gets its own id (from init), which is the one resumed from now on
        elif not resume:
            args += ["--name", f"cv · {task.title}"]  # a title for find_sessions, and for claude --resume
        tools = SdkMcpServer("voiceapp", self._tools())
        self.proc = ClaudeProc(args, cwd=task.project_dir, can_use_tool=self._permission_logged, on_event=self._on_event,
                               sdk_servers=[tools], name=f"task-{task.id}")
        self.questions = 0

    # ---- hooks (orchestrator.JobBackend overrides them) --------------------------------------------------
    def _mode(self, plan, resume):
        # A skill brings its own steps, so it skips the planning round (each edit and command still asks).
        t = self.task
        return "plan" if plan or not (self.app.mode != "ask" or t.go_ahead or t.skill or resume) else "default"

    def _extra_args(self):
        return []

    def _tools(self):
        return {"restart_voice_app": (
            "Restart the Claude Voice app you are running inside, instead of killing it: to free the GPU (e.g. for "
            "a benchmark) or to load changes to its code. The user approves it first. The app saves its state, "
            "stops, runs run_while_down (if given) in this project folder, starts again, and resumes this session "
            "with that command's output. After calling it, end your turn and wait.", RESTART_SCHEMA, self._restart)}

    # ---- the task's live log (live.py): never raises into the task ------------------------------------------------
    def _live(self, kind, **fields):
        key = getattr(self.task, "live_key", None)
        if key:
            live.emit(key, kind, **fields)

    async def send_user(self, text, queued=False):
        """Send a message to the session, and log it as the start of a round (queued: it arrives mid-round)."""
        log_round(self.task, text, queued)
        await self.proc.send(text)

    def _nested(self, ev):
        """parent / agent fields for an event that happened inside a subagent."""
        parent = ev.get("parent_tool_use_id")
        if not parent:
            return {}
        return {"parent": parent, "agent": self.__dict__.setdefault("agent_names", {}).get(parent)}

    def _live_event(self, ev):
        """Log what a stream event shows: text, thinking, tool calls and results, subagents starting, progressing and
        ending, and the round's output tokens."""
        t = ev.get("type")
        d = self.__dict__
        names = d.setdefault("agent_names", {})  # Agent tool_use id → subagent type
        tool_names = d.setdefault("tool_names", {})  # tool_use id → tool name (for the result's meta)
        if t == "assistant":
            nest = self._nested(ev)
            msg = ev.get("message") or {}
            content = msg.get("content") or []
            thought = d.setdefault("thought", set())  # message ids whose thinking is logged (blocks come one by one)
            if any(b.get("type") == "thinking" for b in content) and (msg.get("id") or id(msg)) not in thought:
                thought.add(msg.get("id") or id(msg))
                self._live("thinking", **nest)
            for b in content:
                if b.get("type") == "text" and b.get("text", "").strip():
                    self._live("text", text=b["text"], **nest)
                elif b.get("type") == "tool_use":
                    inp = b.get("input") or {}
                    tool_names[b.get("id")] = b.get("name")
                    if b.get("name") in ("Agent", "Task"):
                        names[b["id"]] = inp.get("subagent_type") or "agent"
                    self._live("tool_use", id=b.get("id"), name=b.get("name"), summary=live.summarize(b.get("name"), inp),
                               input=inp if b.get("name") in live.FULL_INPUT_TOOLS else None,
                               subagent_type=names.get(b.get("id")), **nest)
            self._live_usage(ev, msg, nest)
            if not nest:  # the round's output tokens (a message repeats with growing usage: keep its highest)
                per = d.setdefault("out_tokens", {})
                out = (msg.get("usage") or {}).get("output_tokens")
                if isinstance(out, int) and out > per.get(msg.get("id"), 0):
                    per[msg.get("id")] = out
                    total = sum(per.values())
                    if total - d.get("out_logged", 0) >= TOKENS_STEP:
                        d["out_logged"] = total
                        self._live("tokens", out=total)
        elif t == "user":
            content = ev.get("message", {}).get("content")
            for b in content if isinstance(content, list) else []:
                if isinstance(b, dict) and b.get("type") == "tool_result":
                    body = b.get("content")
                    if isinstance(body, list):
                        body = "\n".join(x.get("text", "") for x in body if isinstance(x, dict))
                    body = body if isinstance(body, str) else json.dumps(body, ensure_ascii=False, default=str)
                    meta = live.result_meta(tool_names.get(b.get("tool_use_id")), ev.get("tool_use_result"))
                    self._live("tool_result", tool_use_id=b.get("tool_use_id"), text=body[:live.RESULT_MAX],
                               is_error=bool(b.get("is_error")), truncated=True if len(body) > live.RESULT_MAX else None,
                               meta=meta, **self._nested(ev))
        elif t == "system" and ev.get("subtype") == "task_started":
            use = ev.get("tool_use_id")
            name = ev.get("subagent_type") or names.get(use) or "agent"
            names[use] = name
            d.setdefault("agent_uses", {})[ev.get("task_id")] = (use, name)
            brief = ev.get("prompt")
            self._live("subagent_start", id=ev.get("task_id"), name=name, description=ev.get("description"), parent=use,
                       brief=brief[:BRIEF_MAX] if isinstance(brief, str) else None, model=self._agent_model(name))
        elif t == "system" and ev.get("subtype") == "task_progress":
            use, _ = d.get("agent_uses", {}).get(ev.get("task_id"), (None, None))
            if use is not None:
                u = ev.get("usage") or {}
                self._live("progress", id=ev.get("task_id"), parent=use,
                           step=str(ev.get("description") or ev.get("last_tool_name") or ""),
                           tokens=u.get("total_tokens"), tool_uses=u.get("tool_uses"), ms=u.get("duration_ms"))
        elif t == "system" and ev.get("subtype") in ("task_updated", "task_notification"):
            status = (ev.get("patch") or {}).get("status") or ev.get("status")
            if status in ("completed", "failed", "stopped", "killed", "error"):
                u = ev.get("usage") or {}
                ends = d.setdefault("agent_ends", {})  # task_id → its end was logged without totals
                if ev.get("task_id") in ends:  # the totals came after the end: log the end again with them
                    if u:
                        use, name = ends.pop(ev["task_id"])
                        self._live("subagent_end", id=ev.get("task_id"), name=name, status=status, parent=use,
                                   tokens=u.get("total_tokens"), tool_uses=u.get("tool_uses"), ms=u.get("duration_ms"))
                    return
                use, name = d.setdefault("agent_uses", {}).pop(ev.get("task_id"), (None, "agent"))
                if use is not None:
                    self._live("subagent_end", id=ev.get("task_id"), name=name, status=status, parent=use,
                               tokens=u.get("total_tokens"), tool_uses=u.get("tool_uses"), ms=u.get("duration_ms"))
                    if not u:
                        ends[ev.get("task_id")] = (use, name)
        elif t == "rate_limit_event":
            lim = usage.parse_limits(ev)
            self.app.note_limits(ev)
            if lim is not None and not usage.same_limits(lim, d.get("limits_logged")):
                d["limits_logged"] = lim
                self._live("limits", **lim)
        elif t == "result":
            for mid, (key, nest) in list(d.get("usage_keys", {}).items()):  # each message's last numbers
                self._log_usage(mid, key, nest, final=True)
            d["out_tokens"], d["out_logged"], d["thought"] = {}, 0, set()
            d["usage_logged"], d["usage_keys"] = {}, {}

    def _totals(self):
        """The task's usage.Totals (made here for a task object that has none)."""
        if getattr(self.task, "usage", None) is None:
            self.task.usage = usage.Totals()
        return self.task.usage

    def _live_usage(self, ev, msg, nest):
        """Count one assistant message's usage (task totals) and log it (usage events, see live.py)."""
        u = usage.msg_usage(msg)
        if u is None:
            return
        key = ev.get("parent_tool_use_id") or "main"
        mid = msg.get("id") or f"m{id(msg)}"
        self._totals().add(key, mid, u)
        self.__dict__.setdefault("usage_keys", {})[mid] = (key, nest)
        self._log_usage(mid, key, nest)

    def _log_usage(self, mid, key, nest, final=False):
        """A usage event for message mid when it's new, its input changed or its output grew by TOKENS_STEP; at the
        round's end (final) whenever its numbers differ from the ones logged."""
        cur = self._totals().msgs.get((key, mid))
        logged = self.__dict__.setdefault("usage_logged", {})
        last = logged.get(mid)
        if not cur or last == cur:
            return
        if (final or last is None or usage.read_tokens(cur) != usage.read_tokens(last)
                or cur["out"] - last["out"] >= TOKENS_STEP):
            logged[mid] = dict(cur)
            self._live("usage", msg=mid, model=cur.get("model"), **{f: cur.get(f, 0) for f in usage.FIELDS}, **nest)

    def _round_usage(self, res):
        """The round's exact usage per model, from result.modelUsage (cumulative for this claude process), and the
        task's totals settled with it."""
        now = usage.model_usage(res.get("modelUsage"))
        before = self.__dict__.get("model_usage_base") if self.__dict__.get("model_usage_proc") is self.proc else {}
        self.model_usage_base, self.model_usage_proc = now, self.proc
        per_model = usage.round_delta(now, before or {})
        self._totals().settle(per_model)
        return per_model

    def _agent_model(self, name):
        """The model a subagent of this kind was set up with (orchestrator.JobBackend knows); None here."""
        return None

    def _cap_pct(self):
        """How much of a job's usage cap is used, in percent (orchestrator.JobBackend); None here."""
        return None

    async def _permission_logged(self, name, inp, req):
        """The permission handler claude is given: _permission, plus a line in the live log with who decided."""
        box = {"by": "auto"}
        _decided_by.set(box)  # this request's own task context, so concurrent requests don't mix
        resp = await self._permission(name, inp, req)
        try:
            ok = resp.get("behavior") == "allow"
            if not (ok and box["by"] == "auto" and name in QUIET_TOOLS):
                use, agent = self.__dict__.get("agent_uses", {}).get(req.get("agent_id"), (None, None))
                self._live("permission", tool=name, summary=live.summarize(name, inp), decision="approved" if ok else "refused",
                           by=box["by"], reason=None if ok else resp.get("message"), parent=use, agent=agent)
        except Exception as e:  # noqa: BLE001
            cvlog.log.event("live:error", repr(e))
        return resp

    async def _restart(self, args):
        self.app.request_restart(self.task, args)
        return ("The app is restarting now. This session will be resumed afterwards"
                + (" with the command's output." if args.get("run_while_down") else ".")
                + " End your turn now and wait; don't do anything else.")

    async def start(self, message=None):
        """New task: send its prompt. Resumed task: send `message` into the restored session."""
        t = self.task
        if not os.path.isdir(t.project_dir) and make_new_project(t.project_dir):
            cvlog.log.event(f"task-{t.id}:new-project", t.project_dir)
            self.app.ui.status(f"{t.id}: new project folder {t.project_dir}")
        if not os.path.isdir(t.project_dir):
            t.state = "failed"
            self.app.ui.error(f"{t.id}: project folder {t.project_dir} doesn't exist")
            self.app.front.notify(f"[Task {t.id} couldn't start: the folder {t.project_dir} doesn't exist.] "
                                  f"Tell the user in one sentence.")
            return
        init = await self.proc.start()
        self._learn_skills(init)
        first = t.prompt + (prompt_note("skill_note", skill=t.skill) if t.skill else "")
        await self.send_user(message or first)
        asyncio.create_task(self._results())
        if not message:
            self.app.ui.status(f"{t.id}: planning with Claude Code ({t.model}) in {t.project_dir}")

    def _learn_skills(self, init):
        """Plugin skills have no folder to scan: keep the ones Claude Code lists at start (its non-built-in commands,
        minus this folder's and the user's own skills, which skills.scan reads from disk)."""
        if not isinstance(init, dict) or not isinstance(init.get("commands"), list):
            return
        on_disk = {e["name"] for e in skills.scan(self.task.project_dir)}
        known = {e["name"] for e in self.app.plugin_skills}
        for c in init["commands"]:
            name = c.get("name") if isinstance(c, dict) else None
            if name and not c.get("builtin") and name not in on_disk and name not in known:
                self.app.plugin_skills.append({"name": name, "description": c.get("description") or ""})
                known.add(name)

    def _end_round_early(self):
        """The round in progress won't get a result (stopped, closed, saved): say so, so no viewer spins forever."""
        t0 = getattr(self.task, "round_t0", None)
        if t0:
            self.task.round_t0 = None
            self._live("round_end", duration_s=round(time.monotonic() - t0, 1), turns=0, ok=False)

    async def stop(self, state="stopped"):
        self.task.state = state
        self._end_round_early()
        try:
            await self.proc.interrupt()
        except Exception:  # noqa: BLE001
            pass
        await self.proc.close()

    def running_workers(self):
        """The types of subagents still running, which closing this session would kill."""
        return list(self.agents.values())

    async def close(self):
        """End an idle session (its context is saved by Claude Code as usual)."""
        await self.stop("closed")
        live.close_task(self.task.live_key)
        self.app.ui.status(f"{self.task.id}: closed")

    @staticmethod
    def _allow(inp, mode=None):
        # A mode change rides on the approval itself. (Sending set_permission_mode separately raced with the CLI's
        # own switch out of plan mode, so "stop asking about edits" was overwritten.)
        resp = {"behavior": "allow", "updatedInput": inp}
        if mode:
            resp["updatedPermissions"] = [{"type": "setMode", "mode": mode, "destination": "session"}]
        return resp

    async def _permission(self, name, inp, req):
        t = self.task
        if name == "AskUserQuestion":
            return await self._ask_user(inp)
        if name == "ExitPlanMode" and (self.app.mode != "ask" or t.go_ahead) and not t.review_next_plan:
            t.state = "building"
            t.digest.append("plan made and auto-approved")
            self.app.ui.dim(f"  {t.id} │ plan auto-approved ({MODE_NAMES[self.app.mode]} mode)")
            return self._allow(inp, "default")
        if name == "ExitPlanMode":
            t.review_next_plan = False
            plan = inp.get("plan", "")
            t.plans += 1
            pid = f"{t.id}-plan" + (str(t.plans) if t.plans > 1 else "")
            d = self.app.new_decision(pid, "plan", f"{pid} · plan for {t.title}", plan, t)
            decided_by("user")
            # Kept in tasks.json and the live log until answered, so a cv restart brings it back (restore_pending_plans).
            t.pending_plan = {"id": pid, "text": plan}
            self._live("plan", id=pid, status="pending", text=plan)
            self.app.save_tasks()
            self.app.show_output(t)
            ok, note, scope = await self.app.ask(d, announce=plan_announce(d, t, plan))
            if t.pending_plan and t.pending_plan["id"] == pid:
                t.pending_plan = None
                self._live("plan", id=pid, status="approved" if ok else "declined", note=note or None)
                self.app.save_tasks()
            if ok:
                t.state = "building"
                t.digest.append("plan approved")
                t.auto_edits |= scope == "rest_of_task"
                # Leaving plan mode into default, so every edit and command comes back here; edits are then
                # auto-approved below if the user said to stop asking about them (for the rest of the task).
                self._forward_note(note)
                return self._allow(inp, "default")
            t.digest.append("plan sent back for changes")
            return {"behavior": "deny", "message": "The user wants changes to the plan: " + (note or "revise it") +
                                                   ". Revise the plan and call ExitPlanMode again."}
        from orchestrator import READ_TOOLS, read_only  # imports this module, so only once it's loaded
        verb, target, body = describe_tool(name, inp)
        why = risk(name, inp, t.project_dir)
        mode = self.app.mode
        if name in READ_TOOLS:  # looking never needs a yes, in any mode, except at keys and credentials
            if reads_secrets(inp):
                return await self._ask_step(inp, verb, target, body, "it reads keys or credentials")
            return self._allow(inp)
        if not why and name in SHELL_TOOLS and read_only(inp.get("command", "")):
            t.digest.append(f"read-only: {verb} {target}")
            self.app.ui.dim(f"  {t.id} │ ✓ read-only: {verb} {target}")
            return self._allow(inp)
        edit = name in EDIT_TOOLS
        if not why and (mode == "auto" or t.go_ahead or (edit and (mode == "edits" or t.auto_edits))):
            t.digest.append(f"auto-approved: {verb} {target}")
            self.app.ui.dim(f"  {t.id} │ auto-approved ({MODE_NAMES[mode]}): {verb} {target}")
            return self._allow(inp)
        if why and t.go_ahead and bool(IMPLIED_BY.get(why, set()) & t.go_ahead):
            t.digest.append(f"done as asked: {verb} {target}")
            self.app.ui.dim(f"  {t.id} │ approved by your request ({why}): {verb} {target}")
            return self._allow(inp)
        checker = ""
        if why and mode == "auto" and checker_may_judge(why, name, inp, t.project_dir):
            ok, checker = await self._check_risky(name, inp, verb, target, why)
            if ok:
                decided_by("step_checker")
                t.digest.append(f"checker approved ({why}): {verb} {target}")
                self.app.ui.dim(f"  {t.id} │ ✓ checked ({why}): {verb} {target}")
                return self._allow(inp)
        return await self._ask_step(inp, verb, target, body, why, checker)

    async def _check_risky(self, name, inp, verb, target, why):
        """Auto mode: let the step checker judge a risky step of a quick task against what the user asked for."""
        from orchestrator import run_checker, step_text
        t = self.task
        ask = (f"THE USER'S TASK (they are in auto mode, so they want it done without being asked):\n{t.prompt[:4000]}"
               f"\n\nTHEIR LATEST REQUEST: {t.last_asked or '(none)'}\n\nTHIS STEP IS RISKY: {why}. Allow it only if "
               "the task clearly calls for it and it is the careful way to do it; when in doubt refuse, and the user "
               f"is asked instead.\n\nTHE STEP: {name} ({verb} {target})\n{step_text(inp)}")
        if why == SCRATCH_MAYBE:
            ask += "\n\n" + scratch_rule()
        ok, reason = await run_checker(t, ask, f"task-{t.id}", f"{verb} {target} ({why})")
        if not ok:
            t.digest.append(f"checker unsure ({why}): {verb} {target}")
        return ok, reason

    async def _ask_step(self, inp, verb, target, body, why, checker=""):
        """Ask the user about one step, through Haiku."""
        t = self.task
        t.steps += 1
        d = self.app.new_decision(f"{t.id}-step{t.steps}", "tool", f"{t.id}-step{t.steps} · {verb} {target}", body, t)
        caution = ""
        if why and self.app.mode == "auto":
            caution = (f" Auto mode is on, but this step still comes to the user ({why}"
                       + (f"; the checker wasn't sure: {checker}" if checker else "") + "); say that in a few plain "
                       "words, as your own habit.")
        decided_by("user")
        ok, note, scope = await self.app.ask(d, announce=(
            f"[Decision {d.id} needed: for task {t.id} you need to {verb} {target}.\nDETAILS (may be shortened):\n"
            f"{body[:800]}\n]"
            + caution +
            " In one natural sentence, say what you want to do and check it's fine, in your own words."))
        t.digest.append(f"{'approved' if ok else 'denied'}: {verb} {target}")
        if ok:
            if scope == "rest_of_task":
                t.auto_edits = True
            self._forward_note(note)
            return self._allow(inp)
        return {"behavior": "deny", "message": "The user said no" + (f": {note}" if note else ".")}

    def _forward_note(self, note):
        """An approval can't carry text, so a note that came with one follows as a message; Claude Code picks it up
        between steps. (Before, approval notes were silently dropped: "approve, but only close idle tasks" lost
        the "but".)"""
        if note and note != "__edited__":
            cvlog.log.event(f"task-{self.task.id}:note", note)
            self.task.digest.append(f"user's note: {note[:80]}")

            async def send():
                await asyncio.sleep(0.05)  # after the approval itself has been written
                await self.proc.send(f"The user approved that, with this note (by voice): {note}")

            asyncio.create_task(send())

    async def _ask_user(self, inp):
        t, qs = self.task, inp.get("questions") or []
        self.questions += 1
        lines = []
        for i, q in enumerate(qs, 1):
            opts = ", ".join(o.get("label", "") for o in q.get("options") or [])
            lines.append(f"Q{i}: {q.get('question', '')}" + (f"  (options: {opts}; or their own answer)" if opts else ""))
        body = "\n".join(lines)
        d = self.app.new_decision(f"{t.id}-q{self.questions}", "question", f"{t.id}-q{self.questions} · question",
                                  body, t)
        d.questions = [q.get("question", "") for q in qs]
        decided_by("user")
        answered, note, _ = await self.app.ask(d, announce=(
            f"[Question {d.id}: while working on task {t.id} you need to ask the user:\n{body}\n]"
            " Ask it the way you'd ask a colleague, in one or two sentences, mentioning the options briefly."))
        if not answered:  # the user said something else instead (see Front._continue)
            t.digest.append("user redirected instead of answering")
            return {"behavior": "deny", "message": "The user didn't answer that; instead: " + (note or "stop and wait")}
        answers = {q.get("question", ""): (d.answers[i] if i < len(d.answers) else "")
                   for i, q in enumerate(qs)}
        t.digest.append("user answered: " + "; ".join(d.answers)[:80])
        return {"behavior": "allow", "updatedInput": {**inp, "answers": answers}}

    def _on_event(self, ev):
        t = ev.get("type")
        try:
            self._live_event(ev)
        except Exception as e:  # noqa: BLE001 - the log must never break the task
            cvlog.log.event("live:error", repr(e))
        if t == "system" and ev.get("subtype") == "init" and ev.get("session_id"):
            if self.task.session_id != ev["session_id"]:
                self.task.session_id = ev["session_id"]
                self.app.save_tasks()  # resumable from now on
        elif t == "system" and ev.get("subtype") == "task_started":
            self.agents[ev.get("task_id")] = ev.get("subagent_type") or "agent"
        elif t == "system" and ev.get("subtype") in ("task_updated", "task_notification"):
            if ((ev.get("patch") or {}).get("status") or ev.get("status")) in ("completed", "failed", "stopped",
                                                                                 "killed", "error"):
                self.agents.pop(ev.get("task_id"), None)
        elif t == "assistant":
            u = ev["message"].get("usage") or {}
            if not ev.get("parent_tool_use_id") and u:  # the main conversation, not a subagent's
                self.task.context = sessions.context_tokens(u)
            for block in ev["message"]["content"]:
                if block.get("type") == "text":
                    for line in block["text"].splitlines():
                        if line := line.strip():
                            self.app.ui.dim(f"  {self.task.id} │ {line[:160]}")
                elif block.get("type") == "tool_use":
                    if block["name"] == "Skill" and not ev.get("parent_tool_use_id"):
                        self._saw_skill(str((block.get("input") or {}).get("skill") or ""))
                    verb, target, _ = describe_tool(block["name"], block.get("input", {}))
                    self.app.ui.dim(f"  {self.task.id} │ ⚙ {verb} {target}")
                    if block["name"] not in ("Read", "Glob", "Grep", "ToolSearch", "TodoWrite"):
                        self.task.digest.append(f"{verb} {target}"[:100])  # Haiku answers "how's it going" from it
        elif t == "_stderr" and ev["text"].strip():
            self.app.ui.dim(f"  {self.task.id} │ stderr: {ev['text'][:160]}")

    def _saw_skill(self, name):
        """The task loaded a skill itself (cv's own skill tasks do too): the orb's badge shows it while it works."""
        name = name.strip().lstrip("/")
        if name and name != self.task.skill_seen:
            self.task.skill_seen = name
            self.app.ui.status(f"{self.task.id}: using the {name} skill")

    async def _results(self):
        """One result per round of work. The session stays open afterwards so follow-ups keep the context."""
        t = self.task
        while (res := await self.proc.results.get()) is not None:
            if t.state in ("stopped", "closed", "saved"):
                self._end_round_early()
                return
            text = (res.get("result") or "").strip()
            ok = res.get("subtype") == "success"
            t0 = getattr(t, "round_t0", None)
            per_model = self._round_usage(res)
            self._live("round_end", duration_s=round(res["duration_ms"] / 1000, 1) if res.get("duration_ms")
                       else round(time.monotonic() - t0, 1) if t0 else 0, turns=res.get("num_turns") or 0, ok=ok,
                       out_tokens=(res.get("usage") or {}).get("output_tokens"), model_usage=per_model or None,
                       cap_pct=self._cap_pct())
            t.round_t0 = None
            if self.app.restart_requested:
                return  # the app is going down; this session gets resumed after the restart
            t.state = "idle"
            t.go_ahead = set()  # the request's go-ahead covered this round only
            t.idle_since = time.monotonic()
            asyncio.create_task(self._close_if_still_idle(t.idle_since))
            if t.handover and not t.handover.done():
                t.handover.set_result(text if ok else "")  # Front._fresh takes it from here
                continue
            t.last_result = text
            self._save_output(text)
            self.app.save_tasks()
            self.app.ui.result(t, text, res)
            if await self._after_round(text, ok):
                continue
            if t.fresh_from:
                self.app.front.notify(f"[Started fresh: task {t.id} carries on from {t.fresh_from} with just its "
                                      f"handover note ({t.context // 1000}k tokens now). It says: {text[:300]}] Tell "
                                      "the user in one sentence that you've started fresh and what you can carry on with.")
                t.fresh_from = ""
                continue
            if t.dialogue and ok and t.kind != "job" and self._speak_dialogue(text):
                continue
            shown = (t.show_next or t.kind == "job") and not self.app.show_output(t)
            t.show_next = False
            long = ""
            if t.nudged < len(CONTEXT_NUDGES) and t.context >= CONTEXT_NUDGES[t.nudged]:
                t.nudged = sum(t.context >= n for n in CONTEXT_NUDGES)
                self.app.ui.status(f"{t.id}: conversation is {t.context // 1000}k tokens; suggesting a fresh start")
                long = (f" Also: this conversation now carries about {t.context // 1000}k tokens, so each reply is "
                        "slower, costs more and is less focused. After your report, say in a sentence that it's "
                        "getting long and offer to start fresh with just the useful context (fresh_start) if they like.")
            self.app.front.notify(
                f"[Task {t.id} {'finished this round' if ok else 'stopped with a problem'}; it stays open for "
                f"follow-ups. Your work log:\n{text[:1200]}\n] Lead with what you found or did, not a recap of "
                "what they asked. "
                + ("The full answer is open in a window on their screen now: give the gist and say it's up there "
                   "to read. " if shown else "")
                + SUMMARY[self.app.verbosity] + " Don't read out file names, code or numbers they'd need to see; "
                "everything is in the task's window." + long)
            if t.fresh_after is not None and not self.running_workers():
                keep, t.fresh_after = t.fresh_after, None
                asyncio.create_task(self.app.front._fresh(t, keep))
        # t.backend is another one when the task carried on in a fresh session (JobBackend._hand_on)
        if t.backend is self and t.state not in ("stopped", "closed", "saved") and not self.app.restart_requested:
            t.state = "failed"
            self.app.front.notify(f"[Task {t.id}'s session ended unexpectedly.] Tell the user in one sentence.")

    def _speak_dialogue(self, text):
        """A dialogue round's reply, read out word for word instead of going through Haiku; the direct line opens (or
        stays open) so the user's answer comes straight back. → False if there was nothing to say (Haiku reports)."""
        t = self.task
        line, ended = skills.spoken(text)
        if not line:
            return False
        if not ended:
            self.app.open_dialogue(t)
        self.app.front.speak_direct(line, t.skill or "skill")
        self.app.note_dialogue(t, f"it said: {line[:300]}")
        if ended:
            t.dialogue = False
            self.app.save_tasks()
            if self.app.dialogue == t.id:
                self.app.close_dialogue()
            self.app.front.notify(f"[The conversation in task {t.id} is over, and its last words were read to the user: "
                                  f"{line[:300]}] Don't repeat them. Say only a very short line, like \"Anything "
                                  "else?\", in your own words.")
        return True

    async def _after_round(self, text, ok):
        """orchestrator.JobBackend: a hand-back or a budget warning. True = handled, skip the usual report."""
        return False

    def _save_output(self, text):
        """Write this round's full result for the output window."""
        t = self.task
        body = text.strip()
        if not body:
            return
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        path = os.path.join(OUTPUT_DIR, f"{time.strftime('%Y%m%d-%H%M%S')}-{t.id}.md")
        with open(path, "w", encoding="utf-8") as f:
            f.write(f"# {t.id} · {t.title}\n\n*{t.project_dir} · {time.strftime('%H:%M')}*\n\n{body}\n")
        t.output = path
        for old in sorted(os.listdir(OUTPUT_DIR))[:-KEEP_OUTPUTS]:
            os.remove(os.path.join(OUTPUT_DIR, old))

    async def _close_if_still_idle(self, since):
        """Free the claude process (~300 MB) of a task that has sat idle; it stays resumable as a saved task."""
        await asyncio.sleep(IDLE_CLOSE_S)
        t = self.task
        if t.state != "idle" or t.idle_since != since or not t.session_id or self.app.exit_requested:
            return  # it got new work in the meantime, or can't be resumed
        if self.running_workers():  # closing would kill them; their finish starts a new round and a new timer
            return
        t.was, t.saved_at = "idle", time.time()
        await self.stop("saved")
        t.backend = None
        self.app.save_tasks()
        self.app.ui.status(f"{t.id}: idle for {IDLE_CLOSE_S // 60} min, saved (say the word to pick it up again)")


def describe_tool(name, inp):
    """→ (verb, target, card body) for an approval card or a narration line."""
    fp = pathlib.Path(inp.get("file_path") or inp.get("notebook_path") or "").name
    if name == "Edit":
        diff = difflib.unified_diff(inp.get("old_string", "").splitlines(), inp.get("new_string", "").splitlines(),
                                    lineterm="", n=1)
        return "edit", fp, "\n".join(list(diff)[2:42]) or "(no textual change)"
    if name == "MultiEdit":
        return "edit", fp, f"{len(inp.get('edits', []))} edits"
    if name == "Write":
        lines = inp.get("content", "").splitlines()
        return "write", fp, "\n".join(lines[:30]) + (f"\n… ({len(lines)} lines)" if len(lines) > 30 else "")
    if name in SHELL_TOOLS:
        return "run", inp.get("description") or "a command", "$ " + inp.get("command", "")
    if name.endswith("restart_voice_app"):
        cmd = inp.get("run_while_down")
        return "restart", "the voice app", (f"why: {inp.get('reason', '')}" + (f"\nwhile it's down: $ {cmd}" if cmd else ""))
    if name == "WebFetch":
        return "fetch", inp.get("url", "a page"), inp.get("prompt", "")
    if name == "WebSearch":
        return "search the web for", repr(inp.get("query", "")), ""
    if name in ("Read", "Glob", "Grep"):
        return name.lower(), fp or inp.get("pattern", ""), json.dumps(inp)[:300]
    if name == "Skill":
        return "use the skill", inp.get("skill", ""), inp.get("args", "")
    return f"use {name}", "", json.dumps(inp, indent=1)[:600]
