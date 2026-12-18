"""Which deletes in a POSIX shell command only touch scratch space: temp folders and Python caches.

agents.deletes asks this about every forced `rm`, `find -delete`, `find -exec rm` and Python delete in a command.
A target is judged by what the shell would make of it, as far as that can be known without running anything:

  OK    provably scratch, or a no-op (`rm -rf "$T"` with T unset deletes nothing): never asks
  SOFT  looks like scratch but can't be proven (a value made in a function or loop, a cd that might have failed):
        in auto mode the step checker judges it, not the user
  HARD  anything else: asks as before

Variables. A value is certain when the name is assigned once, as an unconditional top-level statement (at the start
or after `;`/newline, outside loops, functions, ifs, subshells, quotes and heredocs), before the delete, to plain
text or `$(mktemp ...)`. A name assigned anywhere else too, or several times, counts by all its values: `rm -rf "$d"`
is a no-op or one of them, so it is fine when they are all scratch. `$D/x` is only taken with D certain, since an
unset D makes it `/x`; with D from mktemp, `$D/*` never is (a failed mktemp leaves D empty, and that's `/*`).
`$TMPDIR` and `$HOME` come from the environment when the command doesn't set them.
"""

import fnmatch
import os
import re
import shlex

OK, SOFT, HARD = 0, 1, 2
CACHE_DIRS = ("__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache")
CACHE_FILES = ("*.pyc", "*.pyo")
ENV_REFS = ("TMPDIR", "HOME")
# set by bash itself (or changed by cd), so never "unset" and never taken from the command's text
BASH_SPECIAL = {"PWD", "OLDPWD", "HOME", "TMPDIR", "PATH", "IFS", "REPLY", "RANDOM", "LINENO", "SECONDS", "UID",
                "EUID", "PPID", "SHELL", "USER", "OPTARG", "OPTIND", "BASHPID", "HOSTNAME", "CDPATH"}

_SITE = re.compile(r"(?<![\w$./:-])([A-Za-z_]\w*)\+?=(?!=)")  # NAME= anywhere: over-counting only makes it stricter
_TOP = re.compile(r"(?:^|(?<=[;\n]))[ \t]*(?:export[ \t]+)?$")  # the text just before a top-level statement's NAME=
_VALUE = re.compile(r"\"?\$\(\s*mktemp\b[^()$`;&|<>\n\"]*\)\"?|\"[^\"`\\\n]*\"|'[^'\n]*'|[^\s;&|<>()`\"'\\]*")
_NESTED = re.compile(r"[{}()`]|<<|\\\n|\b(do|done|then|fi|if|elif|else|case|esac|while|until|for|function|select)\b")
_FOR = re.compile(r"\b(?:for|select)\s+([A-Za-z_]\w*)\s+in\b([^;\n]*)")
_FOR_BARE = re.compile(r"\b(?:for|select)\s+([A-Za-z_]\w*)\b(?!\s+in\b)")
_BIND = re.compile(r"\b(?:read|unset|local|declare|typeset|readonly|mapfile|readarray|getopts|let|printf\s+-v)\b"
                   r"([^;&|\n]*)|\$\{([A-Za-z_]\w*):?[=?]")
_NOVARS = re.compile(r"(?:^|[;&|\n({`]|\$\(|\b(?:then|do|else|exec|command|builtin))\s*(?:eval|source|\.)(?=\s)")
_REF = re.compile(r"\$(?:\{([A-Za-z_]\w*)\}|([A-Za-z_]\w*))")
_GLOB = re.compile(r"[*?\[]")
_CD = re.compile(r"(?<![\w./$-])(?:cd|pushd|popd)(?![\w./-])")


def cache_path(p):
    """A Python tool's cache folder (`x/__pycache__`), rebuilt on its own: deleting it is never a loss. The name must
    be the last part, with no trailing slash (which would follow a symlink), `..`, glob or variable."""
    return (".." not in p and not re.search(r"[*?\[$`]", p)
            and any(p == c or p.endswith("/" + c) for c in CACHE_DIRS))


def mktemp_path(args, env=None):
    """Where `mktemp ARGS` creates its file or folder (with its XXXX left in), as GNU mktemp decides; None if unclear."""
    env = os.environ if env is None else env
    try:
        tok = shlex.split(args)
    except ValueError:
        return None
    tmp = env.get("TMPDIR") or "/tmp"
    base, template, i = None, None, 0
    while i < len(tok):
        a = tok[i]
        short = re.fullmatch(r"-([dqut]*)p(.*)", a) if not a.startswith("--") else None  # -p DIR, -dp DIR, -pDIR
        if short and (short.group(2) or (i + 1 < len(tok) and not tok[i + 1].startswith("-"))):
            if short.group(2):
                base = short.group(2)
            else:
                base, i = tok[i + 1], i + 1
            base = os.path.expanduser(base) if base.startswith("~/") else base  # the shell expands ~ in its own word
            if "t" in short.group(1):
                base = base or tmp
        elif a == "--tmpdir" and i + 1 < len(tok) and not tok[i + 1].startswith("-"):
            base, i = tok[i + 1], i + 1
            base = os.path.expanduser(base) if base.startswith("~/") else base
        elif a.startswith("--tmpdir="):
            base = a.split("=", 1)[1] or tmp
        elif a in ("--tmpdir",) or re.fullmatch(r"-[dqu]*t[dqu]*", a):
            base = base or tmp
        elif not a.startswith("-"):
            template = a
        i += 1
    if template is None:
        return os.path.join(base or tmp, "tmp.XXXXXXXXXX")
    template = os.path.expanduser(template)
    if "/" in template:
        return template
    return os.path.join(base, template) if base else template  # no folder given: relative to the cwd


def scratch_glob(word, is_scratch):
    """True for a loop word like ~/tmp/rev.* whose every match is inside scratch space: an absolute (or ~/) path,
    no variables, braces or `..`, and no glob that could match `.` or `..` (one in a part starting with a dot, or a
    [set])."""
    w = word.strip("\"'")
    w = os.path.expanduser(w) if w.startswith("~/") and word[:1] not in "\"'" else w
    if not w.startswith("/") or re.search(r"[$`{\[]", w) or ".." in w:
        return False
    if any(_GLOB.search(part) and part.startswith(".") for part in w.split("/")):
        return False
    return is_scratch(w)


def _flatten(text):
    """text without its finished heredocs, simple `$(...)` substitutions and quoted strings."""
    p = re.sub(r"<<-?[ \t]*(['\"]?)(\w+)\1[^\n]*\n.*?\n[ \t]*\2[ \t]*(?=\n|$)", "", text, flags=re.S)
    p = re.sub(r"\$\([^()`]*\)", "", p)
    return re.sub(r"'[^']*'|\"(?:[^\"\\`]|\\.)*\"", "", p)


class Shell:
    """What a POSIX command's own text says about its variables and working folder."""

    def __init__(self, cmd, is_scratch, env=None):
        self.cmd, self.is_scratch = cmd, is_scratch
        self.env = os.environ if env is None else env
        self.sites = {}  # name → [(start, end, kind, text, top)]: kind "mktemp" | "text" | "unknown"
        self.unknown = set()  # names bound in ways that can't be read (read, local, for without in, ...)
        self.off = bool(_NOVARS.search(cmd))  # eval/source can set anything: no variable is known
        flat = _flatten(cmd)
        quotes_clear = not re.search(r"['\"]|<<", flat)  # every quote and heredoc closes: "inside quotes" is reliable
        for m in _SITE.finditer(cmd):
            if quotes_clear and re.search(r"['\"]", _flatten(cmd[:m.start(1)])):
                continue  # `echo "T=$T"`: text, not an assignment in this shell
            kind, text, end = self._value(m.end())
            top = bool(_TOP.search(cmd[:m.start(1)])) and self._plain_prefix(cmd[:m.start(1)])
            self.sites.setdefault(m.group(1), []).append((m.start(1), end, kind, text, top))
        for m in _FOR.finditer(cmd):
            words = m.group(2).split()
            if any(re.search(r"[$`*?\[{]", w) and not scratch_glob(w, is_scratch) for w in words):
                self.unknown.add(m.group(1))
            for w in words:
                self.sites.setdefault(m.group(1), []).append((m.start(), m.end(), "text", w.strip("\"'"), False))
        self.unknown |= {m.group(1) for m in _FOR_BARE.finditer(cmd)}
        for m in _BIND.finditer(cmd):
            self.unknown |= set(re.findall(r"[A-Za-z_]\w*", m.group(1))) if m.group(1) else {m.group(2)}

    @staticmethod
    def _plain_prefix(prefix):
        """Text before a statement that leaves it top-level and unconditional: nothing left open. Finished heredocs,
        `$(...)` substitutions and quoted strings are taken out first; any quote or `<<` still there is an open one."""
        p = _flatten(prefix)
        return not _NESTED.search(p) and '"' not in p and "'" not in p

    def _value(self, i):
        m = _VALUE.match(self.cmd, i)
        v, end = m.group(0), m.end()
        after = self.cmd[end:end + 1]
        if after and after not in " \t\n;&|)":
            return "unknown", None, end  # $(cmd), concatenation, ...
        mk = re.fullmatch(r"\"?\$\(\s*mktemp\b([^)]*)\)\"?", v)
        if mk:
            p = mktemp_path(mk.group(1), self.env)
            return ("mktemp", p, end) if p else ("unknown", None, end)
        if v[:1] == "'":
            return ("unknown", None, end) if "$" in v else ("text", v[1:-1], end)
        text = v[1:-1] if v[:1] == '"' else v
        if re.search(r"\$\(|\$\[|\$\{[^}]*[^\w}]|`|\$[^\w{]|\$$", text):
            return "unknown", None, end
        return "text", text, end

    # ---- values
    def certain(self, name, at, depth=0):
        """(value, from_mktemp) of a variable known for sure at offset `at`, else None."""
        if self.off or depth > 8 or name in self.unknown:
            return None
        sites = self.sites.get(name, [])
        if not sites:
            if name in ENV_REFS and self.env.get(name):
                return os.path.normpath(self.env[name]), False
            return None
        if len(sites) != 1:
            return None
        start, end, kind, text, top = sites[0]
        if not top or end > at or kind == "unknown":
            return None
        if kind == "mktemp":
            return text, True
        val, complete = self.expand(text, start, depth + 1)
        return (val, False) if complete else None

    def expand(self, text, at, depth=0):
        """text with ~/ and the certain variables put in → (text, complete)."""
        if text.startswith("~/") or text == "~":
            text = os.path.expanduser(text)
        complete = True

        def sub(m):
            nonlocal complete
            v = self.certain(m.group(1) or m.group(2), at, depth)
            if v is None or v[1]:  # a mktemp value only stands alone (see judge)
                complete = False
                return m.group(0)
            return v[0]
        out = _REF.sub(sub, text)
        return out, complete and "$" not in out  # $1, $@, $$ ... are never known

    # ---- targets
    def _literal(self, p, cwd, sure, recursive):
        if cache_path(p):
            return OK
        if not p.startswith("/"):
            if not cwd:
                return HARD
            if not self.is_scratch(os.path.join(cwd, p)):
                return HARD
            return OK if sure or not recursive else SOFT
        return OK if self.is_scratch(p) else HARD

    def _partial(self, p):
        """A path with unknown parts left in: SOFT when its known start is already inside scratch space."""
        head = p.split("$", 1)[0]
        return SOFT if head.startswith("/") and ".." not in p and not _GLOB.search(p) and self.is_scratch(head + "x") \
            else HARD

    def judge(self, t, at, cwd=None, sure=False, recursive=True):
        """OK / SOFT / HARD for one delete target (as shlex gives it) at offset `at`."""
        if t == "":
            return OK  # rm -rf "" deletes nothing
        if "$" not in t:
            return self._literal(os.path.expanduser(t) if t.startswith("~") else t, cwd, sure, recursive)
        m = re.fullmatch(r"\$(?:\{([A-Za-z_]\w*)\}|([A-Za-z_]\w*))(/.*)?", t, re.S)
        if not m:  # a variable inside the path (~/tmp/$X, case_$1): only its known start can be judged
            p, complete = self.expand(t, at)
            return self._literal(p, cwd, sure, recursive) if complete else self._partial(p)
        name, rest = m.group(1) or m.group(2), m.group(3) or ""
        v = self.certain(name, at)
        if v:
            val, from_mktemp = v
            if from_mktemp and _GLOB.search(rest):
                return HARD
            p, complete = self.expand(rest, at)
            return self._literal(val + p, cwd, sure, recursive) if complete else self._partial(val + p)
        # not certain here: a no-op if unset, else one of its values
        if self.off or name in self.unknown or name in BASH_SPECIAL or name in self.env or name not in self.sites:
            return HARD
        tail, tail_known = self.expand(rest, at)
        verdicts = []
        for start, _, kind, text, _ in self.sites[name]:
            if kind == "unknown":
                verdicts.append(SOFT)  # $(...) and the like: the checker reads it
                continue
            val, complete = (text, True) if kind == "mktemp" else self.expand(text, start)
            if not (complete and tail_known):
                verdicts.append(self._partial(val + tail))
            elif not val.startswith("/") or (kind == "mktemp" and _GLOB.search(tail)):
                verdicts.append(HARD)
            else:
                verdicts.append(OK if self.is_scratch(val + tail) else HARD)
        if HARD in verdicts:
            return HARD
        if rest:  # unset, it would be /rest: never provable, and with a glob (/*) never let through
            return HARD if _GLOB.search(rest) else SOFT
        return SOFT if SOFT in verdicts else OK

    def find_verdict(self, tok, i, at, cwd=None, sure=False):
        """For `find` at tok[i]: None when it deletes nothing, else OK / SOFT / HARD for what -delete or
        -exec rm reaches. A root that is a scratch folder itself is SOFT (find may take the folder too)."""
        rest = tok[i + 1:]
        act = next((k for k, t in enumerate(rest) if t == "-delete" or (
            t in ("-exec", "-execdir", "-ok", "-okdir") and k + 1 < len(rest) and rest[k + 1] == "rm")), None)
        if act is None:
            return None
        k = 0
        while k < act and not rest[k].startswith("-") and rest[k] not in ("(", "\\(", "!"):
            k += 1
        roots, expr = rest[:k] or ["."], rest[k:act]
        if _cache_expr(expr):
            return OK
        verdicts = []
        for r in roots:
            v = self.judge(r, at, cwd, sure)
            if v == HARD and "$" not in r and self.judge(r.rstrip("/") + "/x", at, cwd, sure) == OK:
                v = OK if spares_root(expr, r) else SOFT
            verdicts.append(v)
        return max(verdicts)

    def cd_target(self, tok, at):
        """The scratch folder a `cd` token list moves into, or None."""
        arg = tok[1] if len(tok) > 1 else "~"
        if arg == "-":
            return None
        p = arg if "$" not in arg else None
        if p is None:
            m = re.fullmatch(r"\$(?:\{([A-Za-z_]\w*)\}|([A-Za-z_]\w*))(/[^$]*)?", arg)
            v = m and self.certain(m.group(1) or m.group(2), at)
            if not v:
                return None
            p = v[0] + (m.group(3) or "")
        p = os.path.expanduser(p)
        if not p.startswith("/") or ".." in p:
            return None
        p = os.path.normpath(p)
        return p if self.is_scratch(p) or self.is_scratch(p + "/x") else None


_PY_CALL = re.compile(r"(shutil\.rmtree|os\.(?:remove|unlink|rmdir|removedirs))\(|\.(unlink|rmdir)\(")


def spares_root(expr, root):
    """True when a find expression can't match its starting folder itself: -mindepth 1 or more, or (with no -o, !,
    -not or parentheses to undo it) a -name / -iname pattern the folder's own name doesn't fit."""
    if "-mindepth" in expr:
        k = expr.index("-mindepth")
        if k + 1 < len(expr) and expr[k + 1].isdigit() and int(expr[k + 1]) >= 1:
            return True
    if any(t in ("-o", "-or", "!", "-not", "(", "\\(", ",") for t in expr):
        return False
    base = os.path.basename(os.path.normpath(os.path.expanduser(root)))
    for k, t in enumerate(expr[:-1]):
        if t == "-name" and not fnmatch.fnmatchcase(base, expr[k + 1]):
            return True
        if t == "-iname" and not fnmatch.fnmatchcase(base.lower(), expr[k + 1].lower()):
            return True
    return False


def script_deletes(cmd, is_scratch, env=None):
    """OK when every Python delete call in the command is on a scratch path: a literal one, or a folder made with
    tempfile.mkdtemp() (assigned once); else HARD. Python doesn't expand ~, so only absolute literals count."""
    env = os.environ if env is None else env
    found = False
    for m in _PY_CALL.finditer(cmd):
        found = True
        if m.group(2):  # Path('/tmp/x').unlink()
            pm = re.search(r"Path\(\s*r?(['\"])([^'\"\\]+)\1\s*\)$", cmd[:m.start()])
            if pm and pm.group(2).startswith("/") and is_scratch(pm.group(2)):
                continue
            return HARD
        rest = cmd[m.end():]
        lit = re.match(r"\s*r?(['\"])([^'\"\\]+)\1\s*[,)]", rest)
        if lit and lit.group(2).startswith("/") and is_scratch(lit.group(2)):
            continue
        if re.match(r"\s*tempfile\.mkdtemp\(\s*(?:prefix|suffix)?[^)d]*\)", rest) and _mkdtemp_ok("", env, is_scratch):
            continue
        var = re.match(r"\s*([A-Za-z_]\w*)\s*[,)]", rest)
        if var:
            name = var.group(1)
            made = re.findall(rf"(?<![\w.]){name}\s*=\s*tempfile\.mkdtemp\(([^)]*)\)", cmd)
            if len(made) == 1 and len(re.findall(rf"(?<![\w.]){name}\s*=(?!=)", cmd)) == 1 \
                    and _mkdtemp_ok(made[0], env, is_scratch):
                continue
        return HARD
    return OK if found else None


def _mkdtemp_ok(args, env, is_scratch):
    """tempfile.mkdtemp(args) makes its folder in scratch space: no dir=, or dir= a literal scratch path."""
    d = re.search(r"\bdir\s*=\s*r?(['\"])([^'\"]+)\1", args)
    if "dir" in args and not d:
        return False
    base = d.group(2) if d else (env.get("TMPDIR") or "/tmp")
    return base.startswith("/") and (is_scratch(base) or is_scratch(base.rstrip("/") + "/x"))


def cwd_trackable(cmd, cds):
    """Every cd/pushd/popd in the command is one of the top-level `cd` statements found (cds): only then is the
    working folder at a delete known to be one of theirs or the starting one."""
    return len(_CD.findall(cmd)) == cds


_FIND_VALUE = ("-type", "-name", "-iname", "-maxdepth", "-mindepth")
_FIND_PLAIN = ("-o", "-or", "-a", "-and", "-print")


def _cache_expr(expr):
    """find's tests before its delete action only ever match caches: just -name/-iname (all cache names), -type,
    depth limits and -o/-a, no `!`, parentheses or other tests, and the action's own and-group (after the last -o)
    has a cache -name. So `find . ! -name __pycache__ -delete` or `-name x -o -delete` never pass."""
    names, group_named, k = [], False, 0
    while k < len(expr):
        t = expr[k]
        if t in _FIND_VALUE and k + 1 < len(expr):
            if t in ("-name", "-iname"):
                names.append(expr[k + 1])
                group_named = True
            k += 2
        elif t in _FIND_PLAIN:
            if t in ("-o", "-or"):
                group_named = False
            k += 1
        else:
            return False
    return bool(names) and group_named and all(n in CACHE_DIRS or n in CACHE_FILES for n in names)
