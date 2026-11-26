"""Record the README demo (docs/demo.gif): the orb UI and the live output window, headless, from test data
(test_tui.py's stand-in engine and testdata/live_job_usage.jsonl), so no mic, models or Claude are needed.

Run from sidecar/:
  uv run python -I ../scripts/record-demo.py "$PWD" /tmp/cv-demo
  for f in /tmp/cv-demo/*.svg; do rsvg-convert -w 880 -b '#282828' "$f" -o "${f%.svg}.png"; done
  ffmpeg -framerate 8 -i /tmp/cv-demo/%04d.png -vf "split[a][b];[a]palettegen=max_colors=128:stats_mode=diff[p];[b][p]paletteuse=dither=none:diff_mode=rectangle" -loop 0 ../docs/demo.gif
"""
import asyncio, collections, html, os, re, sys, tempfile, types
from pathlib import Path

os.environ["CLAUDE_VOICE_STATE_DIR"] = tempfile.mkdtemp()
SIDE = Path(sys.argv[1]); OUT = Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(SIDE))
import tui, live, live_view as lv
from test_tui import FakeEngine
tui.STATE_FILE = str(Path(os.environ["CLAUDE_VOICE_STATE_DIR"]) / "ui.json")
live.claim_window = live.release_window = lambda key: None
SIZE = (96, 28)


def terminal_dots(src):
    """Textual's SVG draws braille with whatever font is around (often tiny, spaced dots). Draw each dot as
    kitty and Windows Terminal do, filling the cell, and use a real monospace font."""
    src = src.replace("font-family: Fira Code, monospace", 'font-family: "JetBrainsMono Nerd Font", "JetBrains Mono", monospace')
    fills = dict(re.findall(r"\.(terminal-\d+-r\d+) \{ fill: (#[0-9a-fA-F]{6})", src))
    tops = {m[0]: float(m[1]) for m in re.findall(r'<clipPath id="([^"]+)">\s*<rect x="[^"]*" y="([^"]+)"', src)}
    BITS = [(0, 0, 0x01), (0, 1, 0x02), (0, 2, 0x04), (1, 0, 0x08), (1, 1, 0x10), (1, 2, 0x20), (0, 3, 0x40), (1, 3, 0x80)]
    CW, CH = 12.2, 24.4

    def dots(m):
        cls, x, clip, body = m.group(1), float(m.group(2)), m.group(3), html.unescape(m.group(4))
        if not any(0x2800 <= ord(c) <= 0x28FF for c in body):
            return m.group(0)
        fill, top, out = fills.get(cls, "#c5c8c6"), tops[clip], []
        for i, ch in enumerate(body):
            o = ord(ch) - 0x2800
            if not 0 <= o <= 0xFF:
                continue
            for dx, dy, bit in BITS:
                if o & bit:
                    cx, cy = x + i * CW + (dx + 0.5) * CW / 2, top + (dy + 0.5) * CH / 4
                    out.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="{CW * 0.19:.2f}" fill="{fill}"/>')
        return "".join(out)

    src = re.sub(r'<text class="([^"]+)" x="([^"]+)" y="[^"]+" textLength="[^"]+" clip-path="url\(#([^)]+)\)">([^<]*)</text>', dots, src)
    return src


n = 0

async def rec(app, pilot, seconds, fps=8):
    global n
    for _ in range(max(1, int(seconds * fps))):
        await pilot.pause(1 / fps)
        f = OUT / f"{n:04d}.svg"
        f.write_text(terminal_dots(app.export_screenshot()), encoding="utf-8"); n += 1

async def orb_part():
    app = tui.VoiceApp(tui.make_parser().parse_args([]))
    fake = app.engine = FakeEngine()
    ui = tui.TuiUi(app)
    app.title = 'cv'
    async with app.run_test(size=SIZE) as pilot:
        await pilot.pause(0.5)
        await rec(app, pilot, 1.5)
        fake.state = "talking"
        for i in range(10):
            fake.mic_level = 0.4 + 0.5 * ((i * 7) % 5) / 4
            await rec(app, pilot, 0.15)
        fake.mic_level = 0
        ui.you("add a shuffle key to the player and run the tests")
        fake.state = "thinking"; await rec(app, pilot, 1.5)
        ui.agent("haiku", "Sure, I'll start a task for that in the player project.")
        await pilot.press("t")
        fake.state = "speaking"
        for i in range(10):
            fake.out_level = 0.3 + 0.6 * ((i * 3) % 4) / 3
            await rec(app, pilot, 0.15)
        d = types.SimpleNamespace(kind="tool", title="t1-step2 · run the tests", body="$ pytest -q", task=None)
        fake.app.pending = d; fake.decisions.append(d); fake.state = "waiting"
        ui.card(d)
        await rec(app, pilot, 1.5)
        ui.you("yes, go ahead")
        fake.app.pending = None; fake.decisions.clear()
        task = types.SimpleNamespace(id="t1", title="Add shuffle key", active=True,
                                     digest=collections.deque(["running the tests"]))
        fake.tasks["t1"] = task
        ui.agent("work", "Running the tests.")
        fake.state = "working"; await rec(app, pilot, 1.8)
        fake.tasks.clear()
        await pilot.press("q"); await pilot.pause(0.2)

async def live_part():
    key = "t1-demo"
    p = Path(live.path_for(key)); p.parent.mkdir(parents=True, exist_ok=True)
    import json, time
    rows = [json.loads(l) for l in (SIDE / "testdata" / "live_job_usage.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    shift = time.time() - 25 - max(r.get("ts", 0) for r in rows)
    for r in rows:
        if "ts" in r: r["ts"] += shift
    p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    app = lv.LiveApp(key)
    app.title = 'cv · output window'
    async with app.run_test(size=SIZE) as pilot:
        await pilot.pause(0.8)
        await rec(app, pilot, 3.0)
        await pilot.press("a"); await rec(app, pilot, 2.5)
        await pilot.press("escape"); await pilot.pause(0.2)
        await pilot.press("c"); await rec(app, pilot, 2.5)
        await pilot.press("q")

asyncio.run(orb_part())
asyncio.run(live_part())
print(n, "frames")
