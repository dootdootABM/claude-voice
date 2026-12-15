"""Skill activity in the orb window: which skill each task uses, the badge under the orb, the dialogue ring and who is
speaking.

Run: pytest test_skill_ui.py
"""

import collections
import types

import numpy as np

import agents
import audio
import orb
import tui
from theme import Theme

COLORS = Theme().colors


def app_with(*tasks, decisions=(), dialogue=None):
    a = object.__new__(agents.App)
    a.__dict__.update(tasks={t.id: t for t in tasks}, decisions=collections.deque(decisions), dialogue=dialogue,
                      front_notes=[], ui=types.SimpleNamespace(status=lambda m: None))
    return a


def task(tid, state="building", skill="", seen=""):
    t = agents.Task(tid, {"title": f"task {tid}", "prompt": "p", "project_dir": "~", "skill": skill})
    t.state, t.skill_seen = state, seen
    return t


# ---- which skill a task uses ------------------------------------------------------------------------------------
def test_a_skill_the_task_loads_itself_is_seen_once():
    t = task("t2")
    said = []
    b = object.__new__(agents.Backend)
    b.task, b.agents = t, {}
    b.app = types.SimpleNamespace(ui=types.SimpleNamespace(dim=lambda m: None, status=said.append))
    use = {"type": "assistant", "message": {"content": [
        {"type": "tool_use", "id": "u1", "name": "Skill", "input": {"skill": "wiki", "args": "capture"}}]}}
    b._on_event(use)
    b._on_event(use)
    assert t.skill_seen == "wiki" and said == ["t2: using the wiki skill"]
    assert "use the skill wiki" in t.digest
    sub = {"type": "assistant", "parent_tool_use_id": "x", "message": {"content": [
        {"type": "tool_use", "id": "u2", "name": "Skill", "input": {"skill": "pdf"}}]}}
    b._on_event(sub)  # a subagent's skill isn't the task's
    assert t.skill_seen == "wiki"


def test_skill_activity_lists_the_dialogue_then_waiting_then_working():
    talk = task("t3", state="idle", skill="proposal-ideate")
    check = task("t4", skill="proposal-check")
    wiki = task("t5", seen="wiki")
    done = task("t6", state="idle", skill="proposal-review")  # a one-off that finished its round
    plain = task("t7")  # no skill at all
    d = types.SimpleNamespace(id="t5-step1", task=wiki)
    a = app_with(talk, check, wiki, done, plain, decisions=[d], dialogue="t3")
    assert a.skill_activity() == [
        {"task": "t3", "skill": "proposal-ideate", "kind": "conversation"},
        {"task": "t4", "skill": "proposal-check", "kind": "working"},
        {"task": "t5", "skill": "wiki", "kind": "needs you"}]
    assert app_with(done, plain).skill_activity() == []


def test_dialogue_speech_is_tagged_with_the_skill():
    calls, lines = [], []
    f = object.__new__(agents.Front)
    f.app = types.SimpleNamespace(tts=types.SimpleNamespace(say=lambda s, v, who, **k: calls.append(who)),
                                  ui=types.SimpleNamespace(agent=lambda who, s: lines.append(who)))
    f.speak_direct("Hmm. Why that?", "proposal-ideate")
    assert calls == lines == ["skill:proposal-ideate", "skill:proposal-ideate"]


def test_tts_remembers_whose_clip_is_playing():
    tts = object.__new__(audio.Tts)
    tts.speaker, tts.on_play, played = "", None, []
    tts.player = types.SimpleNamespace(busy=True)
    tts.synthesizing, tts.queue = False, types.SimpleNamespace(empty=lambda: True)
    tts.on_play = played.append
    tts._handed("skill:proposal-ideate")
    assert tts.speaking_as == "skill:proposal-ideate" and played == ["skill:proposal-ideate"]
    tts._handed("haiku")
    assert tts.speaking_as == "haiku" and played == ["skill:proposal-ideate"]  # on_play is one-shot
    tts.player.busy = False
    assert tts.speaking_as == ""


# ---- the orb window ------------------------------------------------------------------------------------------------
def hexes(role):
    return {"accent": "#111111", "accent3": "#333333", "foreground": "#eeeeee", "dim": "#777777"}[role]


def test_badge_texts():
    assert tui.skill_badge([], hexes) is None
    talk = tui.skill_badge([{"task": "t3", "skill": "proposal-ideate", "kind": "conversation"}], hexes)
    assert talk.plain == '◉ talking with proposal-ideate · say "back to cv" to leave'
    both = tui.skill_badge([{"task": "t4", "skill": "proposal-check", "kind": "working"},
                            {"task": "t5", "skill": "wiki", "kind": "needs you"}], hexes)
    assert both.plain == "◆ proposal-check · working   ◆ wiki · needs you"
    twice = tui.skill_badge([{"task": "t4", "skill": "wiki", "kind": "working"},
                             {"task": "t5", "skill": "wiki", "kind": "working"}], hexes)
    assert twice.plain == "◆ wiki (t4) · working   ◆ wiki (t5) · working"


def test_the_ring_follows_the_dialogue_task():
    assert tui.dialogue_ring(None) is None
    t = task("t3", state="building", skill="proposal-ideate")
    a = app_with(t, dialogue="t3")
    assert tui.dialogue_ring(a) == "spin"
    t.state = "idle"
    assert tui.dialogue_ring(a) == "still"
    t.state = "closed"
    assert tui.dialogue_ring(a) is None and a.dialogue is None


def outside(cols, rows, radius):
    """Mask of cells farther from the centre than `radius` × the orb's room (measured as render_arrays does)."""
    room = min(cols * 2, rows * 4) / 2 * 0.92 / (1 + orb._MAX_SWELL + 0.08) * 0.78  # as with a ring
    return orb._cells(cols, rows, room)[0] > radius


def lit_outside(bits, cols, rows, radius):
    return int(((bits > 0) & outside(cols, rows, radius)).sum())


def test_the_ring_is_drawn_and_turns_only_while_the_skill_works():
    cols, rows = 60, 24
    ring = outside(cols, rows, 1.32)
    frame = lambda t, r: orb.render_arrays("listening", 0.0, t, cols, rows, COLORS, ring=r)[0]  # noqa: E731
    # (without a ring the orb itself is bigger, so compare well outside it)
    assert lit_outside(frame(1.0, "still"), cols, rows, 1.32) > lit_outside(frame(1.0, None), cols, rows, 1.32) + 20
    assert np.array_equal(frame(1.0, "still")[ring], frame(2.0, "still")[ring])  # the body breathes, the ring stays
    assert not np.array_equal(frame(1.0, "spin")[ring], frame(2.0, "spin")[ring])


def test_a_ring_replaces_the_working_dots():
    cols, rows = 60, 24
    with_dots, _ = orb.render_arrays("working", 0.0, 1.0, cols, rows, COLORS)
    with_ring, _ = orb.render_arrays("working", 0.0, 1.0, cols, rows, COLORS, ring="spin")
    assert lit_outside(with_ring, cols, rows, 1.32) > lit_outside(with_dots, cols, rows, 1.32)


def test_a_swelling_orb_stays_clear_of_the_ring():
    """At full swell the orb never reaches the ring, and the ring stays inside the frame, at any window size."""
    for cols, rows in [(40, 12), (64, 19), (120, 40)]:
        room = min(cols * 2, rows * 4) / 2 * 0.92 / (1 + orb._MAX_SWELL + 0.08) * 0.78
        cd = orb._cells(cols, rows, room)[0]
        for t in np.linspace(0, 6, 25):
            ring = (orb.render_arrays("listening", 0.0, t, cols, rows, COLORS, ring="still")[0] > 0) & (cd > 1.3)
            loud = orb.render_arrays("speaking", 1.0, t, cols, rows, COLORS, ring="still")[0] > 0
            assert ring.any() and cd[loud & ~ring & (cd < 1.62)].max() < cd[ring].min() - 0.03, (cols, rows, t)
        assert room * 1.65 + 1 < rows * 4 / 2  # the ring fits vertically
