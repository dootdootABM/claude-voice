"""Sound off: cv keeps listening and working but says nothing out loud (not the microphone mute).

Run: pytest test_sound.py
"""

import asyncio
import collections
import types

import pytest

import agents
import audio
import config
import engine


@pytest.mark.parametrize("text,want", [
    ("sound off", False), ("Sound off.", False), ("cv, sound off", False), ("hey CV, mute your voice", False),
    ("mute yourself please", False), ("turn the sound off", False), ("be quiet for a bit", False),
    ("stop talking out loud", False), ("voice off", False),
    ("sound on", True), ("Sound back on.", True), ("cv, unmute your voice", True), ("talk to me again", True),
    ("turn your voice back on please", True), ("speak out loud again", True)])
def test_sound_commands(text, want):
    assert engine.sound_command(text) is want


@pytest.mark.parametrize("text", [
    "the sound of the engine is off-putting", "my voice on this topic is weak", "I'd mute the audio channel in the model",
    "be quiet about the method for now and tell me the dataset", "stop", "mute", "", "turn off the lights"])
def test_ordinary_speech_is_not_a_sound_command(text):
    assert engine.sound_command(text) is None


def tts():
    t = object.__new__(audio.Tts)
    t.silenced, t.pronounce, t.generation, t.stopped = False, {}, 0, 0
    t.queue = asyncio.Queue()
    t.player = types.SimpleNamespace(stop=lambda: None)
    return t


def test_a_silenced_tts_says_nothing():
    t = tts()
    t.say("Hello there.", "af_bella")
    assert t.queue.qsize() == 1
    t.silenced = True
    t.say("Hello again.", "af_bella")
    assert t.queue.qsize() == 1


def app_with_tts(monkeypatch):
    monkeypatch.setattr(config, "_current", config.defaults())
    a = object.__new__(agents.App)
    status = []
    a.__dict__.update(tasks={}, decisions=collections.deque(), front_notes=[], dialogue=None, mode="ask",
                      ui=types.SimpleNamespace(status=status.append), tts=tts())
    return a, status


def test_set_sound_stops_speech_and_tells_haiku(monkeypatch):
    a, status = app_with_tts(monkeypatch)
    a.tts.say("One.", "af_bella")
    assert a.set_sound(False) is True
    assert a.sound_off and a.tts.queue.empty() and status[-1].startswith("sound off")  # what was queued is dropped
    assert a.set_sound(False) is False  # already off
    assert "sound off: the user can't hear you" in a.context_prefix()
    assert a.set_sound(True) is True and not a.sound_off and status[-1] == "sound on"
    assert "sound off" not in a.context_prefix()


def engine_for(a):
    e = object.__new__(engine.Engine)
    e.app = a
    e.ui = types.SimpleNamespace(you=lambda text: None)
    to_haiku = []

    async def say(text):
        to_haiku.append(text)

    a.front = types.SimpleNamespace(say=say)
    return e, to_haiku


def test_saying_sound_off_mid_dialogue_keeps_the_dialogue(monkeypatch):
    a, status = app_with_tts(monkeypatch)
    t = agents.Task("t3", {"title": "Ideate", "prompt": "p", "project_dir": "~", "skill": "proposal-ideate",
                           "dialogue": True})
    t.state = "idle"
    a.tasks["t3"], a.dialogue = t, "t3"
    e, to_haiku = engine_for(a)
    asyncio.run(e.user_said("cv, sound off"))
    assert a.sound_off and a.dialogue == "t3" and to_haiku == []  # no model turn, still in the conversation
    assert a.front_notes == ["[the user turned your sound off]"]
    asyncio.run(e.user_said("sound on"))
    assert not a.sound_off and to_haiku == [] and a.tts.queue.qsize() == 1  # "Sound's back on." is spoken


def test_haikus_tool_needs_the_users_words(monkeypatch):
    a, status = app_with_tts(monkeypatch)
    f = object.__new__(agents.Front)
    f.app, f.user_turns, f.last_user_text = a, 1, "I'll just read for a while"
    assert "Rejected" in asyncio.run(f._set_sound({"on": False, "user_quote": "be quiet"}))
    assert "Sound is off" in asyncio.run(f._set_sound({"on": False, "user_quote": "I'll just read for a while"}))
    assert a.sound_off
    assert "already off" in asyncio.run(f._set_sound({"on": False, "user_quote": "read for a while"}))
