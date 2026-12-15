"""Skills by voice: the catalog (skills.py), starting a skill task, and the direct line for dialogue skills.

Run: pytest test_skills.py
"""

import asyncio
import types

import pytest

import agents
import config
import engine
import skills


def skill(base, name, description, body="Do the thing."):
    d = base / ".claude" / "skills" / name
    d.mkdir(parents=True)
    (d / "SKILL.md").write_text(f"---\nname: {name}\ndescription: {description}\n---\n\n{body}\n", encoding="utf-8")
    return d


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A fake ~ with one user skill, and ~/thesis with project skills; default config."""
    h = tmp_path / "home"
    monkeypatch.setenv("HOME", str(h))
    monkeypatch.setenv("USERPROFILE", str(h))
    skills._cache.clear()
    skill(h, "wiki", "The user's knowledge base. Use it to capture notes.")
    thesis = h / "thesis"
    skill(thesis, "proposal-ideate", "Socratic development of a thesis idea. Use when the idea is vague.")
    skill(thesis, "proposal-check", "Low-level check of a proposal.")
    monkeypatch.setattr(config, "_current", config.defaults())
    return h


# ---- the catalog --------------------------------------------------------------------------------------------
def test_scan_reads_user_and_project_skills(home):
    names = [(e["name"], e["scope"]) for e in skills.scan(str(home / "thesis"))]
    assert names == [("proposal-check", "project"), ("proposal-ideate", "project"), ("wiki", "user")]
    assert [e["name"] for e in skills.scan()] == ["wiki"]
    assert skills.project_skills(str(home)) == []  # ~'s .claude/skills are the user's, not a project's


def test_a_project_skill_hides_a_user_skill_of_the_same_name(home):
    skill(home / "thesis", "wiki", "The thesis's own wiki.")
    found = skills.find("wiki", str(home / "thesis"))
    assert found["scope"] == "project" and found["description"] == "The thesis's own wiki."


def test_broken_or_missing_frontmatter_falls_back_to_the_folder_name(home):
    d = home / ".claude" / "skills" / "broken"
    d.mkdir(parents=True)
    (d / "SKILL.md").write_text("---\nname: [unclosed\n---\nbody", encoding="utf-8")
    plain = home / ".claude" / "skills" / "plain"
    plain.mkdir()
    (plain / "SKILL.md").write_text("Just text.", encoding="utf-8")
    (home / ".claude" / "skills" / "empty-folder").mkdir()
    names = {e["name"] for e in skills.scan()}
    assert {"broken", "plain", "wiki"} <= names and "empty-folder" not in names


def test_a_description_that_isnt_valid_yaml_is_still_read(home):
    d = home / ".claude" / "skills" / "notes"
    d.mkdir(parents=True)
    (d / "SKILL.md").write_text('---\nname: notes\ndescription: Ask what the wiki says ("Query: …"), or lint it.\n'
                                '  Args - capture | query.\n---\nbody', encoding="utf-8")
    assert skills.find("notes")["description"] == 'Ask what the wiki says ("Query: …"), or lint it. Args - capture | query.'


def test_find_ignores_case_and_a_leading_slash_and_knows_plugin_skills(home):
    assert skills.find("/Proposal-Ideate", str(home / "thesis"))["name"] == "proposal-ideate"
    assert skills.find("proposal-ideate", str(home)) is None  # not outside the thesis folder
    plugin = [{"name": "pdf", "description": "PDF things."}]
    assert skills.find("pdf", str(home), plugin)["scope"] == "plugin"


def test_short_takes_the_first_sentence():
    assert skills.short("Does X. Use when Y.") == "Does X."
    assert skills.short("a" * 200, limit=20) == "a" * 19 + "…"
    assert skills.short("") == ""


@pytest.mark.parametrize("text", ["back to cv", "Back to Claude Voice please", "cv, how much usage is left?",
                                  "hey cv", "OK CV what's running", "stop the conversation",
                                  "let's end this dialogue", "pause the conversation for a sec",
                                  "get me out of the conversation"])
def test_exit_phrases_leave_the_dialogue(text):
    assert skills.leaves_dialogue(text)


@pytest.mark.parametrize("text", ["enough, let's wrap it up", "I'd measure the drowsiness with a CV model",
                                  "the conversation in the car is what I study", "I want to stop overscoping",
                                  "my CV is attached to the proposal", ""])
def test_ordinary_answers_stay_in_the_dialogue(text):
    assert not skills.leaves_dialogue(text)


def test_spoken_strips_markdown_and_the_end_mark():
    text, ended = skills.spoken("## Seed\n**Done**: wrote `jepa.md`.\n- one\n- two\n```py\nx=1\n```\n[end-dialogue]")
    assert ended and "[end-dialogue]" not in text and "**" not in text and "`" not in text and "x=1" not in text
    assert "Done: wrote jepa.md." in text and "one" in text
    assert skills.spoken("Hmm. What would a skeptic say?") == ("Hmm. What would a skeptic say?", False)


# ---- starting a skill task ------------------------------------------------------------------------------------
def front(home, turn=1):
    f = object.__new__(agents.Front)
    f.user_turns, f.last_user_text, f._skills_nudged = turn, "use proposal ideate", -1
    f.app = object.__new__(agents.App)
    f.app.__dict__.update(tasks={}, decisions=[], plugin_skills=[], front_notes=[], dialogue=None,
                          ui=types.SimpleNamespace(status=lambda m: None, dim=lambda m: None),
                          save_tasks=lambda: None)
    return f


def test_an_unknown_skill_is_refused_with_the_names_there(home):
    f = front(home)
    err = f._check_skill({"skill": "proposal-write", "project_dir": str(home / "thesis")})
    assert "no skill called 'proposal-write'" in err and "proposal-ideate" in err and "wiki" in err


def test_a_skill_never_runs_as_a_job(home):
    f = front(home)
    err = f._check_skill({"skill": "proposal-check", "project_dir": str(home / "thesis"), "route": "job"})
    assert "quick task, never a job" in err


def test_the_exact_name_is_kept_and_the_config_can_force_a_dialogue(home):
    config.get().data["skills"]["dialogue"] = ["proposal-ideate"]
    config.get().data["skills"]["never_dialogue"] = ["proposal-check"]
    f = front(home)
    args = {"skill": "Proposal-Ideate", "project_dir": str(home / "thesis")}
    assert f._check_skill(args) is None and args == {**args, "skill": "proposal-ideate", "dialogue": True}
    args = {"skill": "proposal-check", "project_dir": str(home / "thesis"), "dialogue": True}
    assert f._check_skill(args) is None and args["dialogue"] is False


def test_a_folder_with_skills_is_offered_once_per_turn(home):
    f = front(home)
    args = {"project_dir": str(home / "thesis")}
    first = f._check_skill(dict(args))
    assert "proposal-ideate" in first and "Not created yet" in first
    assert f._check_skill(dict(args)) is None  # called again unchanged: goes through
    f.user_turns += 1
    assert f._check_skill({"project_dir": str(home)}) is None  # ~ has no project skills
    assert f._check_skill(dict(args), tid="t1") is None  # revising a draft: no nudge


def test_a_skill_task_skips_the_planning_round(home):
    b = object.__new__(agents.Backend)
    b.app = types.SimpleNamespace(mode="ask")
    b.task = types.SimpleNamespace(go_ahead=set(), skill="proposal-check")
    assert b._mode(plan=False, resume=False) == "default"
    assert b._mode(plan=True, resume=False) == "plan"  # "plan first" still plans
    b.task.skill = ""
    assert b._mode(plan=False, resume=False) == "plan"


def test_plugin_skills_are_learned_from_the_initialize_response(home):
    b = object.__new__(agents.Backend)
    b.app = types.SimpleNamespace(plugin_skills=[])
    b.task = types.SimpleNamespace(project_dir=str(home / "thesis"))
    b._learn_skills({"commands": [
        {"name": "compact", "description": "Summarise", "builtin": True},
        {"name": "pdf", "description": "PDF things."},
        {"name": "proposal-check", "description": "on disk already"},
        {"name": "wiki", "description": "on disk already"}]})
    b._learn_skills({"commands": [{"name": "pdf", "description": "again"}]})
    b._learn_skills(None)
    assert b.app.plugin_skills == [{"name": "pdf", "description": "PDF things."}]


# ---- the direct line --------------------------------------------------------------------------------------------
def task(tid="t3", state="idle", dialogue=True):
    t = agents.Task(tid, {"title": "Ideate", "prompt": "p", "project_dir": "~/thesis", "skill": "proposal-ideate",
                          "dialogue": dialogue})
    t.state = state
    return t


def dialogue_app(home, t):
    f = front(home)
    app = f.app
    app.front = f
    app.tasks[t.id] = t
    sent, said, notes = [], [], []

    async def send(msg):
        sent.append(msg)

    t.backend = types.SimpleNamespace(proc=types.SimpleNamespace(send=send), running_workers=lambda: [])
    app.tts = types.SimpleNamespace(say=lambda s, *a: said.append(s))
    app.ui.agent = lambda who, s: None
    f.notify = notes.append
    return app, sent, said, notes


def round_backend(app, t, results):
    b = object.__new__(agents.Backend)
    b.app, b.task = app, t
    b.proc = types.SimpleNamespace(results=asyncio.Queue())
    for r in results + [None]:
        b.proc.results.put_nowait(r)
    app.restart_requested = False
    app.ui.result = lambda *a: None
    app.show_output = lambda t: None
    t.backend = b
    b._live = lambda *a, **k: None
    b._round_usage = lambda res: {}
    b._cap_pct = lambda: None
    b._save_output = lambda text: None
    b._close_if_still_idle = lambda since: asyncio.sleep(0)
    return b


def test_a_dialogue_reply_is_read_out_word_for_word_and_opens_the_line(home):
    t = task(state="building")
    app, sent, said, notes = dialogue_app(home, t)
    b = round_backend(app, t, [{"subtype": "success", "result": "A 2024 paper does nearly that. What's left uncomfortable?"}])
    asyncio.run(b._results())
    assert said == ["A 2024 paper does nearly that.", "What's left uncomfortable?"]
    assert app.dialogue == "t3"
    assert all("session ended" in n for n in notes)  # no round report for Haiku (only the end of this fake session)
    assert any("it said: A 2024 paper" in n for n in app.front_notes)


def test_the_end_mark_closes_the_line_and_hands_back_to_haiku(home):
    t = task(state="building")
    app, sent, said, notes = dialogue_app(home, t)
    app.dialogue = "t3"
    b = round_backend(app, t, [{"subtype": "success", "result": "I wrote jepa-driver.md with your ideas.\n[end-dialogue]"}])
    asyncio.run(b._results())
    assert said == ["I wrote jepa-driver.md with your ideas."]
    assert app.dialogue is None and t.dialogue is False
    assert "conversation in task t3 is over" in notes[0]


def test_a_one_off_skill_still_reports_through_haiku(home):
    t = task(state="building", dialogue=False)
    app, sent, said, notes = dialogue_app(home, t)
    app.verbosity = "normal"
    b = round_backend(app, t, [{"subtype": "success", "result": "Three sections are missing."}])
    asyncio.run(b._results())
    assert said == [] and app.dialogue is None and "finished this round" in notes[0]


def engine_for(app):
    e = object.__new__(engine.Engine)
    e.app = app
    e.ui = types.SimpleNamespace(you=lambda text: None)
    to_haiku = []

    async def say(text):
        to_haiku.append(text)

    app.front.say = say
    return e, to_haiku


def test_speech_goes_straight_to_the_dialogue_task(home):
    t = task()
    app, sent, said, notes = dialogue_app(home, t)
    app.dialogue = "t3"
    e, to_haiku = engine_for(app)
    asyncio.run(e.user_said("Maybe the skeptic wants per-driver calibration"))
    assert to_haiku == [] and sent == ["The user says (by voice): Maybe the skeptic wants per-driver calibration"]
    assert t.state == "building" and any("the user: Maybe the skeptic" in n for n in app.front_notes)


def test_an_exit_phrase_goes_to_haiku_and_closes_the_line(home):
    t = task()
    app, sent, said, notes = dialogue_app(home, t)
    app.dialogue = "t3"
    e, to_haiku = engine_for(app)
    asyncio.run(e.user_said("back to cv, how much usage is left?"))
    assert sent == [] and to_haiku == ["back to cv, how much usage is left?"]
    assert app.dialogue is None and t.dialogue is False
    assert any("left the conversation with task t3" in n for n in app.front_notes)


def test_a_waiting_decision_goes_to_haiku_and_keeps_the_line(home):
    t = task()
    app, sent, said, notes = dialogue_app(home, t)
    app.dialogue = "t3"
    app.decisions.append(types.SimpleNamespace(id="t3-step1", task=t))
    e, to_haiku = engine_for(app)
    asyncio.run(e.user_said("yes, write it"))
    assert sent == [] and to_haiku == ["yes, write it"] and app.dialogue == "t3"


def test_a_closed_task_drops_the_line(home):
    t = task(state="closed")
    app, sent, said, notes = dialogue_app(home, t)
    app.dialogue = "t3"
    e, to_haiku = engine_for(app)
    asyncio.run(e.user_said("hello?"))
    assert to_haiku == ["hello?"] and app.dialogue is None


def test_continue_task_with_dialogue_goes_back_in(home):
    t = task(dialogue=False)
    app, sent, said, notes = dialogue_app(home, t)
    f = app.front
    f.last_user_text = "go back to the conversation"
    out = asyncio.run(f._continue({"task_id": "t3", "message": "carry on", "same_topic": True, "size": "small",
                                   "dialogue": True, "user_quote": "go back to the conversation"}))
    assert "Continuing" in out and app.dialogue == "t3" and t.dialogue is True
    assert config.prompt("dialogue_narration")[:40] in sent[0]  # its system prompt didn't have the dialogue rules


def test_continue_task_can_load_the_next_skill(home):
    t = task(dialogue=False)
    t.skill = "proposal-check"
    app, sent, said, notes = dialogue_app(home, t)
    f = app.front
    f.last_user_text = "now ideate on it"
    asyncio.run(f._continue({"task_id": "t3", "message": "ideate on it", "same_topic": True, "size": "small",
                             "skill": "proposal-ideate", "user_quote": "now ideate on it"}))
    assert t.skill == "proposal-ideate" and "loading the proposal-ideate skill" in sent[0]
    bad = asyncio.run(f._continue({"task_id": "t3", "message": "x", "same_topic": True, "size": "small",
                                   "skill": "nope", "user_quote": "now ideate on it"}))
    assert bad.startswith("Not sent: there's no skill called 'nope'")


def test_skill_and_dialogue_survive_a_save(home):
    t = task()
    back = agents.Task.from_dict(t.to_dict())
    assert back.skill == "proposal-ideate" and back.dialogue is True
