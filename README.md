# Claude Voice

A hands-free voice front end for Claude Code. You talk; Claude (Sonnet, at low effort) answers out loud and turns bigger
requests into Claude Code tasks that run in the background. Anything risky waits for your spoken (or typed) approval.

![Claude Voice: the orb UI taking a request and an approval, then the live output window of a job](docs/demo.gif)

```
 mic ──▶ VAD ──▶ Whisper ──▶ front agent (Sonnet) ──▶ tasks / jobs (Claude Code)
 speakers ◀── Kokoro TTS ◀──────────┘
```

- **Quick tasks** run as one Claude Code session in a project folder.
- **Jobs** handle multi-part work: an orchestrator plans (you approve the plan), then scout, builder and reviewer
  workers carry it out while a step checker vets their edits and commands.
- **Live output window**: each task gets a window that follows its work as it happens. Press `o` to open it.
  Select text with the mouse to copy it, or use the `⧉ copy` button on a code block. In it:
  - `a` lists every agent (orchestrator, each scout, builder and reviewer, the step checker) with its model and tokens;
    `Enter` opens one on its own, with its diffs in full.
  - `c` shows every file change the task made, grouped by file and labelled by the agent that made it.
  - The line above the footer shows tokens used, your 5-hour and weekly limits, and a job's usage cap. The orb window
    shows the limits too, and you can ask out loud how much usage is left. It counts tokens only, never money.
- **Maths**: answers can use LaTeX. In kitty, display maths is drawn as a formula image (needs LaTeX with `dvipng`,
  or matplotlib); otherwise it is shown as Unicode text. `+` / `-` in a window resize it.
- Only your claude.ai subscription is used. API keys and other providers are removed from every `claude` process.

## Requirements

- [uv](https://docs.astral.sh/uv/), Python 3.12+, and the [`claude` CLI](https://docs.anthropic.com/en/docs/claude-code) logged in
- A microphone and speakers or headphones
- Linux: [kitty](https://sw.kovidgoyal.net/kitty/). Windows: [Windows Terminal](https://aka.ms/terminal)
- Optional: an NVIDIA GPU (the CUDA libraries come from pip, so no CUDA toolkit is needed). Without one, cv runs on the CPU, more slowly.

## Install

### Linux

```sh
git clone https://github.com/dootdootABM/claude-voice.git ~/src/claude-voice
cd ~/src/claude-voice/sidecar
uv sync --extra gpu     # or: uv sync --extra cpu
../scripts/get-models   # or: ../scripts/get-models --cpu
mkdir -p ~/.local/bin && ln -sf ~/src/claude-voice/scripts/cv ~/.local/bin/cv
```

The last line lets you type `cv` in any terminal. If `~/.local/bin` isn't on your PATH yet, add
`export PATH="$HOME/.local/bin:$PATH"` to your `~/.bashrc` (or your shell's rc file) and open a new terminal.

### Windows

```bat
git clone https://github.com/dootdootABM/claude-voice.git
cd claude-voice\sidecar
uv sync --extra gpu     &rem or: uv sync --extra cpu
..\scripts\get-models.cmd
..\scripts\install-cv.cmd
```

On Windows, `get-models.cmd` also downloads the Whisper models (about 2 GB), so the first launch starts straight away.
`install-cv.cmd` lets you type `cv` in any terminal. Open a new terminal after running it.

## Usage

```sh
cv                  # orb UI
cv --plain          # plain text UI
cv --help           # all options
cv --list-voices
```

**Orb UI keys:** `space` mute the mic · `s` sound off/on · `t` transcript · `i` type · `Esc` stop talking · `o` output window · `q` quit ·
`a`/`r`/`e`/`m` approve, reject, edit or change the model of a pending decision.

**Sound off** (`s`, `/sound` in `--plain`, or say "sound off" / "mute your voice"): cv keeps listening and working
but says nothing out loud; replies show on screen and the transcript opens. Say "sound on" (or press `s`) to hear it
again. Saying it works in the middle of a conversation with a skill, without leaving it.

**Approval modes**, as in Claude Code. `Shift+Tab` cycles them (`/approval` in `--plain`), or just ask by voice.
The mode you pick is kept across restarts.

| Mode | What runs without asking |
|---|---|
| ask (default) | Reading, searching and read-only commands. New tasks, plans, edits and other commands ask. |
| accept edits | Also file edits, and quick tasks skip the plan. Other commands still ask. |
| auto | Everything. A checker approves risky steps that clearly fit the request (packages, services, stopping processes, files outside the project, deletes inside it). `sudo`, `git push` or history rewrites, deletes outside the project, disk/power commands, publishing, restarting cv, and job plans always ask. |

Deleting scratch files never counts as risky: anything under `/tmp` or your own `$TMPDIR` (Claude Code's scratchpad
lives there), and Python cache folders such as `__pycache__`. That covers `rm`, `find -delete`, `find -exec rm` and
Python deletes, through the command's own variables (`D=$(mktemp -d); …; rm -rf "$D"`) and `cd`s. A delete that looks
like scratch but can't be proven (a path made in a shell function, say) goes to the step checker in auto mode.

**Skills:** cv knows your Claude Code skills: your own (`~/.claude/skills`), a project's (`<project>/.claude/skills`)
and plugin skills. Name one ("in thesis, run proposal-check") or ask for what it does, and it starts straight away as
a quick task, without a planning round. Edits and commands still ask as usual. Follow-ups on the same work can load
the next skill and keep the context ("now review it"). Skills don't run in jobs.

Conversational skills (Socratic, interviews, brainstorming) open a **direct line**: what you say goes straight to the
skill and its replies are read out word for word, with no summary in between. Say "back to cv" (or "cv, …", "stop the
conversation") to talk to the assistant again, and "go back to the conversation" to return. Approvals and questions
still come through the assistant. In the orb window, a line under the orb names every skill in use (working, or
waiting for you), a dashed ring circles the orb while you're in a conversation (turning while the skill works), and
the status line says whose voice you're hearing, so you can follow along with the sound off. The assistant decides which skills are conversations; `skills.dialogue` and
`skills.never_dialogue` in the config override it.

**Push to talk:** set `input.mode: push_to_talk` in the config, then hold `v`. For a global hotkey, bind
`cv ptt down` / `cv ptt up` (or `cv ptt toggle`) in your hotkey tool.

## Configuration

Settings are in one file, created on first run from `config.example.yaml`, which documents every key:

- Linux: `~/.config/claude-voice/config.yaml`
- Windows: `%APPDATA%\claude-voice\config.yaml`

Set your name, project folders, voice, models and prompts there. Command-line flags override the file.

## Privacy

Each session logs its full conversation to the state folder (`~/.local/state/claude-voice/logs`, or
`%LOCALAPPDATA%\claude-voice\logs` on Windows). The newest 15 are kept. Audio is saved only with `CV_LOG_AUDIO=1`.

## Limitations

- English only.
- Only NVIDIA GPUs are used for acceleration.
- On Windows, risky-command detection is pattern-based and can miss obfuscated commands. Review plans and approvals yourself.

## Development

```sh
cd sidecar
uv sync --extra cpu --group dev
uv run --no-sync pytest -q
```

## License

MIT, see [LICENSE](LICENSE).
