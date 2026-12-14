# AGENTS.md

This file is for AI coding assistants and agents (and for people) who use this repository to play the Virtual SEM.

## What this is

- `semtwin` is the Python client of a Virtual SEM server: a digital twin of a scanning electron microscope (SEM).
- The simulation runs on the server of the competition. This repository holds only the client and examples. It
  does not hold the simulator, the server or any challenge.
- The server keeps the sample, the seeds, the defect positions and the correct answers. A player can see only what a
  real operator sees: the image, the read-outs and the controls.

## Rules for an agent that plays

1. Get the server address and the key from the person. Read the key from the environment variable `SEMTWIN_KEY` and
   the address from `SEMTWIN_URL`. Never write the key into a file, a notebook, a commit, a log or a chat.
2. Read the player guide of the server first: `$SEMTWIN_URL/guide`. The HTTP reference is at `$SEMTWIN_URL/docs`.
3. Use SI units on every call: metres, seconds, volts, radians, amperes, coulombs.
4. Develop in a sandbox session (`Client.session()`): it has no score and no locks. Start a scored challenge only
   when the method works.
5. In a scored challenge, the automatic procedures (auto focus, auto stigmator, auto contrast and brightness, auto
   lens, auto source) are locked. Focus, correct the astigmatism and set the contrast by hand.
6. By default the server counts wall-clock time from the start of the run (`timing = "wall"`), minus the time it
   waits for the engine: thinking time counts. The microscope's own clock moves only when you acquire or `wait`
   (pump-down needs `wait`). The state reply gives `run.time_used`, `run.wall_used` and `run.sim_used`.
7. Each try uses a new seed: the sample changes after a restart. Do not reuse an answer from an earlier try.
8. Do not try to read the answers from the server, to get around a limit or a lock, or to overload the server. The
   server has rate limits; on HTTP 429 or 503, wait for `Retry-After` and try again.

## Map

| Path | What |
|---|---|
| `semtwin/__init__.py` | `Client` (register, info, challenges, challenge, start, session, scores, leaderboard, feedback) and `Session` (schema, get, set, act, readouts, state, wait, acquire, image, stream, submit, give_up, close). `TwinError` for refusals (`status`, `code`, `detail`). |
| `semtwin/gym.py` | `TwinEnv`, a Gymnasium environment for reinforcement learning. |
| `semtwin/mcp.py` | `semtwin-mcp`, an MCP server for a language-model agent. Its instructions describe the workflow in detail. |
| `examples/` | `00_register.py`, `01_quickstart.py`, `02_read_challenge.py`, `03_stream.py`, `04_solve_find_particle.py` and `05_align_column.py` (complete solvers without automatic procedures), `06_gym_random_agent.py`, `07_mcp_setup.md`, `08_two_sessions.py`, notebooks. |

## Workflow

1. `Client.register(url, team, operator, invite=None, team_code=None)` gives the key (a `str`; the team code is in
   `.team_code`), one time only. Make the client with `Client(url, str(key))`. Do not register again with the same
   team name after a failure: the name is taken.
2. `c = Client(url, key)`; `c.challenges()` lists the track; `c.challenge(id)` gives the brief, the budget, the answer
   format and the scoring formula.
3. `s = c.start(id)`, then `s.schema()` for the controls with their ranges and the actions that are available.
   A challenge usually starts pumped with the beam on; some (for example first light) start vented. Read the state
   first: `pump` and `beamOn` give 422 when they are not needed.
4. `s.set(...)`, `s.act(...)`, `s.wait(seconds)`, `img, ro = s.acquire()`.
5. `s.submit(x=..., y=...)` for a locate answer (the stage position that centres the target, with the target in view
   and sharp), `s.submit()` for an alignment, `s.submit(value=...)` for a measurement.

## Install

```bash
pip install "semtwin[mcp,gym] @ git+https://github.com/daguiam/semtwin-hackathon"
```
