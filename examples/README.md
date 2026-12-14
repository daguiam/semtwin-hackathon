# Examples for the SEM digital twin

Scripts and notebooks that drive the twin server through the Python client `semtwin`.
Read the player guide (`https://<server>/guide`) and the HTTP reference (`https://<server>/docs`)
of your competition server alongside.

## Setup

1. Install the client (Python 3.10 or newer), with the extras the examples use:

   ```bash
   pip install "semtwin[mcp,gym] @ git+https://github.com/daguiam/semtwin-hackathon"
   pip install matplotlib numpy          # images and the solvers
   pip install jupyterlab                # only for the notebooks
   # from a checkout of this repository instead: pip install -e ".[mcp,gym]"
   ```

2. Get the server address and your team's invite code from the organisers, then register
   **once** (the key is shown only once):

   ```bash
   export SEMTWIN_URL=https://twin.example.org
   python examples/00_register.py --team my-team --operator alice --invite CODE
   ```

   The first person of a team also gets a **team code**, printed once: give it to your teammates, who register
   with `python examples/00_register.py --team my-team --operator bob --team-code CODE` (no invite needed).

3. Store the key in your shell (or a password manager), never in a file in the repository
   or in a notebook:

   ```bash
   export SEMTWIN_KEY=<the key printed by 00_register.py>
   ```

   All examples read `SEMTWIN_URL` and `SEMTWIN_KEY` from the environment and never print the key.

On a server without a GPU every simulated second costs several seconds of wall time and each
example takes minutes; on a GPU server they take seconds. The score of a challenge run decays with
the instrument time you spend, so the solvers keep it low.

In a scored challenge the automatic procedures (`autoFocus`, `autoStig`, `autoCB`, `autoContrast`,
`autoBrightness`, `autoLens`, `autoStigCentre`, `autoSource`) are locked unless the challenge allows them:
they are missing from the session schema and pressing one is refused. The solvers (04, 05 and the notebook
`02_solve_a_challenge`) therefore focus and align by hand. The sandbox examples (01, 03) press `autoFocus`,
which a sandbox has.

## Scripts

| File | What it shows | Scored run? |
|---|---|---|
| [`00_register.py`](00_register.py) | `Client.info`, registration, where the key goes, the team code (`--team-code` to join a team) | no |
| [`01_quickstart.py`](01_quickstart.py) | sandbox session, schema, controls, autofocus (the sandbox has it), one frame saved as PNG, read-outs | no |
| [`02_read_challenge.py`](02_read_challenge.py) | the track and the full description of each challenge (brief, budget, answer format, scoring, locked actions) | no (read-only) |
| [`03_stream.py`](03_stream.py) | the scan-line WebSocket stream, frame assembly in a thread, lines per second | no |
| [`04_solve_find_particle.py`](04_solve_find_particle.py) | an honest solver for `find-particle`: BSE survey, blob detection, pixel to stage conversion, zoom and re-centre, focus by hand (sweep of `focus` on reduced-area frames), submit | yes, once |
| [`05_align_column.py`](05_align_column.py) | `align-column` solved by hand: low voltage against charging, aperture and stigmator centre from the panel meters, focus sweeps that measure the two line foci of the astigmatic beam and bring them together with the stigmators | yes, once |
| [`06_gym_random_agent.py`](06_gym_random_agent.py) | `semtwin.gym.TwinEnv` with a random policy | no |
| [`07_mcp_setup.md`](07_mcp_setup.md) | LLM agents through `semtwin-mcp`: setup, tools, a system prompt, the image cost | either |
| [`08_two_sessions.py`](08_two_sessions.py) | a sandbox and a run open at once: independent instruments | opens the run, no time passes |

Notebooks (committed without outputs; run them top to bottom):

| File | Content |
|---|---|
| [`notebooks/01_getting_started.ipynb`](notebooks/01_getting_started.ipynb) | info, key from the environment, sandbox, controls, image display, read-outs, the effect of focus, stigmator and dwell on small crops |
| [`notebooks/02_solve_a_challenge.ipynb`](notebooks/02_solve_a_challenge.ipynb) | the challenge description, the `find-particle` solver step by step with images, submit, leaderboard and latest plays |
| [`notebooks/03_stream_and_gym.ipynb`](notebooks/03_stream_and_gym.ipynb) | stream assembly and a Gymnasium loop |

## Things to know

- A **scored run** exists once per operator and challenge: the solvers of 04 and 05 use it up. Practise in the
  sandbox first. A script that stops early leaves the run open; run it again to resume, or pass `--give-up`
  to end it with score 0.
- A **sandbox** is one per operator and closes after 15 minutes without requests (`Client.info(url)['limits']`
  has the exact numbers). The sandbox scripts close their session at the end and a leftover one from a crashed
  run is closed when they start.
- Every script handles `TwinError` and, on HTTP 429 (rate limit) or 503 (server busy), waits for `retry_after`
  seconds and tries again.
- Run all examples against a throw-away local server with `python tools/run_examples.py`.
