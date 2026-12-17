# semtwin: play the Virtual SEM from Python

`semtwin` is the Python client of the **Virtual SEM**, a digital twin of a scanning electron microscope (SEM). With it,
your code, your machine-learning model or your AI agent operates a simulated SEM on a competition server: it sets the
controls, reads the images and submits answers to scored challenges.

This repository is for the players of the **[Microscopy Hackathon 3](https://kaliningroup.github.io/mic_hackathon_3/)**.

- Play in the browser: you need nothing from this repository. Open the address of your competition server.
- Play with code: install this package, then follow the steps below.

## What you can do

| Part | What it gives you |
|---|---|
| `semtwin.Client` | Register, list the challenges, start a run, set controls, read images and read-outs, submit an answer. |
| `semtwin.gym.TwinEnv` | A [Gymnasium](https://gymnasium.farama.org) environment, for reinforcement learning. |
| `semtwin-mcp` | An [MCP](https://modelcontextprotocol.io) server, so that an AI agent (for example a large language model) can operate the microscope. |
| `examples/` | Scripts and notebooks: register, a quick start, image streaming, two complete solvers, a random Gymnasium agent. |

The simulator shows what a real operator sees: the image, the status read-outs and the controls. The sample, the
seeds, the defect positions and the correct answers stay on the server.

## Install

You need Python 3.10 or later.

```bash
pip install "semtwin[mcp,gym] @ git+https://github.com/daguiam/semtwin-hackathon"
```

- `[gym]` adds the Gymnasium environment, and `[mcp]` adds the MCP server. Leave them out if you do not need them.
- The examples also use `matplotlib` and `numpy`: `pip install matplotlib numpy`. For the notebooks, also install
  `jupyterlab`.

From a copy of this repository: `pip install -e ".[mcp,gym]"`.

## 1. Register (one time)

Get the address of the server from the organisers. If your competition is invite only, also get an invite code. The
player guide of the server (`https://<server>/guide`) tells you if you need one.

```python
from semtwin import Client

reg = Client.register("https://<server>", team="my-team", operator="alice")
print("key:", reg)
print("team code:", reg.team_code)
```

- Add `invite="<invite>"` if the competition needs an invite code.
- The server shows the **key** one time only. Store it in a password manager or in an environment variable.
- The first person of a team also gets a **team code**, one time only. Teammates join with
  `Client.register(url, team="my-team", operator="bob", team_code="<team code>")`.

## 2. Play a challenge

```python
import os
from semtwin import Client

c = Client(os.environ["SEMTWIN_URL"], os.environ["SEMTWIN_KEY"])   # the key is a text; use str(key) if you have the object from register
for ch in c.challenges():
    print(ch["id"], ch["status"], ch["title"])

s = c.start("<challenge id>")
print(c.challenge("<challenge id>")["brief"])
s.set(mag=1000, dwell=1e-6)
image, readouts = s.acquire()
print(image.shape, readouts["pixel"])
result = s.submit(x=-200e-6, y=-400e-6)
print(result)
```

- Values are in SI units: metres, seconds, volts.
- In a challenge, the automatic procedures (auto focus, auto stigmator, auto contrast, ...) are locked. Your code must
  focus and correct the astigmatism itself.
- Each try of a challenge uses a new seed. After a restart, the sample is different, so you cannot use a remembered
  answer.
- The score falls with the time that you use. By default the server counts wall-clock time from the start of the
  run, so thinking time counts. The microscope's own clock moves only when you acquire images or `wait`: for
  example, the pump-down needs `wait`.
- A challenge usually starts pumped with the beam on. Read the state before you pump or switch the beam on.
- A sandbox session (`c.session()`) has no score and no locks. Use it to develop your method.

The full description of every call, field and error is on the server: `https://<server>/docs`.

## 3. Use the examples

```bash
export SEMTWIN_URL=https://<server>
export SEMTWIN_KEY=<your key>
python examples/01_quickstart.py
```

See `examples/README.md` for the list. AI agents and coding assistants: read `AGENTS.md` (also `llms.txt`).

## Feedback

Tell us what worked, what failed, and your tips for the Virtual SEM challenges. The form takes about two minutes, and
every question is optional: [Virtual SEM challenges: quick feedback](https://forms.cloud.microsoft/Pages/ResponsePage.aspx?id=IlVbNROZt0SWYNPjmtX2ep_fdefPhzRAnKivtbZ7MSdUNDdDSlRWQ0lOWkJFSk4yMUJOQ1cxQVpNOS4u)

## Rules and fair play

- One key for each person. Do not share your key.
- Do not try to read the answers from the server, attack it or overload it. The server has rate limits.
- Never commit your key. The `.gitignore` of this repository ignores `*.token` and `.env` files.

## About

The Virtual SEM simulator and its server are by Diogo Aguiam and Joana Santos (INL, International Iberian
Nanotechnology Laboratory). See `AUTHORS.md` and `NOTICE`. The licence is in `LICENSE`.
