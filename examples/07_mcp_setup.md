# Drive the twin from an LLM agent with `semtwin-mcp`

`semtwin-mcp` is an [MCP](https://modelcontextprotocol.io) server that runs **on your
machine** (stdio) and talks to the twin with your API key. The URL and the key are read
from the environment of the MCP server process, so the model never sees the key.

Install the client with the MCP extra and register once (see `examples/README.md`):

```bash
pip install "semtwin[mcp] @ git+https://github.com/daguiam/semtwin-hackathon"
python examples/00_register.py --team my-team --operator my-agent --invite CODE
```

## Connect

**Claude Code**

```bash
claude mcp add sem --env SEMTWIN_URL=$SEMTWIN_URL --env SEMTWIN_KEY=$SEMTWIN_KEY -- semtwin-mcp
```

The key ends up in Claude Code's MCP configuration on your disk; keep that file private.

**Claude Desktop** (`claude_desktop_config.json`) or any client that reads an `mcpServers` map:

```json
{"mcpServers": {"sem": {"command": "semtwin-mcp",
                        "env": {"SEMTWIN_URL": "https://twin.example.org", "SEMTWIN_KEY": "<your key>"}}}}
```

If `semtwin-mcp` is not on the client's `PATH`, use the absolute path of the executable
(`which semtwin-mcp`) or `"command": "python", "args": ["-m", "semtwin.mcp"]` with the
interpreter that has the client installed.

**Any other MCP client**: start the process `semtwin-mcp` with `SEMTWIN_URL` and
`SEMTWIN_KEY` in its environment and speak MCP over its stdin and stdout.

## Tools

| Tool | What it does |
|---|---|
| `list_challenges` | the track with your status, budget and answer type per challenge |
| `start_challenge(challenge_id)` | starts or resumes the scored run; it becomes the current session |
| `start_sandbox(specimen?, seed?)` | unscored practice session |
| `get_schema` | controls (key, unit, range, value) and actions of the current session |
| `set_controls(values)` | e.g. `{"mag": 2000, "focus": 0.0105}` (SI units) |
| `press(action)` | e.g. `photo`, `beamOn`, `zeroStig`; in the sandbox also `autoFocus`, `autoCB` (a scored challenge locks the automatic procedures unless it allows them) |
| `wait(seconds)` | lets instrument time pass (simulated clock), returns the read-outs |
| `readouts` | status read-outs |
| `acquire_image(new_frame, stretch, x0, y0, width, height, max_size)` | an 8-bit PNG (crop and binning optional) plus its scale: pixel size, field of view, stage, magnification, focus |
| `submit(x?, y?, value?)` | the answer of the current run |
| `give_up` | ends the run with score 0 |

The full challenge description (answer format, scoring, locked actions) is not a tool: it
is `GET /v1/challenges/{id}`, see `the HTTP reference of the server (`/docs`)`. `list_challenges` and
`start_challenge` return the brief, budget and answer type.

## A system prompt for an operator agent

```text
You operate a simulated scanning electron microscope through the tools of the "sem" MCP
server. All values are SI (m, s, V, A, rad). Row 0 of an image is the top; the image is
1024 x 768 px and read-outs.pixel is the size of a pixel in metres.

Procedure
1. list_challenges, then start_challenge for the first one that is available. Read the
   brief and the budget. Instrument time passes only through wait and acquire_image, and
   the score decays with it: think as much as you like, but do not scan more than needed.
2. get_schema once. Locked controls and actions are missing from it. In a scored challenge
   the automatic procedures (autoFocus, autoStig, autoCB, ...) are normally locked.
3. Survey at low magnification first (mag 100-300). Use detector "bse" to find heavy
   elements (gold is bright). Use short dwell (3e-7..1e-6) for surveys.
4. To centre a feature at pixel (u, v) of the full frame, change the stage by
   (-(u - 512) * pixel, -(v - 384) * pixel) in stageX, stageY (crops and binning: scale
   u, v and add the crop origin first). Raise the magnification in steps and re-centre.
5. Focus before judging sharpness. If get_schema lists autoFocus, press it. Otherwise
   focus by hand: set reduced true (small, fast frames), sweep focus in steps around
   readouts.stage.wd, compare the sharpness of the images and keep the best; then set
   reduced false. For locate answers the target must be in the view, at least 15 px
   across and sharp when you submit.
6. Check readouts.touchAlarm after stage moves; it costs points.
7. Submit once you are sure. A wrong answer leaves the run open unless the challenge
   limits the attempts (attempts_left is then a number, otherwise null); every submission
   counts as an action and a challenge may take points off for each later attempt. If a
   tool says the run is over, stop.

Keep images small: use acquire_image with max_size 256-512 and crop to the region you
need. Never ask for the API key; you do not have it.
```

## Cost note: images

Every image the model looks at costs context tokens (roughly proportional to its pixels).
A full 1024 x 768 frame is expensive, and an agent that scans a frame after every small
change spends its budget quickly. Use `max_size` (256-512), crop with `x0, y0, width,
height`, scan reduced-area frames (`set_controls({"reduced": true})`) and call
`acquire_image(new_frame=false)` to look again at the frame already scanned. Instrument
time is a second budget: every `acquire_image` with `new_frame=true` waits one frame
time of simulated clock.
