# SPDX-License-Identifier: CECILL-B
"""MCP server that lets an LLM operate the SEM digital twin.

Runs on the participant's machine over stdio and talks to the twin server with
the operator's API key. The key and URL come from the environment, never from
tool arguments, so the model never sees the key.

Environment:
    SEMTWIN_URL: Server base URL, e.g. ``https://twin.example.org``.
    SEMTWIN_KEY: Operator API key.

Main components:
    server: the ``MCPServer`` with the tools list_challenges, start_challenge,
        start_sandbox, get_schema, set_controls, press, wait, readouts,
        acquire_image, submit, give_up.
    main: entry point (``semtwin-mcp`` or ``python -m semtwin.mcp``).

Example:
    Claude Desktop / Claude Code configuration::

        {"mcpServers": {"sem": {"command": "semtwin-mcp",
                                "env": {"SEMTWIN_URL": "https://twin.example.org",
                                        "SEMTWIN_KEY": "..."}}}}
"""
import functools
import io
import json
import os
import time
from typing import Annotated, Literal, Optional, Union

from mcp.server.mcpserver import Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from PIL import Image as PILImage
from pydantic import Field

from . import Client, TwinError, view8

INSTRUCTIONS = """\
You operate a simulated scanning electron microscope (SEM) on a remote server.
All values are SI: metres, seconds, volts, radians, amperes, coulombs.

Workflow: list_challenges -> start_challenge (scored, one run per challenge) or
start_sandbox (unscored practice) -> get_schema (controls with ranges, actions) ->
set_controls / press / wait / readouts -> acquire_image to look -> submit.

- The image is scanned line by line; acquire_image waits for one full frame with
  the current settings before returning it, so instrument time passes.
- On the simulated clock time passes only through wait and acquire_image; time,
  beam dose and number of writes count against the challenge budget and score.
- Image 1024x768 px, row 0 at the top, pixel size readouts.pixel [m], field of view
  readouts.hfw wide. Increasing stageX moves the image content right, increasing
  stageY moves it down: to centre a feature at pixel (u, v) of the full frame,
  change stageX by -(u-512)*pixel and stageY by -(v-384)*pixel (scale u, v by the
  binning and add the crop origin for cropped or binned images).
- Focus is the working distance the beam is focused at (control 'focus', in m).
  In a scored challenge the automatic procedures (autoFocus, autoStig, autoCB,
  autoContrast, autoBrightness, autoLens, autoStigCentre, autoSource) are locked
  unless the challenge says otherwise: they are then missing from get_schema's
  actions and press refuses them. Focus by hand: sweep focus around the stage
  working distance (readouts.stage.wd) and keep the sharpest image; reduced-area
  frames (controls 'reduced', 'rsize') cost little instrument time. Set contrast
  and brightness by hand as well. The sandbox has the automatic procedures.
- Keep the stage below the touch alarm (readouts.touchAlarm).
- locate answers: submit(x, y) with the stage position [m] that centres the
  target, with the target in view and sharp. align: submit(). measure: submit(value).
- A wrong answer leaves the run open unless the challenge limits the attempts:
  attempts_left is a number, or null when there is no limit. Every submission
  counts as an action, and a challenge may take points off for later attempts.
"""

server = MCPServer('semtwin', instructions=INSTRUCTIONS, log_level='WARNING')
state = {'client': None, 'session': None}


def twin_tool(fn):
    """Register a tool; server errors reach the model as tool errors."""
    @functools.wraps(fn)
    def wrapper(*a, **kw):
        try:
            return fn(*a, **kw)
        except TwinError as e:
            raise ToolError(f'server refused ({e.status}): {e.detail}') from None
    return server.tool()(wrapper)


def client():
    """The connection, opened on first use from SEMTWIN_URL and SEMTWIN_KEY."""
    if state['client'] is None:
        url, key = os.environ.get('SEMTWIN_URL', ''), os.environ.get('SEMTWIN_KEY', '')
        if not url.startswith(('http://', 'https://')) or not key:
            raise ToolError('set SEMTWIN_URL (http/https) and SEMTWIN_KEY in the MCP server environment')
        state['client'] = Client(url, key)
    return state['client']


def session():
    """The current session; raises when none is open."""
    if state['session'] is None:
        raise ToolError('no session: call start_challenge or start_sandbox first')
    return state['session']


@twin_tool
def list_challenges():
    """List the challenge track with this operator's status, budget and answer type per challenge.

    Challenges open in order: the next one becomes available when the previous one is over.
    """
    c = client()
    return {'me': c.me(), 'challenges': c.challenges()}


@twin_tool
def start_challenge(challenge_id: Annotated[str, Field(pattern=r'^[A-Za-z0-9_-]{1,32}$')]):
    """Start (or resume) the scored run of a challenge and make it the current session.

    Returns the challenge entry (brief, budget, answer type, clock).
    """
    s = client().start(challenge_id)
    state['session'] = s
    return {'session': s.id, 'challenge': s.challenge}


@twin_tool
def start_sandbox(specimen: Optional[Annotated[str, Field(pattern=r'^[A-Za-z0-9_]{1,32}$')]] = None,
                  seed: Optional[Annotated[int, Field(ge=1, le=999999)]] = None):
    """Open an unscored practice session (or reuse the open one) and make it the current session.

    Args:
        specimen: Specimen key (schema control 'specimen' lists them); a new session is opened when given.
        seed: Specimen seed 1-999999; a new session is opened when given.
    """
    c = client()
    old = next((s for s in c.sessions() if s.challenge is None), None)
    if old is not None and specimen is None and seed is None:
        state['session'] = old
    else:
        if old is not None:
            old.close()
        state['session'] = c.session(specimen, seed)
    return {'session': state['session'].id, 'clock': state['session'].clock}


@twin_tool
def get_schema():
    """Controls of the current session (key, kind, unit, SI range, current value, options) and action names."""
    return session().schema()


@twin_tool
def set_controls(values: Annotated[dict[str, Union[bool, int, float, str]], Field(min_length=1, max_length=32)]):
    """Set controls in SI units, e.g. {"mag": 2000, "focus": 0.0105, "stageX": 1.2e-4}.

    Values are clamped to their range; the result lists the applied values and errors.
    """
    return session().set(**values)


@twin_tool
def press(action: Annotated[str, Field(pattern=r'^[A-Za-z0-9_]{1,32}$')]):
    """Press an instrument button, e.g. photo, beamOn, pump, zeroStig (names in get_schema).

    The automatic procedures (autoFocus, autoCB, ...) are listed in the sandbox and in challenges that allow them.
    """
    return session().act(action)


@twin_tool
def wait(seconds: Annotated[float, Field(gt=0, le=60)]):
    """Let instrument time pass [s] (at most 60 per call) and return the read-outs."""
    s = session()
    if s.clock['mode'] == 'simulated':
        r = s.wait(seconds)
        return {'t': r['t'], 'readouts': r['readouts']}
    time.sleep(seconds / s.clock.get('scale', 1.0))
    return {'readouts': s.readouts()}


@twin_tool
def readouts():
    """Status read-outs (SI): vacuum, beam, mag, hfw, pixel, focus, stage, touch alarm, scan, panel texts."""
    return session().readouts()


@twin_tool
def acquire_image(new_frame: bool = True,
                  stretch: Literal['auto', 'none'] = 'auto',
                  x0: Annotated[int, Field(ge=0, le=1023)] = 0,
                  y0: Annotated[int, Field(ge=0, le=767)] = 0,
                  width: Annotated[int, Field(ge=8, le=1024)] = 1024,
                  height: Annotated[int, Field(ge=8, le=768)] = 768,
                  max_size: Annotated[int, Field(ge=64, le=1024)] = 1024):
    """Return the SEM image as an 8-bit PNG plus its scale.

    Args:
        new_frame: Wait for one full frame with the current settings first (costs instrument time).
        stretch: 'auto' maps the 0.5-99.5 percentiles to black-white; 'none' keeps the raw detector scale.
        x0, y0, width, height: Crop in pixels of the 1024x768 frame (origin top left).
        max_size: Largest side of the returned image [px]; larger crops are binned.
    """
    s = session()
    if new_frame:
        img, ro = s.acquire()
    else:
        img, ro = s.image(), s.readouts()
    v, k = view8(img, stretch, (x0, y0, width, height), max_size)
    buf = io.BytesIO()
    PILImage.fromarray(v).save(buf, format='PNG')
    info = {'t': ro.get('t'), 'frame': ro['scan']['frame'], 'shape': list(v.shape), 'binning': k,
            'crop': [x0, y0, width, height], 'pixel_m': ro['pixel'] * k, 'hfw_m': ro['hfw'],
            'stage': ro['stage'], 'mag': ro['mag'], 'focus': ro['focus']}
    return [Image(data=buf.getvalue(), format='png'), json.dumps(info)]


@twin_tool
def submit(x: Optional[float] = None, y: Optional[float] = None, value: Optional[float] = None):
    """Submit the answer of the current challenge run (SI).

    locate: x, y = stage position [m] that centres the target (target in view and sharp).
    align: no arguments. measure: value.
    """
    answer = {k: v for k, v in (('x', x), ('y', y), ('value', value)) if v is not None}
    r = session().submit(**answer)
    if r.get('status') != 'open':
        state['session'] = None
    return r


@twin_tool
def give_up():
    """End the current challenge run with zero score."""
    r = session().give_up()
    state['session'] = None
    return r


def main():
    """Run the MCP server on stdio."""
    server.run('stdio')


if __name__ == '__main__':
    main()
