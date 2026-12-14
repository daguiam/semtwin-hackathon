# SPDX-License-Identifier: CECILL-B
"""Python client for the SEM digital-twin server.

Operators drive the twin with the same controls, actions and read-outs as
the panel (SI units) and receive the scan lines as 16-bit data.

Main components:
    Client: authenticated connection to a server.
    Session: one operator session (controls, actions, clock, image, stream).
    TwinError: HTTP error with the server's detail.
    view8: 8-bit view of a 16-bit frame (crop, binning, contrast stretch).
    semtwin.mcp: MCP server for LLM agents (extra ``mcp``).
    semtwin.gym: Gymnasium environment (extra ``gym``).

Example:
    >>> from semtwin import Client
    >>> key = Client.register('http://127.0.0.1:8770', 'team1', 'alice', invite='...')
    >>> c = Client('http://127.0.0.1:8770', key)
    >>> s = c.start(c.challenges()[0]['id'])     # scored run (or c.session() for the sandbox)
    >>> s.set(mag=2000, dwell=1e-6)
    >>> s.wait(3.0)
    >>> img = s.image()            # (768, 1024) uint16
"""
import io
import json
import math
import struct
import time

import httpx
import numpy as np
from PIL import Image
from websockets.sync.client import connect

MAGIC = b'SEM1'


class TwinError(RuntimeError):
    """Server refused a request.

    Args:
        status (int): HTTP status code.
        detail: Server's error detail (the reason as text, or the instrument's reply for a refused control or action).
        code (str | None): Machine-readable error code, e.g. ``'rate_limited'``, ``'run_over'``, ``'instrument_refused'``.
        retry_after (float | None): Seconds to wait before retrying (429 and 503).
    """

    def __init__(self, status, detail, code=None, retry_after=None):
        super().__init__(f'{status}: {detail}')
        self.status, self.detail, self.code, self.retry_after = status, detail, code, retry_after

    @classmethod
    def of(cls, r):
        """Build the error from an httpx response."""
        try:
            body = r.json()
        except ValueError:
            body = None
        if not isinstance(body, dict):
            return cls(r.status_code, r.text[:200])
        detail = body if 'ok' in body else body.get('detail', body)
        try:
            retry = float(r.headers.get('retry-after', ''))
        except ValueError:
            retry = None
        return cls(r.status_code, detail, body.get('code'), retry)


class Registration(str):
    """An API key as returned by :meth:`Client.register`, with ``team_code`` (set when the call created the team)."""
    team_code = None


class Client:
    """Authenticated connection to a twin server.

    Args:
        url (str): Server base URL, e.g. ``'http://127.0.0.1:8770'``.
        key (str): Operator API key.
        timeout (float): Request timeout [s].

    Example:
        >>> c = Client('http://127.0.0.1:8770', key)
    """

    def __init__(self, url, key, timeout=120.0):
        self.url, self.key = url.rstrip('/'), key
        self.http = httpx.Client(base_url=self.url, headers={'X-API-Key': key}, timeout=timeout)

    def request(self, method, path, **kw):
        """Send a request; raise TwinError on HTTP errors.

        Returns:
            httpx.Response: The response.
        """
        r = self.http.request(method, path, **kw)
        if r.status_code >= 400:
            raise TwinError.of(r)
        return r

    @staticmethod
    def register(url, team, operator, invite=None, kind='agent', timeout=30.0, team_code=None):
        """Register an operator and get an API key (shown only once: store it safely).

        Args:
            url (str): Server base URL.
            team (str): Team name, ``[A-Za-z0-9_-]{1,32}``.
            operator (str): Operator name, unique within the team.
            invite (str | None): Invite code from the organisers (to register a new team).
            kind (str): ``'agent'`` or ``'human'``.
            timeout (float): Request timeout [s].
            team_code (str | None): The team's code, to join a team that is already registered.

        Returns:
            Registration: The API key (a ``str``). When this call created the team, ``.team_code`` holds the team
            code, shown only once: teammates need it to join. Otherwise ``.team_code`` is None.
        """
        body = {'team': team, 'operator': operator, 'kind': kind, **({'invite': invite} if invite else {}),
                **({'team_code': team_code} if team_code else {})}
        r = httpx.post(url.rstrip('/') + '/v1/register', json=body, timeout=timeout)
        if r.status_code >= 400:
            raise TwinError.of(r)
        out = Registration(r.json()['key'])
        out.team_code = r.json().get('team_code')
        return out

    @staticmethod
    def info(url, timeout=30.0):
        """Server description, no key needed: version, registration mode, limits, documentation links.

        Args:
            url (str): Server base URL.
            timeout (float): Request timeout [s].

        Returns:
            dict: ``{name, version, api, registration, sandbox, track, image, limits, docs}``.
        """
        r = httpx.get(url.rstrip('/') + '/v1/info', timeout=timeout)
        if r.status_code >= 400:
            raise TwinError.of(r)
        return r.json()

    def me(self):
        """Team, operator name and kind of this key."""
        return self.request('GET', '/v1/me').json()

    def challenges(self):
        """The challenge track with this operator's status per challenge.

        Returns:
            list: Entries ``{id, title, brief, specimen, budget, answer, clock, status, attempts_left, score, session}``.
            ``attempts_left`` (and ``budget['attempts']``) is None when the challenge has no limit on attempts.
        """
        return self.request('GET', '/v1/challenges').json()['challenges']

    def challenge(self, challenge):
        """Everything this operator may know about one challenge.

        Args:
            challenge (str): Challenge id.

        Returns:
            dict: The track entry plus ``answer_format`` (fields, units, tolerance, acceptance rule), ``scoring``
            (formula and parameters), ``locked`` (controls and actions that are disabled: in a scored challenge
            the automatic procedures ``autoFocus``, ``autoStig``, ``autoCB``, ... are among them unless the
            challenge allows them) and ``start`` (initial controls).
        """
        return self.request('GET', f'/v1/challenges/{challenge}').json()

    def feedback(self, challenge, rating, difficulty, comment=''):
        """Rate a challenge you have started (one rating per challenge; sending again replaces it).

        Args:
            challenge (str): Challenge id.
            rating (int): 1 (poor) to 5 (excellent).
            difficulty (int): 1 (easy) to 5 (hard).
            comment (str): Optional text, at most 2000 characters.

        Returns:
            dict: The stored feedback.
        """
        return self.request('POST', f'/v1/challenges/{challenge}/feedback',
                            json={'rating': rating, 'difficulty': difficulty, 'comment': comment}).json()

    def plays(self, limit=50):
        """The most recent runs of all operators, newest first."""
        return self.request('GET', '/v1/plays', params={'limit': limit}).json()['plays']

    def start(self, challenge):
        """Start (or resume) a scored challenge run.

        Args:
            challenge (str): Challenge id.

        Returns:
            Session: The run's session; ``session.challenge`` holds the challenge entry.
        """
        r = self.request('POST', f'/v1/challenges/{challenge}/start').json()
        return Session(self, r['id'], r['challenge']['clock'], r['challenge'])

    def sessions(self):
        """This operator's open sessions (sandbox and scored run).

        Returns:
            list: Session objects; ``session.challenge`` is the challenge id or None.
        """
        out = self.request('GET', '/v1/sessions').json()['sessions']
        return [Session(self, e['id'], e['clock'], e['challenge']) for e in out]

    def scores(self):
        """This operator's runs: challenge, status, attempts, score."""
        return self.request('GET', '/v1/scores/me').json()['runs']

    def leaderboard(self):
        """Best scores per challenge, per operator and per team."""
        return self.request('GET', '/v1/leaderboard').json()

    def session(self, specimen=None, seed=None):
        """Open an unscored sandbox session.

        Args:
            specimen (str | None): Specimen key (see the schema's ``specimen`` options).
            seed (int | None): Specimen seed, 1-999999.

        Returns:
            Session: The new session.
        """
        body = {k: v for k, v in (('specimen', specimen), ('seed', seed)) if v is not None}
        r = self.request('POST', '/v1/sessions', json=body).json()
        return Session(self, r['id'], r['clock'])

    def close(self):
        """Close the HTTP connection."""
        self.http.close()


def view8(img, stretch='auto', crop=None, max_size=None):
    """8-bit view of a 16-bit frame.

    Args:
        img (np.ndarray): (H, W) uint16 frame.
        stretch (str): ``'auto'`` maps the 0.5-99.5 percentiles to 0-255; ``'none'``
            keeps the raw scale (value / 257).
        crop (tuple | None): ``(x0, y0, width, height)`` [px], clipped to the frame.
        max_size (int | None): Largest output side [px]; larger crops are binned by an
            integer factor (block mean).

    Returns:
        tuple: (np.ndarray (h, w) uint8, int binning factor).

    Example:
        >>> v, k = view8(s.image(), crop=(256, 192, 512, 384), max_size=256)
    """
    a = np.asarray(img, dtype=np.float32)
    if crop is not None:
        x0, y0, w, h = (int(v) for v in crop)
        x0, y0 = min(max(x0, 0), a.shape[1] - 1), min(max(y0, 0), a.shape[0] - 1)
        a = a[y0:y0 + max(h, 1), x0:x0 + max(w, 1)]
    k = 1
    if max_size and max(a.shape) > max_size:
        k = math.ceil(max(a.shape) / max_size)
        h, w = a.shape[0] // k * k, a.shape[1] // k * k
        a = a[:h, :w].reshape(h // k, k, w // k, k).mean(axis=(1, 3))
    if stretch == 'auto':
        lo, hi = np.percentile(a, (0.5, 99.5))
        a = (a - lo) * (255.0 / max(hi - lo, 1.0))
    elif stretch == 'none':
        a = a / 257.0
    else:
        raise ValueError("stretch must be 'auto' or 'none'")
    return np.clip(np.rint(a), 0, 255).astype(np.uint8), k


class Session:
    """One operator session.

    Args:
        client (Client): Owning client.
        sid (str): Session id.
        clock (dict): ``{'mode': 'simulated' | 'realtime', 'scale': float}``.
        challenge (dict | str | None): Challenge entry (or id) for a scored run.
    """

    def __init__(self, client, sid, clock, challenge=None):
        self.client, self.id, self.clock, self.challenge = client, sid, clock, challenge
        self.base = f'/v1/sessions/{sid}'

    def schema(self):
        """Controls (key, kind, unit, SI range, value, label) and action names.

        Controls and actions that the challenge locks are missing (in a scored run, usually the automatic
        procedures such as ``autoFocus``).

        Returns:
            dict: ``{'controls': [...], 'actions': [...]}``.
        """
        return self.client.request('GET', self.base + '/schema').json()

    def get(self):
        """Current control values (SI).

        Returns:
            dict: key → value.
        """
        return self.client.request('GET', self.base + '/controls').json()

    def set(self, **values):
        """Set controls (SI); values are clamped to their range by the instrument.

        Args:
            **values: key=value, e.g. ``mag=2000, focus=11.2e-3``.

        Returns:
            dict: ``{'ok', 'applied': {key: value}, 'errors': {key: message}}``.
        """
        return self.client.request('POST', self.base + '/controls', json={'values': values}).json()

    def act(self, name):
        """Press a panel button / instrument action, e.g. ``'photo'``, ``'vent'``, ``'autoFocus'``.

        Only the actions of :meth:`schema` are accepted: a scored challenge locks the automatic procedures
        (``autoFocus``, ``autoStig``, ``autoCB``, ...) unless it allows them; the sandbox has them all.

        Returns:
            dict: ``{'ok': True}``.

        Raises:
            TwinError: 422 when the action is unknown, locked or refused by the instrument.
        """
        return self.client.request('POST', self.base + '/actions', json={'name': name}).json()

    def readouts(self):
        """Status panel, databar and section read-outs (SI).

        Returns:
            dict: Read-outs (vacuum, beam, mag, hfw, pixel, stage, touchAlarm, scan progress, panel texts, ...).
        """
        return self.client.request('GET', self.base + '/readouts').json()

    def state(self):
        """Read-outs and control values in one call.

        Returns:
            dict: ``{'readouts': {...}, 'controls': {...}}``.
        """
        return self.client.request('GET', self.base + '/state').json()

    def wait(self, seconds):
        """Let instrument time pass (simulated clock only), at most 60 s per call.

        Args:
            seconds (float): Simulated time [s].

        Returns:
            dict: ``{'ok', 't', 'frames', 'readouts', 'controls'}``; ``t`` is the instrument clock [s].
        """
        return self.client.request('POST', self.base + '/wait', json={'seconds': float(seconds)}).json()

    def acquire(self, margin=0.05):
        """Let one full frame be scanned with the current settings, then return the image.

        Waits ``frameTime + margin`` of instrument time: ``/wait`` on the simulated
        clock, a wall-clock sleep (divided by the clock scale) on the realtime clock.

        Args:
            margin (float): Extra time after the frame [s].

        Returns:
            tuple: (np.ndarray (768, 1024) uint16, dict read-outs after the wait).

        Example:
            >>> img, ro = s.acquire()
        """
        dt = min(self.readouts()['frameTime'] + margin, 60.0)
        if self.clock['mode'] == 'simulated':
            ro = self.wait(dt)['readouts']
        else:
            time.sleep(dt / self.clock.get('scale', 1.0))
            ro = self.readouts()
        return self.image(), ro

    def image(self):
        """Latest scanned image (every row as last scanned).

        Returns:
            np.ndarray: (768, 1024) uint16.
        """
        r = self.client.request('GET', self.base + '/image')
        return np.asarray(Image.open(io.BytesIO(r.content)), dtype=np.uint16)

    def stream(self, open_timeout=10):
        """Iterate over scan-line chunks as they are acquired.

        Yields:
            tuple: (header dict with frame, row0, col0, rows, width, t [s], bits, settings;
                np.ndarray of shape (rows, width), uint16). At a scan resolution below 1024 x 768 the header has
                ``step`` and the server sends one value for each step x step block: the array is expanded here
                (each value repeated over its block), so it always has the shape (rows, width).

        Example:
            >>> for hdr, rows in s.stream():
            ...     print(hdr['frame'], hdr['row0'], rows.mean())
        """
        url = self.client.url.replace('http', 'ws', 1) + self.base + '/stream'
        with connect(url, open_timeout=open_timeout, max_size=8 * 2 ** 20) as ws:
            ws.send(json.dumps({'key': self.client.key}))
            for msg in ws:
                if not isinstance(msg, bytes) or msg[:4] != MAGIC:
                    continue
                n = struct.unpack('<I', msg[4:8])[0]
                hdr = json.loads(msg[8:8 + n])
                step = hdr.get('step', 1)
                px = np.frombuffer(msg[8 + n:], '<u2').reshape(hdr['rows'] // step, hdr['width'] // step)
                if step > 1:
                    px = np.repeat(np.repeat(px, step, 0), step, 1)
                yield hdr, px

    def submit(self, **answer):
        """Submit an answer for a scored run (SI units).

        Args:
            **answer: ``x=, y=`` (locate: stage position [m] centring the target),
                ``value=`` (measure), nothing (align).

        Returns:
            dict: ``{correct, reason, score, attempts_left, status}``. ``attempts_left`` is None when the challenge
            has no limit on attempts: a wrong answer then leaves the run open (``status`` ``'open'``).
        """
        return self.client.request('POST', self.base + '/submit', json={'answer': answer}).json()

    def give_up(self):
        """End a scored run with zero score."""
        return self.client.request('POST', self.base + '/give-up').json()

    def close(self):
        """Close a sandbox session on the server."""
        self.client.request('DELETE', self.base)
