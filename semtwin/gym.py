# SPDX-License-Identifier: CECILL-B
"""Gymnasium environment for the SEM digital twin.

Wraps the REST client: each step applies relative control changes and at most
one instrument action, lets one frame be scanned, and observes the image and a
vector of read-outs. Scored challenge runs are one per operator and challenge,
so train in sandbox sessions (``challenge=None``) and evaluate on the challenge.

Main components:
    TwinEnv: the environment (``gymnasium.Env``).
    READOUTS: names of the read-out vector entries.

Example:
    >>> from semtwin.gym import TwinEnv
    >>> env = TwinEnv('http://127.0.0.1:8770', key, specimen='mems', seed=7)
    >>> obs, info = env.reset()
    >>> obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
"""
import gymnasium as gym
import numpy as np
from gymnasium import spaces

from . import Client, TwinError, view8

READOUTS = ('t', 'mag', 'hfw', 'pixel', 'focus', 'stageX', 'stageY', 'wd', 'stigX', 'stigY',
            'frameTime', 'touchAlarm', 'gunTransmission', 'probeCurrent')


class TwinEnv(gym.Env):
    """SEM twin as a Gymnasium environment.

    Action (``spaces.Dict``), continuous entries in [-1, 1]:
        focus: focus change, times ``focus_step`` [m].
        stig: (2,) stigmator change, times ``stig_step``.
        stage: (2,) stage move, times ``stage_step`` of the field of view (HFW).
        mag: magnification factor ``2 ** mag``.
        act: Discrete; 0 = none, i = the action ``self.actions[i - 1]``.
        submit: Discrete(2); 1 submits (locate: current stage position, align: nothing).

    Observation (``spaces.Dict``):
        image: (H, W) uint8 view of the frame (``obs_size``, auto contrast), or the
            binned 16-bit frame as uint16 when ``bits=16``.
        readouts: float64 vector, entries named in ``READOUTS`` (SI).

    Reward: the submit score / 1000 when a submission is accepted, minus
    ``step_cost`` per step. The episode terminates when the challenge run is over
    (solved, failed, given up, out of budget); sandbox episodes end by ``max_steps``.
    Constructing a challenge environment starts (or resumes) the scored run.

    Args:
        url (str): Server base URL.
        key (str): Operator API key.
        challenge (str | None): Challenge id for a scored run; None for the sandbox.
        specimen (str | None): Sandbox specimen key.
        seed (int | None): Sandbox specimen seed 1-999999; None picks one from the
            environment's random generator at each reset.
        obs_size (tuple): (H, W) of the observed image [px]; 1024 x 768 divided by an integer.
        bits (int): 8 or 16.
        focus_step (float): Focus change at action 1 [m].
        stig_step (float): Stigmator change at action 1.
        stage_step (float): Stage move at action 1, as a fraction of the HFW.
        start (dict | None): Control values (SI) set after each reset.
        max_steps (int): Steps per episode before truncation.
        step_cost (float): Reward subtracted per step.
        render_mode (str | None): ``'rgb_array'`` or None.
        timeout (float): HTTP timeout of the client [s]; raise it for a slow (CPU-rendering) server.

    Example:
        >>> env = TwinEnv(url, key, challenge='find-particle')
        >>> obs, info = env.reset()
        >>> info['challenge']['brief']
    """

    metadata = {'render_modes': ['rgb_array']}

    def __init__(self, url, key, challenge=None, specimen=None, seed=None, obs_size=(192, 256), bits=8,
                 focus_step=50e-6, stig_step=0.05, stage_step=0.25, start=None, max_steps=500, step_cost=0.0,
                 render_mode=None, timeout=120.0):
        if bits not in (8, 16):
            raise ValueError('bits must be 8 or 16')
        k = 768 // obs_size[0]
        if obs_size[0] * k != 768 or obs_size[1] * k != 1024:
            raise ValueError('obs_size must be (768, 1024) divided by an integer')
        self.client = Client(url, key, timeout=timeout)
        self.challenge, self.specimen, self.seed = challenge, specimen, seed
        self.obs_size, self.bits, self.bin = tuple(obs_size), bits, k
        self.focus_step, self.stig_step, self.stage_step = focus_step, stig_step, stage_step
        self.start, self.max_steps, self.step_cost = start or {}, max_steps, step_cost
        self.render_mode = render_mode
        self.session, self.schema, self.n, self.last = None, None, 0, None
        self.actions = self.probe_actions()
        box = lambda n: spaces.Box(-1.0, 1.0, (n,), np.float32)
        self.action_space = spaces.Dict({'focus': box(1), 'stig': box(2), 'stage': box(2), 'mag': box(1),
                                         'act': spaces.Discrete(len(self.actions) + 1),
                                         'submit': spaces.Discrete(2)})
        hi = 255 if bits == 8 else 65535
        self.observation_space = spaces.Dict({
            'image': spaces.Box(0, hi, self.obs_size, np.uint8 if bits == 8 else np.uint16),
            'readouts': spaces.Box(-np.inf, np.inf, (len(READOUTS),), np.float64)})

    def probe_actions(self):
        """Action names of the session type this environment opens (sandbox or challenge)."""
        if self.challenge is None:
            s = next((s for s in self.client.sessions() if s.challenge is None), None) or self.client.session()
            return tuple(s.schema()['actions'])
        return tuple(self.client.start(self.challenge).schema()['actions'])

    def open(self):
        """Open the episode's session: a fresh sandbox, or the challenge run."""
        if self.challenge is not None:
            return self.client.start(self.challenge)
        for s in self.client.sessions():
            if s.challenge is None:
                s.close()
        seed = self.seed if self.seed is not None else int(self.np_random.integers(1, 1000000))
        return self.client.session(self.specimen, seed)

    def observe(self, img, ro):
        """Observation dict from a frame and read-outs."""
        if self.bits == 8:
            im = view8(img, 'auto', None, max(self.obs_size))[0]
        else:
            k, (h, w) = self.bin, self.obs_size
            im = np.rint(img.reshape(h, k, w, k).mean(axis=(1, 3))).astype(np.uint16)
        st = ro['stage']
        flat = {**ro, 'stageX': st['x'], 'stageY': st['y'], 'wd': st['wd'],
                'stigX': self.values.get('stigX', 0.0), 'stigY': self.values.get('stigY', 0.0)}
        vec = np.array([float(flat.get(k) or 0.0) for k in READOUTS], np.float64)
        self.last = img
        return {'image': im, 'readouts': vec}

    def reset(self, seed=None, options=None):
        """Start an episode: open the session, apply ``start``, scan one frame.

        Returns:
            tuple: (observation, info with ``session``, ``challenge``, ``readouts``).
        """
        super().reset(seed=seed)
        self.session, self.n = self.open(), 0
        if self.start:
            self.session.set(**self.start)
        self.values = self.session.get()
        img, ro = self.session.acquire()
        info = {'session': self.session.id, 'challenge': self.session.challenge, 'readouts': ro}
        return self.observe(img, ro), info

    def step(self, action):
        """Apply one action, scan one frame, observe.

        Returns:
            tuple: (observation, reward, terminated, truncated, info). ``info`` holds the
            read-outs, the set result and, after a submission, the server's verdict.
        """
        s, v, info = self.session, self.values, {}
        reward, terminated = -self.step_cost, False
        try:
            hfw = s.readouts()['hfw']
            new = {'stageX': v['stageX'] + float(action['stage'][0]) * self.stage_step * hfw,
                   'stageY': v['stageY'] + float(action['stage'][1]) * self.stage_step * hfw,
                   'mag': v['mag'] * 2.0 ** float(action['mag'][0])}
            if 'focus' in v:
                new['focus'] = v['focus'] + float(action['focus'][0]) * self.focus_step
            if 'stigX' in v:
                new['stigX'] = v['stigX'] + float(action['stig'][0]) * self.stig_step
                new['stigY'] = v['stigY'] + float(action['stig'][1]) * self.stig_step
            info['set'] = self.refused(s.set, **new)
            if int(action['act']) > 0:
                info['act'] = self.refused(s.act, self.actions[int(action['act']) - 1])
            self.values = s.get()
            img, ro = s.acquire()
            if int(action['submit']) == 1 and self.challenge is not None:
                kind = s.challenge['answer']
                answer = {'x': self.values['stageX'], 'y': self.values['stageY']} if kind == 'locate' else {}
                if kind == 'measure':
                    raise TwinError(422, 'measure answers need a value: use env.unwrapped.submit(value=...)')
                r = info['submit'] = s.submit(**answer)
                reward += r['score'] / 1000.0 if r['correct'] else 0.0
                terminated = r['status'] != 'open'
        except TwinError as e:
            if self.challenge is None or e.status not in (404, 409):
                raise
            info['over'] = str(e.detail)
            return {'image': np.zeros_like(self.observation_space['image'].low),
                    'readouts': np.zeros(len(READOUTS))}, reward, True, False, info
        self.n += 1
        info['readouts'] = ro
        return self.observe(img, ro), reward, terminated, self.n >= self.max_steps, info

    @staticmethod
    def refused(fn, *a, **kw):
        """Call a write; an instrument refusal (HTTP 422) is returned as its result instead of raised."""
        try:
            return fn(*a, **kw)
        except TwinError as e:
            if e.status != 422:
                raise
            return e.detail if isinstance(e.detail, dict) else {'ok': False, 'error': e.detail}

    def submit(self, **answer):
        """Submit an answer directly (e.g. ``value=`` for measure challenges).

        Returns:
            dict: ``{correct, reason, score, attempts_left, status}`` (``attempts_left`` is None when the
            challenge has no limit on attempts).
        """
        return self.session.submit(**answer)

    def render(self):
        """RGB view of the last frame, (768, 1024, 3) uint8, for ``render_mode='rgb_array'``."""
        if self.render_mode != 'rgb_array' or self.last is None:
            return None
        return np.repeat(view8(self.last)[0][..., None], 3, axis=2)

    def close(self):
        """Close the sandbox session and the connection (challenge runs stay open)."""
        if self.session is not None and self.challenge is None:
            try:
                self.session.close()
            except TwinError:
                pass
        self.client.close()
