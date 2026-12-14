# SPDX-License-Identifier: CECILL-B
"""A random policy in the Gymnasium environment (sandbox).

What it shows: ``semtwin.gym.TwinEnv`` (needs the ``gym`` extra: ``pip install
"semtwin[gym]"``), its dict action and observation spaces, and the loop
reset / step. Every step scans one frame, so instrument time passes; the random
policy changes the focus, stigmators, stage and magnification a little each time.
The sandbox is unscored, so rewards stay at 0 (a challenge environment pays
score / 1000 on an accepted submission).

Run (needs SEMTWIN_URL and SEMTWIN_KEY, see examples/README.md)::

    python examples/06_gym_random_agent.py [--steps 4]
"""
import argparse
import os
import sys
import time

from semtwin import TwinError
from semtwin.gym import READOUTS, TwinEnv


def env_var(name):
    value = os.environ.get(name)
    if not value:
        sys.exit(f'set {name} first (see examples/README.md)')
    return value


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--steps', type=int, default=4)
    a = ap.parse_args()
    env = None
    try:
        for attempt in range(5):
            try:
                # a coarse observation keeps the data small: 192 x 256 pixels, 8 bit, auto contrast
                env = TwinEnv(env_var('SEMTWIN_URL'), env_var('SEMTWIN_KEY'), specimen='mems', seed=7, obs_size=(192, 256),
                              max_steps=a.steps, start={'mag': 400, 'dwell': 1e-6})
                break
            except TwinError as e:
                if not (e.status == 503 or (e.status == 429 and e.retry_after)) or attempt == 4:
                    raise
                time.sleep(min(e.retry_after or 2, 60))
        print('actions available to env.step (act index 1..):', env.actions)
        obs, info = env.reset(seed=0)
        env.action_space.seed(0)
        print('reset: image', obs['image'].shape, obs['image'].dtype, '| readouts', obs['readouts'].shape, 'names', READOUTS[:4], '...')
        total = 0.0
        for i in range(a.steps):
            action = env.action_space.sample()
            action['submit'] = 0
            obs, reward, terminated, truncated, info = env.step(action)
            total += reward
            ro = info['readouts']
            print(f"step {i + 1}: reward {reward:.2f}, t = {ro['t']:.1f} s, mag {ro['mag']:.0f}x, image mean {obs['image'].mean():.0f}, "
                  f"terminated={terminated} truncated={truncated}")
            if terminated or truncated:
                break
        print(f'total reward {total:.2f}')
    except TwinError as e:
        print(f'server refused: {e.status} {e.code}: {e.detail}')
        return 1
    finally:
        if env is not None:
            env.close()         # closes the sandbox session
    return 0


if __name__ == '__main__':
    sys.exit(main())
