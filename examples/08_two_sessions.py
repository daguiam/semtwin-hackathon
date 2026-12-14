# SPDX-License-Identifier: CECILL-B
"""One sandbox and one scored run open at the same time: two independent instruments.

What it shows: each operator may keep several sessions open (the limits are in
``Client.info(url)['limits']``; the default is 2, of which at most 1 sandbox). The
script opens a sandbox and the run of the first challenge of the track, gives them
different magnification and stage positions, and reads both back: neither affects
the other. Nothing here lets instrument time pass, so the run's score is not
affected; the run stays open (a scored run cannot be closed, only finished) and the
next ``start`` of the same challenge resumes it. ``--give-up`` ends it with score 0.

Run (needs SEMTWIN_URL and SEMTWIN_KEY, see examples/README.md)::

    python examples/08_two_sessions.py [--give-up]
"""
import argparse
import os
import sys
import time

from semtwin import Client, TwinError


class Patient(Client):
    """Client that waits and retries when the server says 429 (rate limit) or 503 (busy)."""

    def request(self, method, path, **kw):
        for attempt in range(8):
            try:
                return super().request(method, path, **kw)
            except TwinError as e:
                if not (e.status == 503 or (e.status == 429 and e.retry_after)) or attempt == 7:
                    raise
                time.sleep(min(e.retry_after or 2.0, 60.0))


def env(name):
    value = os.environ.get(name)
    if not value:
        sys.exit(f'set {name} first (see examples/README.md)')
    return value


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--give-up', action='store_true', help='end the run with score 0 at the end')
    a = ap.parse_args()
    url = env('SEMTWIN_URL')
    lim = Client.info(url)['limits']
    print(f"limits: {lim['sessions_per_operator']} sessions per operator, {lim['sandboxes_per_operator']} sandbox")
    if lim['sessions_per_operator'] < 2:
        sys.exit('this server allows only one open session per operator: nothing to show')
    c = Patient(url, env('SEMTWIN_KEY'), timeout=600.0)
    sandbox = run = None
    try:
        for old in c.sessions():
            if old.challenge is None:
                old.close()
        first = c.challenges()[0]
        sandbox = c.session(specimen='mems', seed=7)
        run = c.start(first['id'])
        print('open sessions:', [(s.id[:6], s.challenge or 'sandbox') for s in c.sessions()])

        sandbox.set(mag=2000, stageX=100e-6)
        run.set(mag=150, stageX=-50e-6)
        for name, s in (('sandbox', sandbox), ('run', run)):
            ro = s.readouts()
            print(f"{name:8s} mag {ro['mag']:.0f}x, stage x {ro['stage']['x'] * 1e6:+.0f} um, instrument clock t = {ro['t']:.1f} s")
        assert sandbox.readouts()['mag'] == 2000 and run.readouts()['mag'] == 150

        try:
            c.session()                              # a second sandbox exceeds the limit
        except TwinError as e:
            print(f'a second sandbox is refused: {e.status} {e.code}')
    except TwinError as e:
        print(f'server refused: {e.status} {e.code}: {e.detail}')
        return 1
    finally:
        if sandbox is not None:
            try:
                sandbox.close()
            except TwinError:
                pass
        if run is not None and a.give_up:
            try:
                run.give_up()
            except TwinError:
                pass
        c.close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
