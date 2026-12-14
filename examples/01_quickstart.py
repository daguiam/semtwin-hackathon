# SPDX-License-Identifier: CECILL-B
"""Quick start: drive the instrument in an unscored sandbox session and save an image.

What it shows: open a sandbox session, read the control schema, set controls (SI
units), press autofocus, let one frame be scanned with ``acquire`` (the simulated
clock only advances when you wait or acquire), save the 16-bit frame as an 8-bit
PNG with matplotlib, read the status read-outs, close the session.

Run (needs SEMTWIN_URL and SEMTWIN_KEY, see examples/README.md; needs matplotlib)::

    python examples/01_quickstart.py [--specimen mems] [--seed 7] [--out quickstart.png]

On a CPU-only server this takes a minute or two; on a GPU server a few seconds.
"""
import argparse
import os
import sys
import time

from semtwin import Client, TwinError, view8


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


def fresh_sandbox(c, **kw):
    """A new sandbox session; a sandbox left over from an earlier run is closed first (one per operator)."""
    for old in c.sessions():
        if old.challenge is None:
            old.close()
    return c.session(**kw)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--specimen', default='mems')
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--out', default='quickstart.png')
    a = ap.parse_args()
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    c = Patient(env('SEMTWIN_URL'), env('SEMTWIN_KEY'), timeout=600.0)   # slow servers: a call can take minutes
    s = None
    try:
        print('operator:', c.me())
        s = fresh_sandbox(c, specimen=a.specimen, seed=a.seed)
        print('session', s.id, 'clock', s.clock)

        schema = s.schema()
        print(f"{len(schema['controls'])} controls, {len(schema['actions'])} actions; a few controls:")
        for ctl in schema['controls']:
            if ctl['key'] in ('mag', 'focus', 'dwell', 'detector', 'stageX'):
                rng = f"{ctl.get('min')}..{ctl.get('max')}" if 'min' in ctl else ctl.get('options')
                print(f"  {ctl['key']:9s} = {ctl['value']!r:10} {ctl.get('unit', ''):3s} range {rng}")

        r = s.set(mag=800, dwell=1e-6, detector='etd')       # SI units; out-of-range values are clamped
        print('set ->', r['applied'], r['errors'] or '')
        # autoFocus drives the focus to the specimen surface (about 0.75 s). The sandbox has the automatic procedures;
        # a scored challenge locks them (unless it allows them): there you sweep `focus` by hand, see example 04.
        s.act('autoFocus')
        s.wait(1.0)                                          # 1 s of simulated instrument time
        img, ro = s.acquire()                                # one full fresh frame: (768, 1024) uint16
        print(f"frame {img.shape} {img.dtype}, values {img.min()}..{img.max()}")
        print(f"read-outs: t={ro['t']:.1f} s, mag {ro['mag']:.0f}x, field of view {ro['hfw'] * 1e6:.0f} um, "
              f"pixel {ro['pixel'] * 1e9:.0f} nm, focus {ro['focus'] * 1e3:.3f} mm, frame time {ro['frameTime']:.2f} s, "
              f"probe current {ro['probeCurrent'] * 1e12:.1f} pA, touch alarm {ro['touchAlarm']}")

        v, _ = view8(img)                                    # 8-bit view with contrast stretch
        plt.imsave(a.out, v, cmap='gray', vmin=0, vmax=255)
        print('saved', a.out)
    except TwinError as e:
        print(f'server refused: {e.status} {e.code}: {e.detail}')
        return 1
    finally:
        if s is not None:
            try:
                s.close()
            except TwinError:
                pass
        c.close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
