# SPDX-License-Identifier: CECILL-B
"""Solve the public example challenge ``find-particle`` honestly, without the answer.

What it shows: a complete scored run driven by image processing only.
  1. Read the challenge (brief, budget) and open the run.
  2. Focus by hand. In a scored challenge the automatic procedures (autoFocus,
     autoStig, autoCB, ...) are locked unless the challenge says otherwise: they
     are missing from the session schema's ``actions`` and pressing one is
     refused. So the script sweeps the ``focus`` control around the stage
     working distance (a read-out), scores the sharpness of small reduced-area
     frames (a twentieth of the time of a full frame) and takes the vertex of a
     parabola through the best three: coarse at the survey magnification, fine
     on the particle at the end.
  3. Survey the die at low magnification with the BSE detector, in three
     overlapping rows of frames (the stage range comes from the schema). Gold
     has a high atomic number, so it is bright in backscattered-electron
     contrast. Contrast and brightness stay at their start values: the BSE image
     already uses the range of the detector, with only the gold saturated.
  4. Segment bright compact blobs (numpy only), convert each blob's pixel
     position to a stage position with the ``pixel`` read-out
     (PARTICIPANTS.md section 3), and keep those that are a few micrometres
     across, as the brief says. A challenge builds its specimen without the
     incidental dust and debris of the standalone simulator, so few candidates
     are left; the size filter stays because nothing in the brief promises that.
  5. Visit the candidates at 400x, measure the blob, keep the first one that is
     4-9 um across; then raise the magnification in steps (1000x, 2000x),
     re-centring on the blob each time.
  6. Fine focus, check that the particle is at least 15 px across and has a
     sharp edge, and submit the stage position that centres it.

The score decays with the instrument time (the simulated clock only advances
when you wait or acquire), so the script keeps frames and waits to a minimum:
about 11 simulated seconds in total, of which about 1.5 s for the two focus
sweeps. On a GPU server it takes under a minute; on a CPU-only server several
minutes.

Run (needs SEMTWIN_URL and SEMTWIN_KEY, see examples/README.md; numpy and the
semtwin client; the run can be done once per operator)::

    python examples/04_solve_find_particle.py [--give-up]

A run that does not end in a correct submission stays open and is resumed next
time (the example challenge has no limit on attempts; where a challenge sets
one, the run fails when they are used up); ``--give-up`` ends it with score 0
instead.
"""
import argparse
import math
import os
import sys
import time
from collections import deque

import numpy as np

from semtwin import Client, TwinError

CHALLENGE = 'find-particle'
FULL_SCALE = 65535.0
SURVEY = dict(mag=100, dwell=1e-6, detector='bse')   # 1.27 mm wide field of view, 1.2 um per pixel
ZOOMS = (400, 1000, 2000)                            # verification, then two re-centring steps
SIZE_UM = (4.0, 9.0)                                 # "a few micrometres"


class Patient(Client):
    """Client that waits and retries when the server says 429 (rate limit) or 503 (busy)."""

    def request(self, method, path, **kw):
        for attempt in range(8):
            try:
                return super().request(method, path, **kw)
            except TwinError as e:
                if not (e.status == 503 or (e.status == 429 and e.retry_after)) or attempt == 7:
                    raise
                wait = min(e.retry_after or 2.0, 60.0)
                print(f'  server says {e.code}; retrying in {wait:.0f} s')
                time.sleep(wait)


def env(name):
    value = os.environ.get(name)
    if not value:
        sys.exit(f'set {name} first (see examples/README.md)')
    return value


# ---- image processing (numpy only) -------------------------------------------------------------------------

def box_blur(a, r):
    """Mean over a (2r+1) x (2r+1) window (edge-padded)."""
    k = 2 * r + 1
    p = np.pad(np.asarray(a, np.float64), r, mode='edge')
    c = np.pad(p.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def components(mask, seed=None, window=None):
    """4-connected components of a boolean mask as (n_pixels, centre x, centre y, width, height) tuples.

    With ``seed=(y, x)`` only the component containing that pixel is returned (a flood fill).
    """
    h, w = mask.shape
    seen = np.zeros_like(mask)
    starts = [seed] if seed is not None else zip(*np.nonzero(mask))
    out = []
    for y0, x0 in starts:
        if seen[y0, x0] or not mask[y0, x0]:
            continue
        q, pix = deque([(y0, x0)]), []
        seen[y0, x0] = True
        while q:
            y, x = q.popleft()
            pix.append((y, x))
            for yy, xx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if 0 <= yy < h and 0 <= xx < w and mask[yy, xx] and not seen[yy, xx]:
                    seen[yy, xx] = True
                    q.append((yy, xx))
        p = np.array(pix)
        out.append((len(p), p[:, 1].mean(), p[:, 0].mean(), np.ptp(p[:, 1]) + 1, np.ptp(p[:, 0]) + 1))
    return out


def survey_candidates(img, pixel):
    """Compact bright blobs of a survey frame that are a few micrometres across.

    Returns:
        list: (diameter [m], x px, y px) per candidate.
    """
    g = box_blur(img, 1)
    bg = np.median(g)
    found = components(g > bg + 0.6 * (FULL_SCALE - bg))
    out = []
    for n, cx, cy, w, h in found:
        d = 2 * math.sqrt(n / math.pi) * pixel
        compact = n / (w * h) >= 0.5 and max(w, h) <= 1.8 * min(w, h)
        inside = 5 <= cx < img.shape[1] - 5 and 5 <= cy < img.shape[0] - 5
        if compact and inside and 3.5e-6 <= d <= 14e-6:
            out.append((d, cx, cy))
    return out


def measure_blob(img, pixel, radius_px=60):
    """Diameter, centroid and edge sharpness of the bright blob nearest the image centre.

    Returns:
        dict | None: ``diameter`` [m], ``dx``/``dy`` [px] from the image centre, ``sharp`` (ratio of the
        diameters at the 75 % and 25 % levels: close to 1 for a crisp edge), or None if there is no blob.
    """
    g = box_blur(img, 1)
    h, w = g.shape
    y0, x0 = h // 2, w // 2
    win = g[y0 - radius_px:y0 + radius_px, x0 - radius_px:x0 + radius_px]
    bg, hi = np.median(g), np.percentile(win, 99.5)
    if hi < bg + 0.2 * FULL_SCALE:
        return None
    sy, sx = np.unravel_index(np.argmax(win), win.shape)
    seed = (y0 - radius_px + sy, x0 - radius_px + sx)
    sizes = {}
    for frac in (0.25, 0.5, 0.75):
        comp = components(g > bg + frac * (hi - bg), seed=seed)
        if not comp:
            return None
        sizes[frac] = comp[0]
    n, cx, cy, _, _ = sizes[0.5]
    return {'diameter': 2 * math.sqrt(n / math.pi) * pixel, 'dx': cx - (w - 1) / 2, 'dy': cy - (h - 1) / 2,
            'sharp': math.sqrt(sizes[0.75][0] / sizes[0.25][0])}


# ---- instrument helpers ---------------------------------------------------------------------------------------

def sharpness(img, rsize):
    """Mean squared gradient inside the reduced-area box (``rsize`` % of the frame, centred).

    A 5 x 5 mean first removes most of the pixel noise, which would otherwise dominate the gradient.
    """
    h, w = img.shape
    bw, bh = w * rsize // 100, h * rsize // 100
    a = box_blur(img[(h - bh) // 2 + 4:(h + bh) // 2 - 4, (w - bw) // 2 + 4:(w + bw) // 2 - 4], 2)
    return float(((a[:, 2:] - a[:, :-2]) ** 2).mean() + ((a[2:] - a[:-2]) ** 2).mean())


def focus_sweep(s, centre, step, n=7, rsize=25):
    """Focus by hand: sweep ``focus`` over ``n`` values around ``centre`` and keep the sharpest.

    The automatic focus is locked in a scored challenge. Each value is judged on one reduced-area frame
    (``rsize`` % of the frame: 0.08 s at 1 us dwell, against 1.3 s for a full frame), so a sweep of 7 costs
    about 0.7 s of instrument time, as much as the automatic procedure would. The best focus is the vertex
    of the parabola through the sharpest value and its two neighbours; when the sharpest value is at an end
    of the sweep, the sweep is repeated once around it.

    Args:
        s: The session.
        centre (float): Focus to sweep around [m].
        step (float): Focus step [m].
        n (int): Number of values.
        rsize (int): Reduced-area size [% of the frame].

    Returns:
        float: The focus that was set [m].
    """
    s.set(reduced=True, rsize=rsize)
    dt = max(0.1, 1.2 * s.readouts()['frameTime'])        # a little more than one reduced frame
    best = centre
    for _ in range(2):
        fs = centre + step * (np.arange(n) - n // 2)
        q = []
        for f in fs:
            s.set(focus=float(f))
            s.wait(dt)
            q.append(sharpness(s.image(), rsize))
        i = int(np.argmax(q))
        best = float(fs[i])
        if 0 < i < n - 1:
            curve = q[i - 1] - 2 * q[i] + q[i + 1]
            if curve < 0:
                best += 0.5 * step * (q[i - 1] - q[i + 1]) / curve
            break
        centre = best
    s.set(focus=best, reduced=False)
    return best


def frame(s, **controls):
    """Apply controls, scan one fresh frame; returns (image, read-outs)."""
    if controls:
        s.set(**controls)
    return s.acquire()


def recentre(s, ro, blob):
    """Stage position that puts the blob at the image centre (PARTICIPANTS.md section 3): the stage moves the
    content, so a feature right of the centre needs a smaller stageX, a feature below it a smaller stageY."""
    return (ro['stage']['x'] - blob['dx'] * ro['pixel'], ro['stage']['y'] - blob['dy'] * ro['pixel'])


def solve(c, give_up):
    s = c.start(CHALLENGE)
    info = c.challenge(CHALLENGE)
    print(f"{info['title']}: {info['brief']}")
    attempts = info['budget']['attempts']         # None: no limit on attempts
    print(f"budget: {info['budget']['time']:.0f} s of instrument time, {'no limit on' if attempts is None else attempts} attempts; "
          f"accepted when {info['answer_format']['accepted_when']}")
    try:
        schema = {x['key']: x for x in s.schema()['controls']}
        ymax = schema['stageY']['max']
        s.set(**SURVEY, stageX=0.0, stageY=0.0)
        ro = s.wait(0.3)['readouts']                  # the image settles 0.2 s after a stage move
        # 0. coarse focus by hand around the stage working distance (the automatic focus is locked in a challenge)
        f = focus_sweep(s, ro['stage']['wd'], 0.5e-3)
        print(f'coarse focus {f * 1e3:.2f} mm (stage at {ro["stage"]["wd"] * 1e3:.2f} mm)')

        # 1. survey: three rows of frames covering the stage range in Y
        cands = []
        for y in (-2 / 3 * ymax, 0.0, 2 / 3 * ymax):
            img, ro = frame(s, stageY=y)
            for d, u, v in survey_candidates(img, ro['pixel']):
                sx = ro['stage']['x'] - (u - 512) * ro['pixel']
                sy = ro['stage']['y'] - (v - 384) * ro['pixel']
                if all(math.hypot(sx - x, sy - y2) > 20e-6 for _, x, y2 in cands):
                    cands.append((d, sx, sy))
            print(f'survey row y={y * 1e6:+.0f} um: {len(cands)} candidates so far (t = {ro["t"]:.1f} s)')
        cands.sort(key=lambda e: abs(e[0] - 5e-6))        # closest to "a few micrometres" first

        # 2. verify candidates at 400x: the particle is 4-9 um across
        target = None
        for d, x, y in cands:
            img, ro = frame(s, stageX=x, stageY=y, mag=ZOOMS[0])
            b = measure_blob(img, ro['pixel'])
            print(f'candidate at ({x * 1e6:+.0f}, {y * 1e6:+.0f}) um: '
                  + ('nothing' if b is None else f"blob {b['diameter'] * 1e6:.1f} um"))
            if b and SIZE_UM[0] * 1e-6 <= b['diameter'] <= SIZE_UM[1] * 1e-6:
                target = (img, ro, b)
                break
        if target is None:
            print('no particle found')
            return False
        img, ro, b = target

        # 3. zoom in step by step, re-centring each time
        for mag in ZOOMS[1:]:
            x, y = recentre(s, ro, b)
            img, ro = frame(s, stageX=x, stageY=y, mag=mag)
            b = measure_blob(img, ro['pixel'])
            if b is None:
                print('lost the particle while zooming')
                return False
        x, y = recentre(s, ro, b)
        s.set(stageX=x, stageY=y)
        s.wait(0.3)                              # the image settles 0.2 s after a stage move
        f = focus_sweep(s, f, 50e-6)             # 4. fine focus on the particle
        img, ro = s.acquire()
        b = measure_blob(img, ro['pixel'])
        size_px = b['diameter'] / ro['pixel']
        print(f"fine focus {f * 1e3:.3f} mm; at {ro['mag']:.0f}x: particle {b['diameter'] * 1e6:.1f} um = {size_px:.0f} px, edge sharpness {b['sharp']:.2f}, "
              f"offset from centre {math.hypot(b['dx'], b['dy']):.1f} px")
        if size_px < 15 or b['sharp'] < 0.7:       # a sphere in focus gives 0.8 to 0.9, and 0.55 when 0.2 mm out of focus
            print('particle too small or not sharp: not submitting')
            return False
        x, y = recentre(s, ro, b)
        s.set(stageX=x, stageY=y)               # the position we are about to submit is the one we are at
        used = s.state().get('run', {})         # the budget this run has used so far
        if used.get('time_used') is not None:
            print(f"instrument time used: {used['time_used']:.1f} s, writes: {used.get('actions_used')}")
        r = s.submit(x=x, y=y)
        print(f"submitted x={x * 1e6:.1f} um, y={y * 1e6:.1f} um -> {r}")
        return bool(r['correct'])
    finally:
        if give_up:
            try:
                s.give_up()
            except TwinError:
                pass            # already over (solved or failed)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--give-up', action='store_true', help='end the run with score 0 if it is still open at the end')
    a = ap.parse_args()
    c = Patient(env('SEMTWIN_URL'), env('SEMTWIN_KEY'), timeout=600.0)   # slow servers: a call can take minutes
    t0 = time.time()
    try:
        ok = solve(c, a.give_up)
        mine = [r for r in c.scores() if r['challenge'] == CHALLENGE]
        print(f'run: {mine[0]["status"]}, score {mine[0]["score"]}' if mine else 'no run')
        print(f'wall time {time.time() - t0:.0f} s')
        return 0 if ok else 1
    except TwinError as e:
        print(f'server refused: {e.status} {e.code}: {e.detail}')
        return 2
    finally:
        c.close()


if __name__ == '__main__':
    sys.exit(main())
