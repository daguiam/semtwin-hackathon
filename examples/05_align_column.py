# SPDX-License-Identifier: CECILL-B
"""Align the column by hand for the example challenge ``align-column`` (the automatic procedures are locked).

In a scored challenge the automatic procedures (autoFocus, autoStig, autoLens, autoStigCentre, autoCB, ...) are
locked unless the challenge allows them: they are missing from the session schema's ``actions`` and pressing
one is refused. Everything here, the focus included, is done with the controls, the read-outs and the image.

What it shows, step by step (read the "Alignments" section of HANDOFF.md 9b and the guide):

0. Somewhere to look, and charging. The centre of the specimen is bare resist. One frame at 500x shows where
   the pattern is; the script goes to the place with the most edges in both the x and the y direction. The
   specimen is an insulator: at the 15 kV of the start and at high magnification it charges and the image
   creeps away within seconds. So the script then lowers ``hv`` to 1 kV, where an insulator emits as many
   electrons as it receives, and raises ``spot`` and ``dwell`` a little to make up for the weaker signal.
1. Aperture (``apX``, ``apY``) and stigmator centre (``scX``, ``scY``): a misaligned aperture makes the
   image swing sideways when the focus wobbles; a de-centred stigmator shifts the image when the stigmator
   is modulated. The instrument panel shows both as meters in ``readouts()['panel']`` (``apMeta``:
   "Wobble image swing ~ 12.6 px", ``scMeta``: "Image shift on stigmating ~ 8.1 px"; they refresh while
   time passes, so ``wait(0.1)`` after each change). Each meter is the distance to the aligned point
   times a constant, so five readings (centre and four neighbours) give the aligned point exactly; a
   second pass with smaller steps removes the rounding. No image is scanned and little instrument time is
   spent.
2. Focus by hand. An astigmatic beam has no single focus but two line foci: at one focus setting the vertical
   edges are sharp, at another the horizontal ones. A sweep of ``focus`` on small reduced-area frames, with
   the sharpness of the two edge directions measured separately (mean squared gradient along x and along y),
   gives both settings. The focus of the surface is midway. (The surface is not at the stage working distance
   but some 80 um above it, so the sweep is wide.)
3. Astigmatism (``stigX``, ``stigY``). The distance between the two line foci is proportional to one
   component of the astigmatism and changes linearly with ``stigX``: a second sweep at another ``stigX`` gives
   the slope, and the zero of the line is the setting. With the scan rotated by 45 degrees (``srot``) the
   same edges lie along the diagonals of the image, and the split between the two diagonal directions
   does the same for ``stigY``. One or two more rounds with finer focus steps bring both splits below a few
   micrometres, well inside the limit of the challenge.
4. Submit (``align`` answers carry no fields).

Against the public example (hidden errors in server/challenges.example/align-column.toml) this brings the
aperture and the stigmator centre to within 0.002 of aligned and the astigmatism to within about 0.01
(limit 0.05), in about 40 s of instrument time, and the server accepts the answer (score about 860). The method needs edges in
two perpendicular directions under the beam and peaks that stand out of the noise: where a sweep shows none,
the script says so, leaves that stigmator alone and the submission will fail.

Known caveat: the panel texts refresh only while the instrument's clock runs past an internal timer. On a
server page that has already served a longer session the meters can stay frozen for a long time; the script
then notices that they do not follow the controls, skips step 1 and says so (the column will then not be
aligned and the submission fails).

Run (needs SEMTWIN_URL and SEMTWIN_KEY, see examples/README.md; the challenge opens after
``find-particle`` is over for your operator; a run can be done once per operator)::

    python examples/05_align_column.py [--give-up]

The exit code is 0 when the server accepted the alignment and 1 when it did not (the run then stays open,
unless ``--give-up``).
"""
import argparse
import os
import re
import sys
import time

import numpy as np

from semtwin import Client, TwinError

CHALLENGE = 'align-column'
SURVEY_MAG = 500        # one frame to choose where to work
WORK_MAG = 5000         # magnification of the focus sweeps
LOW_KV = 1000.0         # accelerating voltage [V] at which the resist does not charge
SPOT = 5                # a larger probe current than at the start (spot 3): less noise in the short frames
DWELL = 3e-6            # [s]
COARSE_STEP, COARSE_N = 10e-6, 35       # focus sweeps [m]: wide ones to find the line foci ...
FINE_STEP, FINE_N = 5e-6, 17            # ... and narrow ones to bring them together
MIN_CONTRAST = 1.2      # a sharpness curve needs a peak this far above its median
RSIZE = 25              # reduced-area size [%]: a frame of 0.11 s at 3 us dwell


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


def meter(s, panel_key, **controls):
    """Set controls, let the panel refresh, and read a '... ~ N px' meter of the instrument panel."""
    if controls:
        s.set(**controls)
    panel = s.wait(0.1)['readouts']['panel']
    return float(re.search(r'≈ ([\d.]+) px', panel[panel_key]).group(1))


def meters_respond(s):
    """True if the panel meter follows the controls. The panel texts only refresh while the instrument's own
    clock runs past an internal timer; on a server page that served a longer session before, they can stay frozen."""
    before = meter(s, 'apMeta', apX=0.0, apY=0.0)
    for _ in range(2):
        if meter(s, 'apMeta', apX=0.2, apY=-0.2) != before:
            return True
        s.wait(1.0)
    return False


def find_apex(s, panel_key, kx, ky, centre, h):
    """The (kx, ky) control values where the meter reads 0.

    The meter reads c * |p - a|, a cone around the aligned point a, so its square is
    quadratic: five readings (centre and +-h along each axis) determine c and a.
    """
    x0, y0 = centre
    at = lambda dx, dy: meter(s, panel_key, **{kx: x0 + dx, ky: y0 + dy}) ** 2
    e0, ex1, ex2, ey1, ey2 = at(0, 0), at(h, 0), at(-h, 0), at(0, h), at(0, -h)
    c2 = (ex1 + ex2 - 2 * e0) / (2 * h * h)
    if c2 <= 0:
        return centre
    ax = x0 + (ex2 - ex1) / (4 * c2 * h)
    ay = y0 + (ey2 - ey1) / (4 * c2 * h)
    return float(np.clip(ax, -1, 1)), float(np.clip(ay, -1, 1))


def box_blur(a, rx, ry=None):
    """Mean over a (2 rx + 1) x (2 ry + 1) window (edge-padded); ``ry`` defaults to ``rx``."""
    ry = rx if ry is None else ry
    kx, ky = 2 * rx + 1, 2 * ry + 1
    p = np.pad(np.asarray(a, np.float64), ((ry, ry), (rx, rx)), mode='edge')
    c = np.pad(p.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    return (c[ky:, kx:] - c[:-ky, kx:] - c[ky:, :-kx] + c[:-ky, :-kx]) / (kx * ky)


def gradients(img):
    """Central differences of the lightly smoothed image along x and y (same shape, borders dropped)."""
    a = box_blur(img, 1)
    return a[1:-1, 2:] - a[1:-1, :-2], a[2:, 1:-1] - a[:-2, 1:-1]


def pick_target(img, win):
    """Pixel (u, v) of the place with the most edges in BOTH directions, to focus and stigmate on.

    The sharpness of vertical edges (gradient along x) and of horizontal edges (gradient along y) is averaged
    over a window of ``win`` = (width, height) pixels, the size of the later reduced-area frame; the place where
    the weaker of the two is largest wins.
    """
    gx, gy = gradients(img)
    rx, ry = win[0] // 2, win[1] // 2
    score = np.minimum(box_blur(gx ** 2, rx, ry), box_blur(gy ** 2, rx, ry))
    score[:ry + 8], score[-ry - 8:], score[:, :rx + 8], score[:, -rx - 8:] = 0, 0, 0, 0      # keep the window inside the frame
    v, u = np.unravel_index(np.argmax(score), score.shape)
    return u + 1, v + 1


def directional_sharpness(img, rsize, diagonal):
    """Sharpness of the edges of two perpendicular directions inside the reduced-area box.

    Returns:
        tuple: mean squared gradient along x and along y, or (``diagonal``) along the two diagonals of the image.
    """
    h, w = img.shape
    bw, bh = w * rsize // 100, h * rsize // 100
    mx, my = bw // 8, bh // 8                               # stay clear of the bright rim that scanning leaves at the border
    gx, gy = gradients(img[(h - bh) // 2 + my:(h + bh) // 2 - my, (w - bw) // 2 + mx:(w + bw) // 2 - mx])
    if diagonal:
        gx, gy = (gx + gy) / np.sqrt(2), (gx - gy) / np.sqrt(2)
    return float((gx ** 2).mean()), float((gy ** 2).mean())


def peak(fs, q):
    """Position of the peak of a sharpness curve ``q`` sampled at the focus values ``fs``: the centroid of the
    height above the median of the curve, over the highest sample and its three neighbours on each side."""
    fs, q = np.asarray(fs, float), np.asarray(q, float)
    i = int(np.argmax(q))
    lo, hi = max(0, i - 3), min(len(q), i + 4)
    w = np.clip(q[lo:hi] - np.median(q), 0, None)
    return float((w * fs[lo:hi]).sum() / w.sum()) if w.sum() > 0 else float(fs[i])


def focus_split(s, centre, step, n, diagonal):
    """Sweep the focus and find how far apart the two perpendicular edge directions are sharpest.

    An astigmatic beam has no single focus but two line foci, at two focus settings: at one of them the edges
    of one direction are sharp, at the other those perpendicular to them. The distance between the two settings
    is proportional to one component of the astigmatism (to the other component with the image rotated by
    45 degrees), and it is zero when that component is corrected. Each focus value costs one reduced-area frame.

    Args:
        s: The session (reduced area on, ``RSIZE`` %).
        centre (float): Focus to sweep around [m].
        step (float): Focus step [m].
        n (int): Number of values.
        diagonal (bool): Judge the two diagonal directions (use with ``srot`` = 45 degrees).

    Returns:
        tuple: (split [m], focus midway between the line foci [m], contrast of the weaker curve: peak / median).
    """
    dt = max(0.1, 1.2 * s.readouts()['frameTime'])
    fs = centre + step * (np.arange(n) - n // 2)
    s.set(focus=float(fs[0]))
    s.wait(2 * dt)                                           # the first frame after a change of the scan is not clean
    qa, qb = [], []
    for f in fs:
        s.set(focus=float(f))
        s.wait(dt)
        a, b = directional_sharpness(s.image(), RSIZE, diagonal)
        qa.append(a)
        qb.append(b)
    fa, fb = peak(fs, qa), peak(fs, qb)
    return fa - fb, (fa + fb) / 2, float(min(max(qa) / np.median(qa), max(qb) / np.median(qb)))


def null_split(s, key, first, diagonal, trial=0.25, log=print):
    """Set one stigmator so that the two line foci of ``focus_split`` coincide.

    The split is linear in the stigmator: two sweeps (``first``, the result of ``focus_split`` at the current
    value, and one ``trial`` away) give the line, and its zero is the setting.

    Returns:
        tuple: (stigmator value, slope [m per unit of the stigmator] or None when the split does not respond).
    """
    x0 = s.get()[key]
    d0, f0, c0 = first
    s.set(**{key: x0 + trial})
    d1, _, c1 = focus_split(s, f0, COARSE_STEP, COARSE_N, diagonal)
    log(f'  {key}={x0:+.3f}: split {d0 * 1e6:+.1f} um; {key}={x0 + trial:+.3f}: split {d1 * 1e6:+.1f} um (contrast {min(c0, c1):.2f})')
    if abs(d1 - d0) < 20e-6 or min(c0, c1) < MIN_CONTRAST:
        log(f'  the split does not follow {key} (no clear peaks: not enough edges here?); leaving it')
        s.set(**{key: x0})
        return x0, None
    slope = (d1 - d0) / trial
    x = float(np.clip(x0 - d0 / slope, -1, 1))
    s.set(**{key: x})
    return x, slope


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--give-up', action='store_true', help='end the run with score 0 if it is still open at the end')
    a = ap.parse_args()
    c = Patient(env('SEMTWIN_URL'), env('SEMTWIN_KEY'), timeout=600.0)   # slow servers: a call can take minutes
    s = None
    t0 = time.time()
    try:
        s = c.start(CHALLENGE)
        info = c.challenge(CHALLENGE)
        print(f"{info['title']}: limits {info['answer_format']['limits']}, locked {info['locked']}")
        # 0. somewhere to look: the centre is bare resist. One frame at low magnification (little charging there),
        #    still at the voltage of the start, shows the pattern; the place with the most edges in both directions wins
        s.set(mag=SURVEY_MAG, dwell=1e-6, reduced=False, srot=0.0)
        img, ro = s.acquire()
        k = ro['mag'] / WORK_MAG                             # size of the later reduced-area frame in this image
        u, v = pick_target(img, (int(1024 * RSIZE / 100 * k), int(768 * RSIZE / 100 * k)))
        x, y = ro['stage']['x'] - (u - 511.5) * ro['pixel'], ro['stage']['y'] - (v - 383.5) * ro['pixel']
        print(f'target with edges in both directions at ({x * 1e6:+.1f}, {y * 1e6:+.1f}) um')
        # The resist is an insulator: at 15 kV and high magnification it charges and the image creeps away within
        # seconds. Near 1 kV an insulator emits as many electrons as it receives: no charging (and a larger probe).
        s.set(hv=LOW_KV, spot=SPOT, dwell=DWELL, stageX=x, stageY=y, mag=WORK_MAG)

        # 1. aperture and stigmator centre from the panel meters
        if meters_respond(s):
            ap_xy = find_apex(s, 'apMeta', 'apX', 'apY', (0.0, 0.0), 0.3)
            ap_xy = find_apex(s, 'apMeta', 'apX', 'apY', ap_xy, 0.1)
            s.set(apX=ap_xy[0], apY=ap_xy[1])
            print(f'aperture alignment: apX={ap_xy[0]:+.3f} apY={ap_xy[1]:+.3f}, wobble swing now {meter(s, "apMeta"):.1f} px')
            sc_xy = find_apex(s, 'scMeta', 'scX', 'scY', (0.0, 0.0), 0.3)
            sc_xy = find_apex(s, 'scMeta', 'scX', 'scY', sc_xy, 0.1)
            s.set(scX=sc_xy[0], scY=sc_xy[1])
            print(f'stigmator centre: scX={sc_xy[0]:+.3f} scY={sc_xy[1]:+.3f}, image shift now {meter(s, "scMeta"):.1f} px')
        else:
            s.set(apX=0.0, apY=0.0)
            print('the panel meters do not follow the controls on this server page: aperture and stigmator centre NOT aligned')

        s.set(reduced=True, rsize=RSIZE)
        ro = s.wait(0.3)['readouts']

        # 2. focus by hand (autoFocus is locked): a wide sweep around the stage working distance. The two edge
        #    directions are sharpest at different settings; the focus of the surface is midway
        first = focus_split(s, ro['stage']['wd'], COARSE_STEP, 41, False)
        f = first[1]
        print(f'focus {f * 1e3:.3f} mm, the line foci of the x and y edges are {abs(first[0]) * 1e6:.0f} um apart (contrast {first[2]:.2f})')

        # 3. astigmatism: null the split between the line foci, for the x/y edges (stigX) and, with the image
        #    rotated by 45 degrees, for the diagonal ones (stigY); then repeat both with finer focus steps
        stig, slope = {}, {}
        for key, diagonal in (('stigX', False), ('stigY', True)):
            if diagonal:
                s.set(srot=np.pi / 4, focus=f)
                first = focus_split(s, f, COARSE_STEP, COARSE_N, True)
            stig[key], slope[key] = null_split(s, key, first, diagonal)
        for _ in range(2):
            worst = 0.0
            for key, diagonal in (('stigX', False), ('stigY', True)):
                if slope[key]:
                    s.set(srot=np.pi / 4 if diagonal else 0.0)
                    d, f, _ = focus_split(s, f, FINE_STEP, FINE_N, diagonal)
                    stig[key] = float(np.clip(stig[key] - d / slope[key], -1, 1))
                    s.set(**{key: stig[key]})
                    worst = max(worst, abs(d))
                    print(f'  {key}={stig[key]:+.3f} after a remaining split of {d * 1e6:+.1f} um')
            if worst < 3e-6:                                 # both pairs of line foci coincide: done
                break
        s.set(srot=0.0, focus=f, reduced=False)
        print(f"astigmatism: stigX={stig['stigX']:+.3f} stigY={stig['stigY']:+.3f}; focus {f * 1e3:.3f} mm")

        # 4. submit
        used = s.state().get('run', {})
        if used.get('time_used') is not None:
            print(f"instrument time used: {used['time_used']:.1f} s, writes: {used.get('actions_used')}")
        r = s.submit()
        print('server verdict:', r)
        if r['status'] == 'open':
            print('(the run is still open: you may refine and submit again; this challenge does not limit the attempts, '
                  'but every later attempt costs 100 points)')
        print(f'wall time {time.time() - t0:.0f} s')
        return 0 if r['correct'] else 1
    except TwinError as e:
        print(f'server refused: {e.status} {e.code}: {e.detail}')
        return 2
    finally:
        if s is not None and a.give_up:
            try:
                s.give_up()
            except TwinError:
                pass
        c.close()


if __name__ == '__main__':
    sys.exit(main())
