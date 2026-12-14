# SPDX-License-Identifier: CECILL-B
"""Receive the scan lines over the WebSocket stream and assemble a frame.

What it shows: ``Session.stream()`` yields ``(header, rows)`` for every chunk of
scan lines the server emits while instrument time passes (messages are described
byte by byte in the HTTP reference of the server (`/docs`)). ``stream()`` blocks, so it runs in a thread
while the main thread lets time pass with ``wait``. The lines are pasted into a
(768, 1024) buffer by ``frame``, ``row0``, ``col0``, and the result is compared
with ``Session.image()`` (the server's copy of the latest frame). The script
reports lines per second of wall time and of simulated time.

The stream sends what the instrument scans; it carries no acknowledgement of the
subscription, so the script gives the connection a moment before it starts the
clock.

Run (needs SEMTWIN_URL and SEMTWIN_KEY, see examples/README.md)::

    python examples/03_stream.py [--seconds 3]
"""
import argparse
import os
import sys
import threading
import time

import numpy as np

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


class Assembler(threading.Thread):
    """Collects stream chunks into a frame buffer in a background thread."""

    def __init__(self, session):
        super().__init__(daemon=True)
        self.session = session
        self.buf = np.zeros((768, 1024), np.uint16)
        self.rows = 0
        self.chunks = 0
        self.last = None            # header of the latest chunk
        self.error = None
        self.stop = False
        self.lock = threading.Lock()

    def run(self):
        try:
            for hdr, px in self.session.stream():
                with self.lock:
                    r0, c0 = hdr['row0'], hdr['col0']
                    self.buf[r0:r0 + hdr['rows'], c0:c0 + hdr['width']] = px
                    self.rows += hdr['rows']
                    self.chunks += 1
                    self.last = hdr
                if self.stop:
                    return
        except Exception as e:      # connection closed by the server (session closed) or refused
            self.error = e


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--seconds', type=float, default=3.0, help='simulated seconds to stream')
    a = ap.parse_args()
    c = Patient(env('SEMTWIN_URL'), env('SEMTWIN_KEY'), timeout=600.0)   # slow servers: a call can take minutes
    s = None
    try:
        for old in c.sessions():
            if old.challenge is None:
                old.close()
        s = c.session(specimen='mems', seed=7)
        s.set(mag=500, dwell=1e-6)
        s.act('autoFocus')                       # sandbox only: a scored challenge locks the automatic procedures
        s.wait(1.0)

        asm = Assembler(s)
        asm.start()
        time.sleep(1.5)                          # let the WebSocket connect and authenticate
        t_wall = time.time()
        ro = s.wait(a.seconds)['readouts']       # lines are produced while the instrument clock advances
        wall = time.time() - t_wall
        s.wait(0.05)                             # one more message so that the thread sees ``stop``
        asm.stop = True
        time.sleep(0.5)
        with asm.lock:
            rows, chunks, last, buf = asm.rows, asm.chunks, asm.last, asm.buf.copy()
        if asm.error is not None:
            print('stream error:', asm.error)
        if not chunks:
            print('no stream messages received')
            return 1
        print(f'{chunks} chunks, {rows} lines; last chunk: frame {last["frame"]}, rows {last["row0"]}..{last["row0"] + last["rows"] - 1}, '
              f't = {last["t"]:.2f} s, {last["bits"]} bit')
        print(f'settings in the header: {sorted(last["settings"])[:8]}...')
        print(f'{rows / a.seconds:.0f} lines per simulated second (frame time {ro["frameTime"]:.2f} s), {rows / wall:.1f} lines per wall second')
        server = s.image()
        same = float((buf == server).mean())
        print(f'assembled frame equals the server image on {same:.1%} of the pixels '
              f'(the stream started after the first frame, so a part of the frame may be missing)')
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
