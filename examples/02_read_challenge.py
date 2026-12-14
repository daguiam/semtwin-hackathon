# SPDX-License-Identifier: CECILL-B
"""Read the challenge track and the full description of every challenge.

What it shows: ``Client.challenges()`` (the track with your status per challenge)
and ``Client.challenge(id)`` (brief, budget, answer format, acceptance rule,
scoring parameters, locked actions, start controls). Reading costs nothing: no
run is started and no instrument time passes.

Two things to look for: ``attempts`` is ``None`` when a challenge does not limit
the attempts (a wrong answer then leaves the run open), and ``locked`` lists the
automatic procedures (``autoFocus``, ``autoStig``, ``autoCB``, ...) unless the
challenge allows them: in a scored run you focus and set the contrast by hand.

Run (needs SEMTWIN_URL and SEMTWIN_KEY, see examples/README.md)::

    python examples/02_read_challenge.py [challenge-id ...]
"""
import os
import sys
import textwrap
import time

from semtwin import Client, TwinError


def env(name):
    value = os.environ.get(name)
    if not value:
        sys.exit(f'set {name} first (see examples/README.md)')
    return value


def show(ch):
    w = lambda text, indent='    ': textwrap.fill(text, 100, initial_indent=indent, subsequent_indent=indent)
    b, fmt, sc = ch['budget'], ch['answer_format'], ch['scoring']
    limit = lambda n: 'no limit' if n is None else str(n)      # attempts: None when the challenge does not limit them
    print(f"\n== {ch['id']}: {ch['title']}   [{ch['status']}, attempts left: {limit(ch['attempts_left'])}, score {ch['score']}]")
    print(w(ch['brief']))
    print(f"  specimen: {ch['specimen']}; clock: {ch['clock']['mode']}")
    print(f"  budget: {b['time']:.0f} s instrument time, {b['actions']} writes, attempts: {limit(b['attempts'])}"
          + (f", beam dose {b['dose']:g} C" if b['dose'] else ''))
    print(f"  answer: {fmt['type']}" + ''.join(f"  {f['name']} [{f['unit']}] {f['description']}" for f in fmt['fields']))
    print(w('accepted when ' + fmt['accepted_when'] + '.'))
    for k in ('tolerance', 'limits'):
        if k in fmt:
            print(f'  {k}: {fmt[k]}' + (f" {fmt['tolerance_unit']}" if k == 'tolerance' else ''))
    print(w(f"score = {sc['formula']}"))
    print(f"  base {sc['base']:g}, t_ref {sc['t_ref']:g} s, dose_ref {sc['dose_ref']}, alarm penalty {sc['alarm_penalty']:g}, "
          f"attempt penalty {sc['attempt_penalty']:g}")
    print(f"  locked (controls and actions; the automatic procedures unless the challenge allows them): {', '.join(ch['locked']) or 'none'}")
    print(f"  start controls: {ch['start'].get('controls', {})}")


def main():
    c = Client(env('SEMTWIN_URL'), env('SEMTWIN_KEY'))
    try:
        track = c.challenges()
        print('track:', ' -> '.join(f"{e['id']} ({e['status']})" for e in track))
        for cid in sys.argv[1:] or [e['id'] for e in track]:
            for attempt in range(5):
                try:
                    show(c.challenge(cid))
                    break
                except TwinError as e:
                    if e.status == 429 and e.retry_after and attempt < 4:
                        time.sleep(e.retry_after or 1)
                        continue
                    raise
    except TwinError as e:
        print(f'server refused: {e.status} {e.code}: {e.detail}')
        return 1
    finally:
        c.close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
