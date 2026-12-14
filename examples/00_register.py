# SPDX-License-Identifier: CECILL-B
"""Register an operator and get your API key (do this once).

What it shows: ``Client.info`` (no key needed: version, registration mode, limits)
and ``Client.register``. The key is printed once and cannot be shown again: export
it in your shell, or put it in a password manager. Do not commit it or paste it
into a notebook or a chat.

Run (the server address and the invite come from the organisers)::

    export SEMTWIN_URL=https://twin.example.org
    python examples/00_register.py --team my-team --operator alice --invite CODE

``--invite`` can also come from the environment variable SEMTWIN_INVITE (use that, or
``--invite=CODE``, if the code starts with a dash). Names are
letters, digits, ``-`` and ``_`` (at most 32 characters). Use ``--kind human`` if a
person drives the instrument rather than a program.

Teams: the first person who registers a team (with the invite) gets a **team code**, printed once at the end. Give it to
your teammates: they join the same team with ``--team-code CODE`` (or SEMTWIN_TEAM_CODE) and no invite. Without the
right team code a team name that already exists is refused.
"""
import argparse
import os
import sys
import time

from semtwin import Client, TwinError


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--team', required=True)
    ap.add_argument('--operator', required=True)
    ap.add_argument('--invite', default=os.environ.get('SEMTWIN_INVITE'), help='invite code (or set SEMTWIN_INVITE)')
    ap.add_argument('--team-code', default=os.environ.get('SEMTWIN_TEAM_CODE'), help='the team code, to join an existing team (or set SEMTWIN_TEAM_CODE)')
    ap.add_argument('--kind', choices=['agent', 'human'], default='agent')
    a = ap.parse_args()
    url = os.environ.get('SEMTWIN_URL')
    if not url:
        sys.exit('set SEMTWIN_URL to the server address first')
    try:
        info = Client.info(url)
        print(f"{info['name']} {info['version']}: registration is {info['registration']}, track: {info['track']}")
        lim = info['limits']
        print(f"limits: {lim['requests_per_second']:.0f} requests/s per key, {lim['sessions_per_operator']} open sessions "
              f"({lim['sandboxes_per_operator']} sandbox), {lim['team_size']} operators per team")
        if info['registration'] == 'closed':
            sys.exit('registration is closed: ask the organisers')
        if info['registration'] == 'invite' and not a.invite and not a.team_code:
            sys.exit('this server needs an invite code (new team) or your team\'s code (existing team): pass --invite or --team-code')
        for attempt in range(3):
            try:
                key = Client.register(url, a.team, a.operator, invite=a.invite, kind=a.kind, team_code=a.team_code)
                break
            except TwinError as e:
                if (e.status == 503 or (e.status == 429 and e.retry_after)) and attempt < 2:
                    time.sleep(min(e.retry_after or 5, 60))
                    continue
                raise
    except TwinError as e:
        # e.code: invalid_invite, team_code_required, name_taken, team_full, registration_closed, rate_limited, invalid ...
        sys.exit(f'registration refused ({e.status} {e.code}): {e.detail}')
    print(f'\nregistered {a.operator} in team {a.team}. Your API key (shown only once):\n\n    {key}\n')
    if key.team_code:
        print(f'You created team {a.team}. Its team code (shown only once):\n\n    {key.team_code}\n')
        print('Give the team code to your teammates: they register with --team-code (no invite needed).\n')
    print('Export it in every shell where you use the examples:\n')
    print(f'    export SEMTWIN_URL={url}')
    print('    export SEMTWIN_KEY=<the key above>\n')


if __name__ == '__main__':
    main()
