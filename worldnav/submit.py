"""Upload a submission archive to CodaBench and wait for its score.

    python -m worldnav.submit runs/<run>/test.zip test      # Phase 2 (final ranking)
    python -m worldnav.submit runs/<run>/val.zip val        # Phase 1 (validation)

CODABENCH_TOKEN is read from the environment or from .env. Five submissions per day per phase.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import requests

API = 'https://www.codabench.org/api'
PHASES = {'val': (30680, 36363), 'test': (31157, 36615)}      # (phase id, task id)


def token() -> str:
    if 'CODABENCH_TOKEN' in os.environ:
        return os.environ['CODABENCH_TOKEN']
    for line in (Path(__file__).resolve().parents[1] / '.env').read_text().splitlines():
        if line.startswith('CODABENCH_TOKEN='):
            return line.split('=', 1)[1].strip().strip('"\'')
    sys.exit('CODABENCH_TOKEN not found')


def main() -> None:
    path, (phase, task) = Path(sys.argv[1]), PHASES[sys.argv[2]]
    s = requests.Session()
    s.headers.update({'Authorization': f'Token {token()}', 'User-Agent': 'python-requests'})
    r = s.post(f'{API}/datasets/', json={'type': 'submission', 'request_sassy_file_name': path.name, 'file_size': path.stat().st_size})
    r.raise_for_status()
    upload = r.json()
    with open(path, 'rb') as f:
        requests.put(upload['sassy_url'], data=f, headers={'Content-Type': 'application/zip'}).raise_for_status()
    s.put(f"{API}/datasets/completed/{upload['key']}/").raise_for_status()
    r = s.post(f'{API}/submissions/', json={'data': upload['key'], 'phase': phase, 'tasks': [task]})
    if not r.ok:
        sys.exit(f'submission rejected: {r.status_code} {r.text[:500]}')
    sub = r.json()
    print('submission id', sub['id'], flush=True)
    for _ in range(180):                                       # up to 30 minutes
        time.sleep(10)
        sub = s.get(f"{API}/submissions/{sub['id']}/").json()
        if sub.get('status') in ('Finished', 'Failed', 'Cancelled'):
            break
    print('status', sub.get('status'), sub.get('status_details') or '')
    for score in sub.get('scores') or []:
        print(f"  {score.get('column_key') or score.get('column')}: {score.get('score')}")


if __name__ == '__main__':
    main()
