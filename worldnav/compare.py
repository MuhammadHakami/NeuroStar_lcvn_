"""Is a regenerated test.json the submitted one?

    python -m worldnav.compare submission/test.zip runs/<pool>/test.json

Prints how many of the 15,303 episodes are identical, and the official score of the regenerated file
measured against the submitted one (100.00 = the same trajectories). Exits non-zero below 99.
"""
import json
import sys
import zipfile

import numpy as np

from worldnav import metric

sub = json.loads(zipfile.ZipFile(sys.argv[1]).read('test.json'))['episodes']
new = {e['episode_id']: e['actions'] for e in json.load(open(sys.argv[2]))['episodes']}
assert len(sub) == len(new) == 15303 and {e['episode_id'] for e in sub} == set(new), 'episode ids differ'
same = sum(len(e['actions']) == len(new[e['episode_id']]) and np.allclose(e['actions'], new[e['episode_id']], atol=1e-6) for e in sub)
rows = []
for e in sub:
    (rx, ry), (px, py) = metric.rollout(np.asarray(e['actions'], float)), metric.rollout(np.asarray(new[e['episode_id']], float))
    rows.append(metric.episode(px, py, rx, ry))
agreement = 100 * np.mean([r[0] for r in rows])
print(f'identical episodes {same}/{len(sub)}; score of regenerated vs submitted {agreement:.2f}')
sys.exit(0 if agreement >= 99 else 1)
