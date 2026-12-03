"""Collect the out-of-distribution runs of `ood.sh` into one table (reads logs/ood_<core>_<protocol>.log).

    bash worldnav/ood.sh cmm && bash worldnav/ood.sh gru && python -m worldnav.ood

Each row is one kind of novelty; 'familiar' is the same held-out data under the dev protocol, where clips
from the same recordings (in-domain) or the same drives (TartanDrive) are in training.
"""

import json
import re
from pathlib import Path

from worldnav import data

LOGS, OUT = data.ROOT / 'logs', Path(__file__).parent / 'docs'
ROWS = [('TartanDrive, unseen drives', 'rec', 'tartan'), ('TartanDrive, unseen days', 'day', 'tartan'), ('TartanDrive, never trained on', 'no_tartan', 'tartan'),
        ('HuRoN, never trained on', 'no_huron', 'huron'), ('RECON, never trained on', 'no_recon', 'recon'),
        ('GoStanford, never trained on', 'no_gostanford', 'gostanford'), ('SCAND, never trained on', 'no_scand', 'scand')]


def scores(core, protocol):
    """Final held-out scores of a run by source: {'huron': .., 'recon': .., 'gostanford': .., 'scand': .., 'tartan': ..}."""
    text = (LOGS / f'ood_{core}_{protocol}.log').read_text()
    seen, tartan = re.findall(r'^\s+seen\s+score .*$', text, re.M)[-1], re.findall(r'^\s+tartan score ([\d.]+)', text, re.M)[-1]
    return {**{name: float(value) for name, value in re.findall(r'(huron|recon|gostanford|scand) ([\d.]+)', seen)}, 'tartan': float(tartan)}


def main():
    table = []
    print('| Novelty | CMM familiar | CMM novel | GRU familiar | GRU novel |\n|---|---|---|---|---|')
    for label, protocol, source in ROWS:
        row = {'novelty': label}
        for core in ('cmm', 'gru'):
            row[core] = {'familiar': scores(core, 'base')[source], 'novel': scores(core, protocol)[source]}
        table.append(row)
        print(f"| {label} | {row['cmm']['familiar']:.1f} | {row['cmm']['novel']:.1f} | {row['gru']['familiar']:.1f} | {row['gru']['novel']:.1f} |")
    OUT.mkdir(exist_ok=True)
    (OUT / 'ood.json').write_text(json.dumps(table, indent=1))
    from worldnav import scenarios
    scenarios.bars('ood', 'Score on that source when it is new to the model (held-out clips, no retrieval)', [r['novelty'] for r in table],
                   {'CMM core': [r['cmm']['novel'] for r in table], 'GRU control': [r['gru']['novel'] for r in table]},
                   'One seed per run. Unseen drives / days hold out different clips than the dev protocol.', top=90)


if __name__ == '__main__':
    main()
