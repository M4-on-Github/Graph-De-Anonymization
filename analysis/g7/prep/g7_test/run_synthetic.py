"""Synthetic full-data test of analyze_g7.py (not real data). Builds 855 + 855 fake G7
records plus the reference records, points the module at them and runs main()."""
import json
import os
import random
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'g7'))
import analyze_g7 as A  # noqa

ROOT = os.path.join(HERE, 'fake')
if os.path.exists(ROOT):
    shutil.rmtree(ROOT)
RUNS = os.path.join(ROOT, 'results', 'runs')
os.makedirs(RUNS)
os.makedirs(os.path.join(ROOT, 'logs'))
OUTD = os.path.join(HERE, 'out')
os.makedirs(OUTD, exist_ok=True)
MATCH = 27000
n = [0]


def canon(row):
    m = row[1:]
    return (int(m[0]) + int(m[2]), m[1], m[3:])


def metrics(side, row, beta, seed):
    rnd = random.Random(str((side, canon(row), beta, seed)))
    pr = row[5] == '1'
    base = {0.1: 0.9, 0.2: 0.78, 0.3: 0.55, 0.4: 0.01, 0.5: 0.004}[beta]
    if side == 'C':
        chi = base * (1.0 if pr else 0.6) * (0.9 + 0.1 * rnd.random()) * (A.row_size(row) / 6.0) ** 0.3
    else:
        chi = {0.1: 0.917, 0.2: 0.836, 0.3: 0.69, 0.4: 0.5, 0.5: 0.29}[beta] + 0.003 * rnd.random()
    if beta == 0.4 and side == 'C' and row == 'F100011' and seed == 0:
        chi = 0.33
    correct_m = int(chi * MATCH)
    found = rnd.randint(450, 700)
    correct = int(found * (0.1 + 0.8 * chi * rnd.random()))
    m = {'anchors_found': found, 'anchors_correct': correct, 'anchor_precision': correct / float(found),
         'correct': correct_m, 'mapped': correct_m + 500, 'chi': correct_m / float(MATCH), 'gamma': 0.5}
    if side == 'B':
        sf = rnd.randint(250, 680)
        sc = rnd.randint(5, sf // 2)
        m.update({'seed_anchors_found': sf, 'seed_anchors_correct': sc,
                  'seed_anchor_precision': sc / float(sf), 'ignited': m['chi'] >= 0.1})
        m['anchors_found'], m['anchors_correct'] = 850, 830
        m['anchor_precision'] = 830 / 850.0
    return m


def write(rec):
    n[0] += 1
    rid = '20261206T%04dZ_%s_%08x' % (n[0] % 10000, rec['pair'], n[0])
    rec['run_id'] = rid
    rec.setdefault('started_utc', '2026-12-06T%02d:%02d:00+00:00' % (6 + n[0] // 3600, (n[0] // 60) % 60))
    d = os.path.join(RUNS, rid)
    os.makedirs(d)
    with open(os.path.join(d, 'record.json'), 'w') as fh:
        json.dump(rec, fh)


def base(kind, pair, beta, seed):
    return {'kind': kind, 'pair': pair, 'beta': beta, 'pair_seed': seed, 'status_exit': 'ok',
            'dataset': 'hepth', 'phases': '123', 'matchable_nodes': MATCH, 'seconds': 10.0,
            'pair_dir': '/x/runs/sweep_nominal/' + pair,
            'git': {'head': 'd10da51660a4', 'dirty': False, 'dirty_paths': []},
            'env': {'host': 'fake-host', 'cuda': {'available': True}}, 'outputs': []}


for b, s in A.PAIRS:
    p = A.pair_name(b, s)
    for side in A.SIDES:
        for row in A.ROWS:
            r = base(A.KIND[side], p, b, s)
            r['ablation_row'] = row
            r['note'] = 'G7 stage 2 row %s: features ...; pair %s' % (row, p)
            r['metrics'] = metrics(side, row, b, s)
            if side == 'C':
                r['features'] = A.row_feats(row)
            else:
                r.update({'arm': 'B', 'gae_seed': 0, 'w0_uses_ground_truth': False,
                          'seed_file_meta': {'features': A.row_feats(row)}})
            write(r)
    # references
    r = base('ours_composite_centrality', p, b, s)
    r['metrics'] = metrics('C', 'F111111', b, s)
    write(r)
    r = base('adv_gd_w_control', p, b, s)
    r.update({'arm': 'B', 'gae_seed': 0, 'metrics': metrics('B', 'F111111', b, s)})
    write(r)
    for frow, g5 in A.FIVE_TO_G5.items():
        r = base(A.KIND['C'], p, b, s)
        r['ablation_row'] = g5
        r['note'] = 'G5 stage 2 row %s: drop ...' % g5
        r['metrics'] = metrics('C', frow, b, s)
        write(r)
# one duplicate (older invalid + newer valid) and one cuda-false B record
r = base(A.KIND['B'], 'cit-HepTh_b10_s0', 0.1, 0)
r.update({'ablation_row': 'F110000', 'note': 'G7 stage 2 row F110000: x', 'arm': 'B', 'gae_seed': 0,
          'w0_uses_ground_truth': False, 'seed_file_meta': {'features': A.row_feats('F110000')},
          'metrics': metrics('B', 'F110000', 0.1, 0), 'started_utc': '2026-12-06T05:00:00+00:00'})
r['env']['cuda']['available'] = False
write(r)

A.RUNS = RUNS
A.LOGS = os.path.join(ROOT, 'logs')
A.OUT = OUTD
rc = A.main()
print('exit', rc)
