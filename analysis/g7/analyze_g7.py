#!/usr/bin/env python3
"""G7 Part H analysis (overleaf_writeups/exp_G7.tex): feature subsets of the
composite anchors, 57 rows F<mask> x 15 HepTh pairs x sides C and B.

Reads results/runs/*/record.json (read only) and the job logs, and writes next to
this script: g7_results.json, g7_tables.md, g7_cells.tsv. No arguments. Python 3.6,
stdlib only. Runs on partial data: missing cells are reported as missing and
verdicts that depend on them are 'incomplete'.

Spec: exp_G7.tex Table G7.S6 (steps i-v), Predictions (1)-(8), "How the outcomes
will be read", "Rule for the Part G shortlist". Where the wording allows two
readings both are computed and flagged (key 'ambiguities' in the JSON).
Exit status 0; 2 if a data self-check failed (outputs are still written).
"""
import collections
import glob
import itertools
import json
import math
import os
import re
import sys

REPO = '/home/mmyatmau/Graph-De-Anonymization'
RUNS = os.path.join(REPO, 'results', 'runs')
LOGS = '/data/mmyatmau/Graph-De-Anonymization/logs'
OUT = os.path.dirname(os.path.abspath(__file__))
EXPECTED_COMMIT = 'd10da51'
JOBS = {'C': '70210', 'B': '70211'}
FEATURES = ['degree', 'clustering', 'egonet_size', 'k_core', 'pagerank', 'eigenvector']
SHORT = {'degree': 'deg', 'clustering': 'clust', 'egonet_size': 'ego',
         'k_core': 'core', 'pagerank': 'PR', 'eigenvector': 'eig'}
BETAS = [0.1, 0.2, 0.3, 0.4, 0.5]
PAIR_SEEDS = [0, 1, 2]
IGN = 0.10
KIND = {'C': 'ours_composite_centrality_ablation', 'B': 'adv_gd_w_control_ablation'}
SIDES = ['C', 'B']
SIDE_NAME = {'C': 'side C', 'B': 'side B'}
DEFAULT_ROW = 'F111111'
FIVE_TO_G5 = {'F011111': 'C1', 'F101111': 'C2', 'F110111': 'C3',
              'F111011': 'C4', 'F111101': 'C5', 'F111110': 'C6'}
# Entry numbers used to validate this script's Spearman and cell extraction on the
# G5 records (Table G7.S5, "Spearman over igniting C0 to C6 cells").
G7S5_SPEARMAN = {0.1: (-0.970, 0.939, 0.974, 21), 0.2: (-0.935, 0.945, 0.941, 21),
                 0.3: (-0.896, 0.853, 0.864, 20)}

SELF_CHECK_FAILURES = []
AMBIGUITIES = []


def amb(key, text):
    AMBIGUITIES.append({'key': key, 'text': text})


# --------------------------------------------------------------------------- rows
def pair_name(beta, seed):
    return 'cit-HepTh_b%02d_s%d' % (int(round(beta * 100)), seed)


PAIRS = [(b, s) for b in BETAS for s in PAIR_SEEDS]
PAIR_BY_NAME = dict((pair_name(b, s), (b, s)) for b, s in PAIRS)


def all_rows():
    """Driver order (feature_subset_rows): size descending, then mask descending."""
    masks = [format(i, '06b') for i in range(64)]
    masks = [m for m in masks if m.count('1') >= 2]
    return ['F' + m for m in sorted(masks, key=lambda m: (m.count('1'), m), reverse=True)]


def parse_mask(row):
    m = row[1:]
    assert row.startswith('F') and len(m) == 6 and set(m) <= set('01'), row
    assert m.count('1') >= 2, row
    return m


def row_feats(row):
    return [f for f, b in zip(FEATURES, parse_mask(row)) if b == '1']


def row_size(row):
    return parse_mask(row).count('1')


def has(row, f):
    return parse_mask(row)[FEATURES.index(f)] == '1'


def feats_short(row):
    return '+'.join(SHORT[f] for f in row_feats(row))


ROWS = all_rows()
assert len(ROWS) == 57 and len(set(ROWS)) == 57
assert len(PAIRS) == 15 and len(PAIR_BY_NAME) == 15
assert [sum(1 for r in ROWS if row_size(r) == k) for k in (2, 3, 4, 5, 6)] == [15, 20, 15, 6, 1]
for _f in FEATURES:
    assert sum(1 for r in ROWS if has(r, _f)) == 31
    assert sum(1 for r in ROWS if not has(r, _f)) == 26
TWINS = []      # (degree row, egonet row): exactly one of the two features present
for _rest in itertools.product('01', repeat=4):
    if '1' in _rest:
        a, b, c, d = _rest
        TWINS.append(('F1' + a + '0' + b + c + d, 'F0' + a + '1' + b + c + d))
assert len(TWINS) == 15 and all(t[0] in ROWS and t[1] in ROWS for t in TWINS)
EGO_TO_DEG = dict((e, d) for d, e in TWINS)
assert set(FIVE_TO_G5) <= set(ROWS)
FPAIRS = list(itertools.combinations(FEATURES, 2))
assert len(FPAIRS) == 15
for _f, _g in FPAIRS:
    _n = [sum(1 for r in ROWS if has(r, _f) == x and has(r, _g) == y)
          for x, y in ((True, True), (True, False), (False, True), (False, False))]
    assert _n == [16, 15, 15, 11], (_f, _g, _n)


# ---------------------------------------------------------------------- helpers
def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / float(len(xs)) if xs else None


def r4(x):
    return None if x is None else round(x, 4)


def fmt(x, nd=4, sign=False):
    if x is None:
        return 'n/a'
    s = ('%+.' + str(nd) + 'f') if sign else ('%.' + str(nd) + 'f')
    return (s % x).replace('-', '−')


def ranks(xs):
    idx = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(idx):
        j = i
        while j + 1 < len(idx) and xs[idx[j + 1]] == xs[idx[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            r[idx[k]] = avg
        i = j + 1
    return r


def pearson(a, b):
    n = len(a)
    if n < 2:
        return None
    ma, mb = sum(a) / float(n), sum(b) / float(n)
    sab = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    saa = sum((x - ma) ** 2 for x in a)
    sbb = sum((y - mb) ** 2 for y in b)
    if saa == 0 or sbb == 0:
        return None
    return sab / math.sqrt(saa * sbb)


def spearman(a, b):
    """Spearman rho with average ranks for ties (Pearson on the ranks)."""
    return pearson(ranks(a), ranks(b))


def quantile(xs, p, method):
    xs = sorted(xs)
    n = len(xs)
    if method == 7:      # linear, (n-1)p: numpy/R default
        h = (n - 1) * p
    else:                # method 6: (n+1)p, Minitab/SPSS "exclusive"
        h = (n + 1) * p - 1
    h = min(max(h, 0.0), n - 1.0)
    lo = int(math.floor(h))
    hi = min(lo + 1, n - 1)
    return xs[lo] + (h - lo) * (xs[hi] - xs[lo])


def iqr(xs, method):
    return quantile(xs, 0.75, method) - quantile(xs, 0.25, method)


def load_json(path):
    try:
        with open(path) as fh:
            return json.load(fh), None
    except Exception as exc:  # partially written record, etc.
        return None, '%s: %s' % (type(exc).__name__, exc)


def parent_dir_name(pair_dir):
    p = (pair_dir or '').rstrip('/')
    return os.path.basename(os.path.dirname(p))


def git_info(r):
    g = r.get('git')
    if isinstance(g, dict):
        head = g.get('head') or ''
        dirty = bool(g.get('dirty'))
        paths = g.get('dirty_paths') or []
    else:
        head = str(g or '')
        dirty = '+dirty' in head
        paths = []
    code = [p for p in paths if not (p.startswith('results/') or p.startswith('runs/'))]
    return head, dirty, paths, code


def output_sha(r, prefix):
    for o in r.get('outputs') or []:
        if os.path.basename(o.get('path', '')).startswith(prefix):
            return o.get('sha256')
    return None


# ----------------------------------------------------------------- record scan
NOTE_RE = re.compile(r'(?:^|\| )(G\d+) stage (\d) row ([A-Z]\d*|F[01]{6}):')


def scan_records():
    out = {'g7': [], 'unreadable': [], 'ref_c': [], 'ref_b': [], 'g5_c0_s1': [],
           'g5_b0_s1': [], 'g5_c_s2': [], 'n_files': 0}
    for path in sorted(glob.glob(os.path.join(RUNS, '*', 'record.json'))):
        out['n_files'] += 1
        r, err = load_json(path)
        run_dir = os.path.basename(os.path.dirname(path))
        if r is None:
            out['unreadable'].append({'run_dir': run_dir, 'error': err})
            continue
        kind = r.get('kind')
        pair = r.get('pair')
        if pair not in PAIR_BY_NAME:
            continue
        note = r.get('note') or ''
        mnote = NOTE_RE.search(note)
        row_field = r.get('ablation_row')
        if kind in KIND.values():
            is_g7 = (isinstance(row_field, str) and re.match(r'^F[01]{6}$', row_field)) or \
                (mnote is not None and mnote.group(1) == 'G7')
            if is_g7:
                out['g7'].append((path, r))
                continue
            if mnote and mnote.group(1) == 'G5':
                row = row_field or mnote.group(3)
                stage = mnote.group(2)
                if kind == KIND['C'] and stage == '2' and row in FIVE_TO_G5.values():
                    out['g5_c_s2'].append(r)
                elif kind == KIND['C'] and stage == '1' and row == 'C0':
                    out['g5_c0_s1'].append(r)
                elif kind == KIND['B'] and stage == '1' and row == 'B0':
                    out['g5_b0_s1'].append(r)
            continue
        if parent_dir_name(r.get('pair_dir')) != 'sweep_nominal':
            continue
        if kind == 'ours_composite_centrality':
            out['ref_c'].append(r)
        elif kind == 'adv_gd_w_control' and r.get('arm') == 'B':
            out['ref_b'].append(r)
    return out


def cell_from_record(path, r):
    """Flatten one G7 record into a cell; collect reasons it is invalid."""
    side = 'C' if r.get('kind') == KIND['C'] else 'B'
    note = r.get('note') or ''
    mnote = NOTE_RE.search(note)
    row_field = r.get('ablation_row')
    row_note = mnote.group(3) if mnote else None
    row = row_field if isinstance(row_field, str) and re.match(r'^F[01]{6}$', row_field) \
        else row_note
    invalid, flags = [], []
    if row_field and row_note and row_field != row_note:
        invalid.append('ablation_row %s != note row %s' % (row_field, row_note))
    if not mnote or mnote.group(1) != 'G7':
        flags.append('note does not start with "G7 stage 2 row F..."')
    elif mnote.group(2) != '2':
        invalid.append('stage %s, not 2' % mnote.group(2))
    if row is None or row not in ROWS:
        invalid.append('row %r is not one of the 57 F rows' % row)
    m = r.get('metrics') or {}
    beta, pseed = PAIR_BY_NAME[r['pair']]
    rb = r.get('beta_nominal', r.get('beta'))
    if rb is not None and abs(float(rb) - beta) > 1e-9:
        invalid.append('beta %s != pair name beta %s' % (rb, beta))
    ps = r.get('pair_seed', (r.get('pair_stats') or {}).get('seed'))
    if ps is not None and int(ps) != pseed:
        invalid.append('pair seed %s != pair name seed %s' % (ps, pseed))
    if r.get('status_exit') != 'ok':
        invalid.append('status_exit %r' % r.get('status_exit'))
    if r.get('dataset') != 'hepth':
        invalid.append('dataset %r' % r.get('dataset'))
    if r.get('phases') != '123':
        invalid.append('phases %r (stage 2 needs 123)' % r.get('phases'))
    if parent_dir_name(r.get('pair_dir')) != 'sweep_nominal':
        invalid.append('pair_dir %r not under runs/sweep_nominal' % r.get('pair_dir'))
    head, dirty, dpaths, dcode = git_info(r)
    if not head.startswith(EXPECTED_COMMIT):
        invalid.append('commit %s, not %s' % (head, EXPECTED_COMMIT))
    if dcode:
        invalid.append('dirty tree with code paths: %s' % ', '.join(dcode[:5]))
    elif dirty:
        flags.append('dirty tree, data paths only (%d)' % len(dpaths))
    env = r.get('env') or {}
    cuda = (env.get('cuda') or {}).get('available')
    if side == 'B':
        if cuda is not True:
            invalid.append('side B with env.cuda.available %r' % cuda)
        if r.get('w0_uses_ground_truth') is not False:
            invalid.append('w0_uses_ground_truth %r' % r.get('w0_uses_ground_truth'))
        if r.get('arm') != 'B':
            invalid.append('arm %r' % r.get('arm'))
        if r.get('gae_seed') != 0:
            invalid.append('gae_seed %r' % r.get('gae_seed'))
    rec_feats = r.get('features') if side == 'C' else \
        (r.get('seed_file_meta') or {}).get('features')
    if row in ROWS:
        if rec_feats is None:
            flags.append('features not listed in record')
        elif list(rec_feats) != row_feats(row):
            invalid.append('record features %s != mask features %s' % (rec_feats, row_feats(row)))
    found, correct = m.get('anchors_found'), m.get('anchors_correct')
    chi, matchable = m.get('chi'), r.get('matchable_nodes')
    for k, v in (('anchors_found', found), ('anchors_correct', correct), ('chi', chi),
                 ('correct', m.get('correct')), ('matchable_nodes', matchable)):
        if v is None:
            invalid.append('%s missing' % k)
    sf = sc = None
    if side == 'B':
        sf, sc = m.get('seed_anchors_found'), m.get('seed_anchors_correct')
        if sf is None or sc is None:
            invalid.append('seed anchors missing')
    # self-checks: chi = correct / matchable_nodes; precision = correct / found
    checks = []
    if chi is not None and m.get('correct') is not None and matchable:
        rc = m['correct'] / float(matchable)
        if abs(rc - chi) > 1e-12:
            checks.append('chi %r != correct/matchable %r' % (chi, rc))
    if found is not None and correct is not None:
        p = m.get('anchor_precision')
        rp = (correct / float(found)) if found else 0.0
        if p is None or abs(p - rp) > 1e-12:
            checks.append('anchor_precision %r != correct/found %r' % (p, rp))
        if correct > found:
            checks.append('anchors correct > found')
    if side == 'B' and sf is not None and sc is not None:
        p = m.get('seed_anchor_precision')
        rp = (sc / float(sf)) if sf else 0.0
        if p is None or abs(p - rp) > 1e-12:
            checks.append('seed_anchor_precision %r != correct/found %r' % (p, rp))
    if side == 'B' and m.get('ignited') is not None and chi is not None:
        if bool(m['ignited']) != (chi >= IGN):
            flags.append('record "ignited"=%r but chi %.4f (G7 threshold 0.10)'
                         % (m['ignited'], chi))
    if checks:
        invalid.extend('SELF-CHECK: ' + c for c in checks)
        SELF_CHECK_FAILURES.append({'run_id': r.get('run_id'), 'checks': checks})
    return {
        'side': side, 'row': row, 'features': ','.join(row_feats(row)) if row in ROWS else '',
        'size': row_size(row) if row in ROWS else None, 'beta': beta, 'pair_seed': pseed,
        'pair': r['pair'], 'found': found, 'correct': correct,
        'wrong': (found - correct) if found is not None and correct is not None else None,
        'precision': (correct / float(found)) if found else (0.0 if found == 0 else None),
        'chi': chi, 'gamma': m.get('gamma'), 'mapped': m.get('mapped'),
        'map_correct': m.get('correct'), 'matchable': matchable,
        'ignites': (chi >= IGN) if chi is not None else None,
        'seeds_found': sf, 'seeds_correct': sc,
        'seeds_wrong': (sf - sc) if sf is not None and sc is not None else None,
        'seeds_precision': (sc / float(sf)) if sf else (0.0 if sf == 0 else None),
        'run_id': r.get('run_id'), 'host': env.get('host'), 'seconds': r.get('seconds'),
        'started_utc': r.get('started_utc') or '', 'git_head': head, 'dirty': dirty,
        'cuda': cuda, 'status_exit': r.get('status_exit'),
        'anchors_sha': output_sha(r, 'anchors_'),
        'seed_file_sha': r.get('seed_file_sha256'),
        'invalid': invalid, 'flags': flags, 'record_path': path,
    }


def ref_cell(r):
    m = r.get('metrics') or {}
    return {'run_id': r.get('run_id'), 'started_utc': r.get('started_utc') or '',
            'status_exit': r.get('status_exit'), 'git': git_info(r)[0],
            'pair_dir': r.get('pair_dir'), 'phases': r.get('phases'),
            'found': m.get('anchors_found'), 'correct': m.get('anchors_correct'),
            'chi': m.get('chi'), 'seeds_found': m.get('seed_anchors_found'),
            'seeds_correct': m.get('seed_anchors_correct'),
            'gae_seed': r.get('gae_seed', r.get('seed')), 'note': (r.get('note') or '')[:90],
            'anchors_sha': output_sha(r, 'anchors_')}


def pick_refs(records, name, need_chi=True, extra=None):
    """One reference record per pair: the latest ok record with chi; list all."""
    by_pair = collections.defaultdict(list)
    for r in records:
        if extra and not extra(r):
            continue
        by_pair[r['pair']].append(ref_cell(r))
    chosen, candidates = {}, {}
    for p in PAIR_BY_NAME:
        cands = sorted(by_pair.get(p, []), key=lambda c: (c['started_utc'], c['run_id']))
        candidates[p] = cands
        ok = [c for c in cands if c['status_exit'] == 'ok' and
              (c['chi'] is not None or not need_chi)]
        if ok:
            chosen[p] = dict(ok[-1])
            chosen[p]['why'] = ('only candidate' if len(cands) == 1 else
                                'latest of %d ok candidates' % len(ok))
    return {'name': name, 'chosen': chosen, 'candidates': candidates}


# --------------------------------------------------------------------- logs
C_DONE = re.compile(r'^(F[01]{6}) done in (\d+)s  anchors (\S+)/(\S+)  candidate recall '
                    r'(\S+)  chi (\S+)  record (\S+)')
B_DONE = re.compile(r'^(F[01]{6}) done in (\d+)s  seeds (\S+)/(\S+)  final anchors '
                    r'(\S+)/(\S+)  chi (\S+)  record (\S+)')
START = re.compile(r'^=== (F[01]{6}): ')
LOGNAME = re.compile(r'g7_h_([cb])_(\d{8}T\d{6}Z)_(\d+)_(\d+)\.out$')


def _num(s):
    try:
        return float(s) if s not in ('None', 'nan') else None
    except ValueError:
        return None


def scan_logs():
    logs = []
    for path in sorted(glob.glob(os.path.join(LOGS, 'g7_h_*.out'))):
        mm = LOGNAME.search(os.path.basename(path))
        if not mm:
            continue
        side = mm.group(1).upper()
        task = int(mm.group(4))
        entry = {'path': path, 'side': side, 'stamp': mm.group(2), 'job': mm.group(3),
                 'task': task, 'pair': pair_name(BETAS[task // 3], task % 3) if task < 15
                 else None, 'done': [], 'started': [], 'abort': [], 'traceback': 0,
                 'failed_rows': [], 'warnings': [], 'node': None, 'finished': False,
                 'cuda_device': None}
        try:
            with open(path, errors='replace') as fh:
                lines = fh.read().splitlines()
        except Exception as exc:
            entry['error'] = str(exc)
            logs.append(entry)
            continue
        for ln in lines:
            s = ln.strip()
            if s.startswith('Node    :'):
                entry['node'] = s.split(':', 1)[1].strip()
            if s.startswith('CUDA device:'):
                entry['cuda_device'] = s.split(':', 1)[1].strip()
            ms = START.match(s)
            if ms:
                entry['started'].append(ms.group(1))
            mc = C_DONE.match(s) if side == 'C' else B_DONE.match(s)
            if mc:
                g = mc.groups()
                if side == 'C':
                    entry['done'].append({'row': g[0], 'secs': int(g[1]), 'correct': _num(g[2]),
                                          'found': _num(g[3]), 'chi': _num(g[5]),
                                          'run_id': g[6]})
                else:
                    entry['done'].append({'row': g[0], 'secs': int(g[1]),
                                          'seeds_correct': _num(g[2]), 'seeds_found': _num(g[3]),
                                          'correct': _num(g[4]), 'found': _num(g[5]),
                                          'chi': _num(g[6]), 'run_id': g[7]})
            if 'ABORT' in s:
                entry['abort'].append(s)
            if s.startswith('Traceback'):
                entry['traceback'] += 1
            if s.startswith('FAILED rows'):
                entry['failed_rows'].append(s)
            if s.startswith('WARNING'):
                entry['warnings'].append(s)
            if re.match(r'^Task \d+ done:', s):
                entry['finished'] = True
        done_rows = set(d['row'] for d in entry['done'])
        entry['started_not_done'] = [r for r in entry['started'] if r not in done_rows]
        entry['in_progress'] = (entry['started_not_done'][-1:]
                                if entry['started_not_done'] and not entry['finished']
                                and entry['started'] and entry['started'][-1] not in done_rows
                                else [])
        entry['lost_rows'] = [r for r in entry['started_not_done'] if r not in entry['in_progress']]
        logs.append(entry)
    return logs


# ---------------------------------------------------------------------- main
def main():
    scan = scan_records()
    # ---- G7 cells, validity, duplicates
    all_cells = [cell_from_record(p, r) for p, r in scan['g7']]
    groups = collections.defaultdict(list)
    for c in all_cells:
        groups[(c['side'], c['row'], c['pair'])].append(c)
    cells = {'C': {}, 'B': {}}
    duplicates = []
    for key, cs in groups.items():
        cs = sorted(cs, key=lambda c: (c['started_utc'], c['run_id']))
        valid = [c for c in cs if not c['invalid']]
        if len(cs) > 1:
            duplicates.append({'side': key[0], 'row': key[1], 'pair': key[2],
                               'records': [(c['run_id'], 'valid' if not c['invalid'] else
                                            'invalid: ' + '; '.join(c['invalid'])) for c in cs],
                               'used': valid[-1]['run_id'] if valid else None})
        if valid and key[1] in ROWS:
            c = valid[-1]
            cells[key[0]][(c['row'], c['beta'], c['pair_seed'])] = c
    invalid = [{'side': c['side'], 'row': c['row'], 'pair': c['pair'], 'run_id': c['run_id'],
                'reasons': c['invalid']} for c in all_cells if c['invalid']]

    def cell(side, row, beta, seed):
        return cells[side].get((row, beta, seed))

    # ---- inventory
    inventory = {'record_files_scanned': scan['n_files'], 'unreadable': scan['unreadable'],
                 'g7_records_total': len(all_cells), 'invalid': invalid,
                 'duplicates': duplicates, 'self_check_failures': SELF_CHECK_FAILURES,
                 'sides': {}}
    for side in SIDES:
        sc = [c for c in all_cells if c['side'] == side]
        used = list(cells[side].values())
        per_pair = {}
        for b, s in PAIRS:
            have = [r for r in ROWS if cell(side, r, b, s)]
            per_pair[pair_name(b, s)] = {'valid': len(have),
                                         'missing': [r for r in ROWS if r not in have]}
        hosts = collections.Counter(c['host'] for c in used)
        inventory['sides'][side] = {
            'expected': 855, 'valid_cells': len(used), 'records': len(sc),
            'invalid_records': sum(1 for c in sc if c['invalid']),
            'not_ok': sum(1 for c in sc if c['status_exit'] != 'ok'),
            'wrong_commit': sum(1 for c in sc if not c['git_head'].startswith(EXPECTED_COMMIT)),
            'dirty': sum(1 for c in sc if c['dirty']),
            'dirty_code': sum(1 for c in sc if any(x.startswith('dirty tree with code')
                                                   for x in c['invalid'])),
            'cuda_false': sum(1 for c in sc if c['cuda'] is not True) if side == 'B' else None,
            'flags': collections.Counter(f for c in sc for f in c['flags']),
            'hosts': dict(hosts), 'seconds_total': sum(c['seconds'] or 0 for c in used),
            'seconds_total_all_records': sum(c['seconds'] or 0 for c in sc),
            'per_beta_valid': dict((str(b), sum(1 for c in used if c['beta'] == b)) for b in BETAS),
            'per_pair': per_pair,
        }

    # ---- logs and cross-check against records
    logs = scan_logs()
    by_run = dict((c['run_id'], c) for c in all_cells)
    log_mismatch, log_no_record = [], []
    for lg in logs:
        for d in lg['done']:
            c = by_run.get(d['run_id'])
            if c is None:
                log_no_record.append({'log': os.path.basename(lg['path']), 'row': d['row'],
                                      'run_id': d['run_id']})
                continue
            diffs = []
            if c['row'] != d['row'] or c['pair'] != lg['pair'] or c['side'] != lg['side']:
                diffs.append('row/pair/side %s/%s/%s vs log %s/%s/%s' % (
                    c['row'], c['pair'], c['side'], d['row'], lg['pair'], lg['side']))
            for k in ('found', 'correct', 'seeds_found', 'seeds_correct'):
                if k in d and (c[k] is None or d[k] is None or int(d[k]) != c[k]):
                    diffs.append('%s rec %s log %s' % (k, c[k], d[k]))
            if c['chi'] is None or d['chi'] is None or abs(c['chi'] - d['chi']) > 1e-12:
                diffs.append('chi rec %s log %s' % (c['chi'], d['chi']))
            if diffs:
                log_mismatch.append({'run_id': d['run_id'], 'diffs': diffs})
    n_log_done = sum(len(lg['done']) for lg in logs)
    logs_summary = {
        'files': len(logs), 'done_lines': n_log_done, 'mismatch_with_record': log_mismatch,
        'done_lines_without_record': log_no_record,
        'tasks': [dict((k, lg[k]) for k in ('side', 'job', 'task', 'pair', 'node', 'finished',
                                            'cuda_device', 'abort', 'traceback', 'failed_rows',
                                            'warnings', 'in_progress', 'lost_rows'))
                  for lg in logs],
    }
    for lg in logs:
        lg_n = len(lg['done'])
        logs_summary['tasks'][logs.index(lg)]['rows_done'] = lg_n

    # ---- reference records for prediction (1)
    ref_c = pick_refs(scan['ref_c'], 'default C (kind ours_composite_centrality, '
                      'pair_dir runs/sweep_nominal)')
    ref_b = pick_refs(scan['ref_b'], 'default arm B (kind adv_gd_w_control, arm B, GAE seed 0, '
                      'pair_dir runs/sweep_nominal)',
                      extra=lambda r: r.get('gae_seed', r.get('seed')) == 0 and
                      r.get('phases', '123') == '123')
    alt_c0 = pick_refs(scan['g5_c0_s1'], 'G5 stage 1 row C0 (anchors only, no chi)',
                       need_chi=False)
    alt_b0 = pick_refs(scan['g5_b0_s1'], 'G5 stage 1 row B0 (seeds and final anchors, no chi)',
                       need_chi=False)
    g5rows = {}
    g5_dups = []
    for g5row in FIVE_TO_G5.values():
        recs = [r for r in scan['g5_c_s2'] if (r.get('ablation_row') or
                                               NOTE_RE.search(r.get('note', '')).group(3)) == g5row]
        g5rows[g5row] = pick_refs(recs, 'G5 stage 2 row %s' % g5row)
        for p, cands in g5rows[g5row]['candidates'].items():
            if len(cands) > 1:
                g5_dups.append({'row': g5row, 'pair': p, 'run_ids': [c['run_id'] for c in cands],
                                'used': g5rows[g5row]['chosen'].get(p, {}).get('run_id')})

    # ---- row values
    METRICS = ['chi', 'found', 'correct', 'wrong', 'precision', 'gamma']
    BMETRICS = METRICS + ['seeds_found', 'seeds_correct', 'seeds_wrong', 'seeds_precision']

    def row_value(side, row, beta):
        cs = [cell(side, row, beta, s) for s in PAIR_SEEDS]
        cs = [c for c in cs if c]
        d = {'n': len(cs), 'complete': len(cs) == 3}
        for k in (BMETRICS if side == 'B' else METRICS):
            d[k] = mean([c[k] for c in cs]) if cs else None
        d['ign'] = sum(1 for c in cs if c['ignites']) if cs else None
        return d

    RV = dict((side, dict((b, dict((r, row_value(side, r, b)) for r in ROWS)) for b in BETAS))
              for side in SIDES)

    def complete_rows(side, b, rows=ROWS):
        return [r for r in rows if RV[side][b][r]['complete']]

    def all_complete(side, b, rows=ROWS):
        return all(RV[side][b][r]['complete'] for r in rows)

    # ---- (i) main effects
    def main_effect(side, b, f, metric):
        w = [RV[side][b][r][metric] for r in complete_rows(side, b) if has(r, f)]
        wo = [RV[side][b][r][metric] for r in complete_rows(side, b) if not has(r, f)]
        mw, mwo = mean(w), mean(wo)
        return {'value': (mw - mwo) if mw is not None and mwo is not None else None,
                'n_with': len(w), 'n_without': len(wo),
                'complete': len(w) == 31 and len(wo) == 26}

    ME_METRICS = {'C': ['chi', 'correct', 'wrong', 'ign'],
                  'B': ['chi', 'correct', 'wrong', 'ign', 'seeds_correct', 'seeds_wrong']}
    main_effects = dict((side, dict((str(b), dict((f, dict((mt, main_effect(side, b, f, mt))
                                                           for mt in ME_METRICS[side]))
                                                  for f in FEATURES)) for b in BETAS))
                        for side in SIDES)

    # ---- (ii) interactions
    def interaction(side, b, f, g):
        def m(x, y):
            return mean([RV[side][b][r]['chi'] for r in complete_rows(side, b)
                         if has(r, f) == x and has(r, g) == y])
        cnt = [sum(1 for r in complete_rows(side, b) if has(r, f) == x and has(r, g) == y)
               for x, y in ((True, True), (True, False), (False, True), (False, False))]
        vals = [m(True, True), m(True, False), m(False, True), m(False, False)]
        v = None if None in vals else (vals[0] - vals[1]) - (vals[2] - vals[3])
        return {'value': v, 'm_fg': vals[0], 'm_f_notg': vals[1], 'm_notf_g': vals[2],
                'm_notf_notg': vals[3], 'n': cnt, 'complete': cnt == [16, 15, 15, 11]}

    interactions = dict((side, dict((str(b), dict(('%s x %s' % (f, g), interaction(side, b, f, g))
                                                  for f, g in FPAIRS)) for b in BETAS))
                        for side in SIDES)

    # ---- (iii) best and worst per size
    def order_key(side, b):
        def k(r):
            v = RV[side][b][r]
            return (v['chi'] if v['chi'] is not None else -1e9,
                    v['precision'] if v['precision'] is not None else -1e9, r[1:])
        return k

    def ordered(side, b, rows):
        return sorted(rows, key=order_key(side, b), reverse=True)

    def best_worst(side, b, rows):
        cr = complete_rows(side, b, rows)
        if not cr:
            return {'best': None, 'worst': None, 'complete': False, 'n': 0}
        o = ordered(side, b, cr)
        tie_best = len(o) > 1 and RV[side][b][o[0]]['chi'] == RV[side][b][o[1]]['chi']
        tie_worst = len(o) > 1 and RV[side][b][o[-1]]['chi'] == RV[side][b][o[-2]]['chi']
        return {'best': o[0], 'best_chi': RV[side][b][o[0]]['chi'],
                'best_ign': RV[side][b][o[0]]['ign'],
                'worst': o[-1], 'worst_chi': RV[side][b][o[-1]]['chi'],
                'worst_ign': RV[side][b][o[-1]]['ign'],
                'tie_on_chi_best': tie_best, 'tie_on_chi_worst': tie_worst,
                'complete': len(cr) == len(rows), 'n': len(cr), 'n_expected': len(rows)}

    best_per_size = dict((side, dict((str(b), dict((str(k), best_worst(
        side, b, [r for r in ROWS if row_size(r) == k])) for k in (2, 3, 4, 5, 6)))
        for b in BETAS)) for side in SIDES)
    amb('iii_ties', 'Table G7.S6 (iii): the worst row is taken as the last row of the same '
        'ordering (mean chi, then mean precision, then mask, all descending), so a tie for worst '
        'goes to the lower precision, then the lower mask. Side B ties use the precision of the '
        'final anchors (not the seeds). The JSON flags every case where a tie on mean chi '
        'actually decided best or worst (tie_on_chi_best / tie_on_chi_worst).')

    # ---- (iv) Spearman
    def spear_block(cs, prefix=''):
        chi = [c['chi'] for c in cs]
        out = {}
        for k in ('wrong', 'correct', 'precision', 'found'):
            out[k] = spearman(chi, [c[prefix + k] for c in cs]) if len(cs) >= 2 else None
        return out

    def spearman_at(side, b, rows=ROWS):
        all_b = [cell(side, r, b, s) for r in rows for s in PAIR_SEEDS]
        present = [c for c in all_b if c]
        ign = [c for c in present if c['ignites']]
        complete = len(present) == len(all_b)
        d = {'n_ignite': len(ign), 'n_cells': len(present), 'n_expected': len(all_b),
             'complete': complete, 'computed': len(ign) >= 10}
        if len(ign) >= 10:
            if side == 'C':
                d['anchors'] = spear_block(ign)
            else:
                d['seeds'] = spear_block(ign, 'seeds_')
                d['final'] = spear_block(ign)
        # "number found nearly fixed": range under 20% of its mean
        for lab, pre in ((('anchors', ''),) if side == 'C' else (('seeds', 'seeds_'),
                                                                 ('final', ''))):
            fi = [c[pre + 'found'] for c in ign]
            fr = [RV[side][b][r][pre + 'found'] for r in complete_rows(side, b, rows)]
            d['found_spread_' + lab] = {
                'igniting_cells': ((max(fi) - min(fi)) / mean(fi)) if fi and mean(fi) else None,
                'row_means_all_rows': ((max(fr) - min(fr)) / mean(fr)) if fr and mean(fr) else None}
        return d

    spear = dict((side, dict((str(b), spearman_at(side, b)) for b in BETAS)) for side in SIDES)
    distinct_rows = [r for r in ROWS if r not in EGO_TO_DEG]
    spear_posthoc = dict((side, dict((str(b), spearman_at(side, b, distinct_rows)) for b in BETAS))
                         for side in SIDES)
    amb('iv_found_fixed', '"range under 20% of its mean" (How the outcomes will be read): the '
        'range of anchors found is computed two ways, over the igniting cells used for rho and '
        'over the row means of all 57 rows at that beta; both are reported.')

    # ---- (v) spread
    def spread(side, b, s):
        vals = [cell(side, r, b, s)['chi'] for r in ROWS if cell(side, r, b, s)]
        if not vals:
            return {'n': 0, 'complete': False}
        return {'n': len(vals), 'complete': len(vals) == 57, 'min': min(vals), 'max': max(vals),
                'range': max(vals) - min(vals), 'iqr': iqr(vals, 7), 'iqr_type6': iqr(vals, 6)}

    spreads = dict((side, dict((pair_name(b, s), spread(side, b, s)) for b, s in PAIRS))
                   for side in SIDES)
    amb('v_iqr', 'Interquartile range: the entry does not name a quantile rule. Primary: '
        'linear interpolation on (n-1)p (numpy/R type 7; with n = 57 it is the 15th and 43rd '
        'sorted values exactly). Alternative: type 6, (n+1)p. Verdicts of (5) are computed with '
        'both and flagged if they differ.')

    # ------------------------------------------------------------ predictions
    V = {}

    def verdict(key, v, **kw):
        d = {'verdict': v}
        d.update(kw)
        V[key] = d
        return d

    def cmp_ref(new, ref, fields, chi4=True):
        diffs = []
        for f in fields:
            a, b2 = new.get(f), ref.get(f)
            if a is None or b2 is None:
                diffs.append('%s: G7 %s ref %s' % (f, a, b2))
            elif f == 'chi':
                if (round(a, 4) != round(b2, 4)) if chi4 else (a != b2):
                    diffs.append('chi: G7 %.6f ref %.6f' % (a, b2))
            elif a != b2:
                diffs.append('%s: G7 %s ref %s' % (f, a, b2))
        return diffs

    def check_pairs(side, row, refs, fields, label):
        per, npass, nmiss = {}, 0, 0
        for b, s in PAIRS:
            p = pair_name(b, s)
            c = cell(side, row, b, s)
            ref = refs['chosen'].get(p)
            if c is None or ref is None:
                per[p] = {'status': 'missing', 'g7': c and c['run_id'],
                          'ref': ref and ref['run_id']}
                nmiss += 1
                continue
            d = cmp_ref(c, ref, fields)
            exact = (c['chi'] == ref['chi'])
            per[p] = {'status': 'pass' if not d else 'fail', 'diffs': d, 'g7': c['run_id'],
                      'ref': ref['run_id'], 'chi_exact_equal': exact,
                      'g7_values': dict((f, c[f]) for f in fields),
                      'ref_values': dict((f, ref[f]) for f in fields)}
            npass += not d
        nfail = 15 - npass - nmiss
        return {'label': label, 'pass': npass, 'fail': nfail, 'missing': nmiss, 'per_pair': per,
                'verdict': 'fails' if nfail else ('incomplete' if nmiss else 'holds')}

    c1a_c = check_pairs('C', DEFAULT_ROW, ref_c, ['found', 'correct', 'chi'],
                        'F111111 = default C record')
    c1a_b = check_pairs('B', DEFAULT_ROW, ref_b, ['found', 'correct', 'chi', 'seeds_found',
                                                  'seeds_correct'], 'F111111 = default arm-B record')
    c1a_c0s1 = check_pairs('C', DEFAULT_ROW, alt_c0, ['found', 'correct'],
                           'info: F111111 anchors = G5 stage 1 C0')
    c1a_b0s1 = check_pairs('B', DEFAULT_ROW, alt_b0, ['found', 'correct', 'seeds_found',
                                                      'seeds_correct'],
                           'info: F111111 seeds and final anchors = G5 stage 1 B0')
    c1b = {}
    for frow, g5row in FIVE_TO_G5.items():
        c1b[frow] = check_pairs('C', frow, g5rows[g5row], ['found', 'correct', 'chi'],
                                '%s = G5 stage 2 %s' % (frow, g5row))

    def agg(vs):
        vs = list(vs)
        return 'fails' if 'fails' in vs else ('incomplete' if 'incomplete' in vs else 'holds')

    # (1c) twins
    def list_diff(a, e, key):
        """Number of lines in only one of the two output files (anchors, seeds)."""
        out = {}
        for c in (a, e):
            rec, _ = load_json(c['record_path'])
            paths = []
            for o in (rec or {}).get('outputs') or []:
                if os.path.basename(o.get('path', '')).startswith(key):
                    paths.append(o['path'])
            if key == 'seed_file' and rec and rec.get('seed_file'):
                paths = [rec['seed_file']]
            if not paths:
                return None
            pth = paths[0] if os.path.isabs(paths[0]) else os.path.join(REPO, paths[0])
            try:
                with open(pth) as fh:
                    out[id(c)] = set(ln.strip() for ln in fh if ln.strip() and
                                     not ln.startswith('#'))
            except Exception:
                return None
        sa, se = out[id(a)], out[id(e)]
        return {'only_degree_row': sorted(sa - se)[:5], 'only_egonet_row': sorted(se - sa)[:5],
                'n_only_degree_row': len(sa - se), 'n_only_egonet_row': len(se - sa)}

    c1c = {}
    for side in SIDES:
        fields = ['found', 'correct', 'chi', 'mapped', 'map_correct'] + \
            (['seeds_found', 'seeds_correct'] if side == 'B' else [])
        per_pair, n_miss = {}, 0
        n_counts_fail = n_lists_fail = n_both_ok = fails4 = 0
        for b, s in PAIRS:
            p = pair_name(b, s)
            st = {'pass': 0, 'fail': [], 'missing': 0, 'counts_fail': 0}
            for d_row, e_row in TWINS:
                a, e = cell(side, d_row, b, s), cell(side, e_row, b, s)
                if not a or not e:
                    st['missing'] += 1
                    n_miss += 1
                    continue
                cdiff = ['%s %s vs %s' % (f, a[f], e[f]) for f in fields if a[f] != e[f]]
                if round(a['chi'], 4) != round(e['chi'], 4) or a['found'] != e['found'] or \
                        a['correct'] != e['correct']:
                    fails4 += 1
                ldiff = []
                for k, fk in (('anchors_sha', 'anchors_'), ('seed_file_sha', 'seed_file')):
                    if a[k] and e[k] and a[k] != e[k]:
                        ld = list_diff(a, e, fk)
                        ldiff.append('%s list differs%s' % (
                            'anchor' if fk == 'anchors_' else 'seed',
                            '' if ld is None else ' (%d only in %s: %s; %d only in %s: %s)' % (
                                ld['n_only_degree_row'], d_row, ld['only_degree_row'],
                                ld['n_only_egonet_row'], e_row, ld['only_egonet_row'])))
                if cdiff:
                    n_counts_fail += 1
                    st['counts_fail'] += 1
                if ldiff:
                    n_lists_fail += 1
                if cdiff or ldiff:
                    st['fail'].append({'rows': [d_row, e_row], 'diffs': cdiff + ldiff,
                                       'counts_and_chi_equal': not cdiff})
                else:
                    st['pass'] += 1
                    n_both_ok += 1
            st['status'] = 'fail' if st['fail'] else ('missing' if st['missing'] else 'pass')
            st['status_counts'] = 'fail' if st['counts_fail'] else (
                'missing' if st['missing'] else 'pass')
            per_pair[p] = st
        c1c[side] = {'twin_cells_pass': n_both_ok,
                     'twin_cells_fail': sum(len(v['fail']) for v in per_pair.values()),
                     'twin_cells_counts_fail': n_counts_fail, 'twin_cells_list_fail': n_lists_fail,
                     'twin_cells_missing': n_miss, 'twin_cells_expected': 225,
                     'pairs_pass': sum(1 for v in per_pair.values() if v['status'] == 'pass'),
                     'pairs_fail': sum(1 for v in per_pair.values() if v['status'] == 'fail'),
                     'pairs_pass_counts': sum(1 for v in per_pair.values()
                                              if v['status_counts'] == 'pass'),
                     'fail_cells_loose_reading': fails4, 'per_pair': per_pair,
                     'verdict': 'fails' if (n_counts_fail or n_lists_fail) else (
                         'incomplete' if n_miss else 'holds'),
                     'verdict_counts_and_chi': 'fails' if n_counts_fail else (
                         'incomplete' if n_miss else 'holds')}
    amb('1c_equal', '(1c) "the same anchors and the same chi". Strict reading (verdict): the '
        'same anchor list (anchor-file content; side B also the seed file) and exactly equal '
        'found, correct, chi, mapped, correct mapped (side B also seeds found/correct). This is '
        'how G5 prediction (2), the ground of (1c), was read ("the same anchor list"). '
        'Counts reading (verdict_counts_and_chi): the numbers only, as (1a) words it. Loose '
        'reading (found, correct, chi to 4 decimals): fail_cells_loose_reading.')
    amb('1a_chi', '(1a)/(1b) compare chi to 4 decimals as the entry says (round(x, 4)); exact '
        'equality is reported per pair (chi_exact_equal).')
    verdict('1a', agg([c1a_c['verdict'], c1a_b['verdict']]),
            side_C={'pass': c1a_c['pass'], 'fail': c1a_c['fail'], 'missing': c1a_c['missing']},
            side_B={'pass': c1a_b['pass'], 'fail': c1a_b['fail'], 'missing': c1a_b['missing']})
    verdict('1b', agg(v['verdict'] for v in c1b.values()),
            per_row=dict((k, {'pass': v['pass'], 'fail': v['fail'], 'missing': v['missing']})
                         for k, v in c1b.items()))
    verdict('1c', agg(c1c[s]['verdict'] for s in SIDES),
            reading_counts_and_chi=agg(c1c[s]['verdict_counts_and_chi'] for s in SIDES),
            per_side=dict((s, dict((k, c1c[s][k]) for k in (
                'twin_cells_pass', 'twin_cells_fail', 'twin_cells_counts_fail',
                'twin_cells_list_fail', 'twin_cells_missing', 'pairs_pass', 'pairs_pass_counts',
                'pairs_fail', 'fail_cells_loose_reading'))) for s in SIDES))

    # (2a)
    per = {}
    for b in BETAS:
        ms = {}
        comp = True
        for k in (2, 3, 4, 5, 6):
            rows_k = [r for r in ROWS if row_size(r) == k]
            ms[k] = mean([RV['C'][b][r]['correct'] for r in complete_rows('C', b, rows_k)])
            if k <= 5 and not all_complete('C', b, rows_k):
                comp = False
        ok = None if None in [ms[k] for k in (2, 3, 4, 5)] else \
            (ms[2] < ms[3] < ms[4] < ms[5])
        per[str(b)] = {'mean_correct_by_size': dict((str(k), ms[k]) for k in ms),
                       'complete': comp, 'holds': ok if comp else None, 'provisional': ok}
    vals = [per[str(b)]['holds'] for b in BETAS]
    if any(not per[str(b)]['complete'] for b in BETAS):
        v2a = 'incomplete'
    elif all(vals):
        v2a = 'holds'
    elif any(vals):
        v2a = 'holds in part'
    else:
        v2a = 'fails'
    verdict('2a', v2a, per_beta=per,
            note='strict 2 < 3 < 4 < 5 of the mean over rows of each size of the row-mean '
                 'correct anchors; size 6 shown for information')

    # count helpers
    def at_most(k_yes, n_unknown, limit):
        if k_yes > limit:
            return 'fails'
        return 'holds' if n_unknown == 0 else ('holds' if k_yes + n_unknown <= limit
                                               else 'incomplete')

    # (2b)
    two = [r for r in ROWS if row_size(r) == 2]
    cs = [cell('C', r, 0.3, s) for r in two for s in PAIR_SEEDS]
    k = sum(1 for c in cs if c and c['ignites'])
    miss = sum(1 for c in cs if not c)
    verdict('2b', at_most(k, miss, 22), igniting=k, missing=miss, of=45, limit=22)
    # (2c)
    rows14 = [r for r in two if r != 'F101000']
    assert len(rows14) == 14
    stat = {}
    for r in rows14:
        cs = [cell('C', r, 0.1, s) for s in PAIR_SEEDS]
        if any(c and not c['ignites'] for c in cs):
            stat[r] = 'no'
        elif all(cs):
            stat[r] = 'yes'
        else:
            stat[r] = 'unknown'
    yes = sum(1 for v in stat.values() if v == 'yes')
    unk = sum(1 for v in stat.values() if v == 'unknown')
    v2c = 'holds' if yes >= 7 else ('fails' if yes + unk < 7 else 'incomplete')
    verdict('2c', v2c, rows_3of3=yes, unknown=unk, of=14, need=7, per_row=stat)
    # (2d)
    cs = [cell('C', 'F101000', b, s) for b, s in PAIRS]
    kk = sum(1 for c in cs if c and c['ignites'])
    mi = sum(1 for c in cs if not c)
    verdict('2d', 'fails' if kk else ('incomplete' if mi else 'holds'), igniting=kk,
            missing=mi, of=15, chi=dict((pair_name(b, s), c and r4(c['chi']))
                                        for (b, s), c in zip(PAIRS, cs)))
    agg2 = [V[x]['verdict'] for x in ('2a', '2b', '2c', '2d')]

    # (3)
    def best_vs_default(b):
        d = RV['C'][b][DEFAULT_ROW]
        cr = complete_rows('C', b)
        if not d['complete']:
            return {'complete': False, 'default_chi': d['chi']}
        o = ordered('C', b, cr)
        best = o[0]
        above = [r for r in cr if RV['C'][b][r]['chi'] > d['chi']]
        return {'complete': len(cr) == 57, 'n_rows': len(cr), 'default_chi': d['chi'],
                'best': best, 'best_chi': RV['C'][b][best]['chi'],
                'margin': RV['C'][b][best]['chi'] - d['chi'], 'rows_above_default': above}
    b3 = dict((str(b), best_vs_default(b)) for b in (0.1, 0.2, 0.3))
    x = b3['0.2']
    if x.get('rows_above_default'):
        v3a = 'holds'
    elif x['complete']:
        v3a = 'fails'
    else:
        v3a = 'incomplete'
    verdict('3a', v3a, beta_0_2=x, note='some row has a higher mean chi than F111111 at beta 0.2')
    per = {}
    for b in ('0.1', '0.2', '0.3'):
        x = b3[b]
        if x.get('margin') is not None and x['margin'] >= 0.003:
            per[b] = 'holds'
        elif x['complete']:
            per[b] = 'fails'
        else:
            per[b] = 'incomplete'
    pv = list(per.values())
    v3b = ('incomplete' if 'incomplete' in pv else 'holds' if all(p == 'holds' for p in pv)
           else 'fails' if all(p == 'fails' for p in pv) else 'holds in part')
    verdict('3b', v3b, per_beta=per, detail=b3, threshold=0.003, lean=True)

    # (4)
    per = {}
    for b in ('0.1', '0.2', '0.3'):
        sp = spear['C'][b]
        if not sp['complete']:
            per[b] = {'status': 'incomplete', 'n_ignite_so_far': sp['n_ignite']}
        elif not sp['computed']:
            per[b] = {'status': 'not evaluable', 'n_ignite': sp['n_ignite']}
        else:
            a = sp['anchors']
            per[b] = {'status': 'computed', 'n_ignite': sp['n_ignite'], 'rho': a,
                      'wrong_le_-0.70': a['wrong'] is not None and a['wrong'] <= -0.70,
                      'precision_ge_+0.70': a['precision'] is not None and a['precision'] >= 0.70,
                      'abs_wrong_ge_abs_correct': (a['wrong'] is not None and a['correct'] is not None
                                                   and abs(a['wrong']) >= abs(a['correct'])),
                      'abs_wrong_gt_abs_correct': (a['wrong'] is not None and a['correct'] is not None
                                                   and abs(a['wrong']) > abs(a['correct']))}
    sts = [p['status'] for p in per.values()]
    comp = [b for b in per if per[b]['status'] == 'computed']

    def allv(key):
        if 'incomplete' in sts:
            return 'incomplete'
        if not comp:
            return 'not evaluable'
        ok = [per[b][key] for b in comp]
        return 'holds' if all(ok) else ('fails' if not any(ok) else 'holds in part')
    verdict('4a', allv('wrong_le_-0.70'), per_beta=per, betas_evaluated=comp,
            note='rho(chi, wrong) <= -0.70 at each beta 0.1-0.3 with >= 10 igniting cells')
    verdict('4b', allv('precision_ge_+0.70'), per_beta=per, betas_evaluated=comp,
            note='rho(chi, precision) >= +0.70 at each such beta')
    if 'incomplete' in sts:
        v4c, v4c_alt = 'incomplete', 'incomplete'
    else:
        nwin = sum(1 for b in comp if per[b]['abs_wrong_ge_abs_correct'])
        v4c = 'holds' if nwin >= 2 else ('not evaluable' if len(comp) < 2 else 'fails')
        v4c_alt = 'holds' if nwin >= 2 else 'fails'
    verdict('4c', v4c, reading_B=v4c_alt, lean=True,
            betas_with_abs_wrong_ge_abs_correct=[b for b in comp
                                                 if per[b].get('abs_wrong_ge_abs_correct')],
            note='|rho wrong| >= |rho correct| at 2 or more of the 3 beta')
    amb('4c_missing_beta', '(4) lean: "at 2 or more of the 3 beta" when fewer than 2 beta have '
        '10 igniting cells: reading A (verdict) = not evaluable; reading B (reading_B) = fails, '
        'counting a beta without rho as not satisfying. Main parts (4a, 4b) apply only at the '
        'beta with 10 or more igniting cells; none -> not evaluable.')

    # (5)
    p9 = [pair_name(b, s) for b in (0.1, 0.2, 0.3) for s in PAIR_SEEDS]
    per = {}
    for p in p9:
        sb, scc = spreads['B'][p], spreads['C'][p]
        d = {'complete_B': sb['complete'], 'complete_C': scc['complete']}
        for meth, key in (('type7', 'iqr'), ('type6', 'iqr_type6')):
            d['iqr_B_' + meth] = sb.get(key)
            d['iqr_C_' + meth] = scc.get(key)
            d['a_le_0.010_' + meth] = (sb[key] <= 0.010) if sb['complete'] else None
            d['b_B_lt_C_' + meth] = (sb[key] < scc[key]) if sb['complete'] and scc['complete'] \
                else None
        per[p] = d

    def vpairs(key):
        vs = [per[p][key] for p in p9]
        if None in vs:
            # a decided failure on a complete pair stays a failure
            return 'incomplete'
        return 'holds' if all(vs) else ('fails' if not any(vs) else 'holds in part')
    verdict('5a', vpairs('a_le_0.010_type7'), alt_type6=vpairs('a_le_0.010_type6'),
            n_pairs_holding=sum(1 for p in p9 if per[p]['a_le_0.010_type7']),
            per_pair=per, note='side-B IQR of chi over the 57 rows <= 0.010 on each of 9 pairs')
    verdict('5b', vpairs('b_B_lt_C_type7'), alt_type6=vpairs('b_B_lt_C_type6'),
            n_pairs_holding=sum(1 for p in p9 if per[p]['b_B_lt_C_type7']),
            note='side-B IQR smaller than side-C IQR on the same pair, 9 pairs')
    cs = [cell('B', r, b, s) for r in ROWS for b in (0.1, 0.2, 0.3) for s in PAIR_SEEDS]
    qual = [c for c in cs if c and c['seeds_correct'] >= 18]
    viol = [c for c in qual if not c['ignites']]
    miss = sum(1 for c in cs if not c)
    verdict('5c', 'fails' if viol else ('incomplete' if miss else
                                        ('holds' if qual else 'not evaluable')),
            qualifying=len(qual), violations=[(c['row'], c['pair'], c['seeds_correct'],
                                               r4(c['chi'])) for c in viol], missing=miss,
            note='every side-B cell at beta 0.1-0.3 with >= 18 correct seeds ignites')
    # (6)
    cs = [cell('B', r, b, s) for r in ROWS for b in (0.4, 0.5) for s in PAIR_SEEDS]
    qual = [c for c in cs if c and c['seeds_correct'] >= 8 and c['seeds_found'] >= 300]
    viol = [c for c in qual if not c['ignites']]
    miss = sum(1 for c in cs if not c)
    nq = [c for c in cs if c and not (c['seeds_correct'] >= 8 and c['seeds_found'] >= 300)]
    verdict('6', 'fails' if viol else ('incomplete' if miss else
                                       ('holds' if qual else 'not evaluable')),
            lean=True, qualifying=len(qual), violations=[(c['row'], c['pair'], c['seeds_correct'],
                                                         c['seeds_found'], r4(c['chi']))
                                                        for c in viol],
            missing=miss, cells_outside_scope=len(nq),
            outside_scope_igniting=sum(1 for c in nq if c['ignites']),
            note='every side-B cell at beta 0.4/0.5 with >= 8 correct seeds among >= 300 found '
                 'ignites')

    # (7)
    def largest(b, signed=True):
        me = main_effects['C'][str(b)]
        if not all(me[f]['chi']['complete'] for f in FEATURES):
            return None, None
        vals = dict((f, me[f]['chi']['value']) for f in FEATURES)
        key = (lambda f: vals[f]) if signed else (lambda f: abs(vals[f]))
        top = max(key(f) for f in FEATURES)
        return [f for f in FEATURES if key(f) == top], vals
    per = {}
    for b in (0.2, 0.3):
        t, vals = largest(b)
        ta, _ = largest(b, signed=False)
        per[str(b)] = {'largest_signed': t, 'largest_abs': ta, 'main_effects_chi': vals}
    if any(per[b]['largest_signed'] is None for b in per):
        v7a = v7a_abs = 'incomplete'
    else:
        ok = [per[b]['largest_signed'] == ['pagerank'] for b in per]
        oka = [per[b]['largest_abs'] == ['pagerank'] for b in per]
        v7a = 'holds' if all(ok) else ('holds in part' if any(ok) else 'fails')
        v7a_abs = 'holds' if all(oka) else ('holds in part' if any(oka) else 'fails')
    verdict('7a', v7a, reading_abs=v7a_abs, per_beta=per,
            note='PageRank has the largest main effect on chi at beta 0.2 and 0.3 (side C)')
    t, vals = largest(0.1)
    ta, _ = largest(0.1, signed=False)
    if t is None:
        v7b = v7b_abs = 'incomplete'
    else:
        v7b = 'holds' if len(t) == 1 and t[0] in ('pagerank', 'eigenvector') else 'fails'
        v7b_abs = 'holds' if len(ta) == 1 and ta[0] in ('pagerank', 'eigenvector') else 'fails'
    verdict('7b', v7b, reading_abs=v7b_abs, lean=True, largest_signed=t, largest_abs=ta,
            main_effects_chi=vals)
    amb('7_largest', '(7) "largest main effect": primary reading = largest signed value (the '
        'feature whose presence raises mean chi most); alternative = largest absolute value. '
        'Both are reported (reading_abs).')
    per = {}
    for side in SIDES:
        for b in BETAS:
            me = main_effects[side][str(b)]
            comp = all(me[f][mt]['complete'] for f in ('degree', 'egonet_size')
                       for mt in ('chi', 'correct', 'wrong', 'ign'))
            diffs = dict((mt, (me['degree'][mt]['value'] - me['egonet_size'][mt]['value'])
                          if me['degree'][mt]['value'] is not None and
                          me['egonet_size'][mt]['value'] is not None else None)
                         for mt in ('chi', 'correct', 'wrong', 'ign'))
            eq = comp and all(v is not None and abs(v) < 1e-9 for v in diffs.values())
            per['%s %s' % (side, b)] = {'complete': comp, 'deg_minus_ego': diffs, 'equal': eq}
    cside = [per['C %s' % b] for b in BETAS]
    if any(not x['complete'] for x in cside):
        v7c = 'fails' if any(x['complete'] and not x['equal'] for x in cside) else 'incomplete'
    else:
        v7c = 'holds' if all(x['equal'] for x in cside) else 'fails'
    verdict('7c', v7c, per_side_beta=per, note='main effects of degree and egonet_size equal '
            '(side C decides; side B shown); tolerance 1e-9')

    # (8)
    for key, b, limit in (('8a', 0.5, 0), ('8b', 0.4, 2)):
        cs = [cell('C', r, b, s) for r in ROWS for s in PAIR_SEEDS]
        kk = sum(1 for c in cs if c and c['ignites'])
        mi = sum(1 for c in cs if not c)
        verdict(key, at_most(kk, mi, limit), igniting=kk, missing=mi, of=171, limit=limit,
                igniting_cells=[(c['row'], c['pair'], r4(c['chi'])) for c in cs
                                if c and c['ignites']])

    def parent(keys):
        vs = [V[k]['verdict'] for k in keys]
        if all(v == 'holds' for v in vs):
            return 'holds'
        if 'incomplete' in vs:
            failed = [k for k in keys if V[k]['verdict'] == 'fails']
            return 'incomplete' + ('; already fails: ' + ', '.join(failed) if failed else '')
        if all(v in ('fails', 'not evaluable') for v in vs):
            return 'fails' if 'fails' in vs else 'not evaluable'
        return 'holds in part'
    PRED_PARTS = {'1': ['1a', '1b', '1c'], '2': ['2a', '2b', '2c', '2d'], '3': ['3a', '3b'],
                  '4': ['4a', '4b', '4c'], '5': ['5a', '5b', '5c'], '6': ['6'],
                  '7': ['7a', '7b', '7c'], '8': ['8a', '8b']}
    pred_summary = dict((p, parent(ks)) for p, ks in PRED_PARTS.items())
    amb('parent_verdict', 'A prediction with sub-parts is "holds" only if every sub-part holds '
        '(lean sub-parts included); "holds in part" names the sub-parts in the verdict table. '
        'Main and lean parts are kept apart in the per-part rows.')

    # ------------------------------------------------------- readings
    readings = {}
    needed = {}
    for b in BETAS:
        d = {}
        for f in FEATURES:
            wo = [r for r in ROWS if not has(r, f)]
            if any(RV['C'][b][r]['complete'] and RV['C'][b][r]['ign'] == 3 for r in wo):
                d[f] = 'not needed'
            elif all(RV['C'][b][r]['complete'] for r in wo):
                d[f] = 'needed'
            else:
                d[f] = 'incomplete'
        needed[str(b)] = d
    readings['needed_features_C'] = needed
    enough = {}
    dflt = dict((b, RV['C'][b][DEFAULT_ROW]) for b in BETAS)
    for b in BETAS:
        if not dflt[b]['complete']:
            enough[str(b)] = {'complete': False}
            continue
        dchi = dflt[b]['chi']
        cr = complete_rows('C', b)
        A = [r for r in cr if RV['C'][b][r]['ign'] == 3 and abs(RV['C'][b][r]['chi'] - dchi) <= 0.02]
        Bq = [r for r in cr if RV['C'][b][r]['ign'] == 3 and RV['C'][b][r]['chi'] >= dchi - 0.02]

        def smallest(rows):
            if not rows:
                return None, []
            k = min(row_size(r) for r in rows)
            return k, [r for r in rows if row_size(r) == k]
        ka, ra = smallest(A)
        kb, rb = smallest(Bq)
        enough[str(b)] = {'complete': len(cr) == 57, 'default_chi': dchi,
                          'reading_abs_within_0.02': {'rows': A, 'smallest_size': ka,
                                                      'smallest_rows': ra},
                          'reading_not_below_by_more_than_0.02': {'rows': Bq, 'smallest_size': kb,
                                                                  'smallest_rows': rb}}
    readings['enough_sets_C'] = enough
    amb('enough', '"mean chi within 0.02 of F111111": reading A |row - F111111| <= 0.02 (would '
        'exclude a row better by more than 0.02); reading B row >= F111111 - 0.02. Both listed.')
    findings = {}
    for side in SIDES:
        fl, prov, nincomplete = [], [], 0
        for b in ('0.2', '0.3'):
            effs = [('main effect ' + f, main_effects[side][b][f]['chi']) for f in FEATURES] + \
                [('interaction ' + k, d) for k, d in interactions[side][b].items()]
            for what, d in effs:
                if not d['complete']:
                    nincomplete += 1
                if d['value'] is not None and abs(d['value']) >= 0.02:
                    (fl if d['complete'] else prov).append({'beta': b, 'what': what,
                                                            'value': d['value']})
        findings[side] = {'findings': fl, 'complete': nincomplete == 0,
                          'provisional_on_partial_rows': prov}
    readings['findings_ge_0.02_at_beta_0.2_0.3'] = findings
    # follows wrong more than correct
    four = (V['4a']['verdict'], V['4b']['verdict'])
    comp3 = all(spear['C'][b]['complete'] for b in ('0.1', '0.2', '0.3'))
    allgt = [b for b in ('0.1', '0.2', '0.3') if spear['C'][b].get('anchors') and
             abs(spear['C'][b]['anchors']['wrong'] or 0) > abs(spear['C'][b]['anchors']['correct'] or 0)]
    fixed = dict((b, spear['C'][b]['found_spread_anchors']) for b in ('0.1', '0.2', '0.3'))
    readings['chi_follows_wrong_more_than_correct'] = {
        'holds': (four == ('holds', 'holds') and len(allgt) == 3) if comp3 else 'incomplete',
        'pred4_main': four, 'betas_abs_wrong_gt_abs_correct': allgt, 'complete': comp3,
        'found_range_over_mean': fixed,
        'cannot_separate_at': [b for b in fixed if any(
            v is not None and v < 0.20 for v in fixed[b].values())]}
    amb('pred4_holds', '"holds if (4) holds": read as the main parts (4a) and (4b); the lean (4c) '
        'is replaced by the stronger "at all 3 beta" condition of the same bullet.')
    # B removes differences
    per5 = V['5a']['per_pair']
    n_ok9 = sum(1 for p in p9 if per5[p]['a_le_0.010_type7'] and per5[p]['b_B_lt_C_type7'])
    unk9 = sum(1 for p in p9 if per5[p]['a_le_0.010_type7'] is None or
               per5[p]['b_B_lt_C_type7'] is None)
    p6 = [pair_name(b, s) for b in (0.4, 0.5) for s in PAIR_SEEDS]
    hi = dict((p, spreads['B'][p].get('iqr') if spreads['B'][p]['complete'] else None) for p in p6)
    readings['refinement_removes_differences'] = {
        'beta_0.1_0.3': {'pairs_where_5a_and_5b_hold': n_ok9, 'undecided': unk9, 'of': 9,
                         'holds': (n_ok9 == 9) if unk9 == 0 else None,
                         '5c': V['5c']['verdict']},
        'beta_0.4_0.5': {'side_B_iqr': hi,
                         'holds': (all(v <= 0.010 for v in hi.values())
                                   if None not in hi.values() else None)}}
    amb('5_on_9_pairs', '"(5) holds on 9 of 9 pairs" is read per pair as (5a) and (5b) together; '
        '(5c) is not per pair and is reported beside it. "Also" at beta 0.4/0.5 is read as '
        'requiring the beta 0.1-0.3 condition too.')
    x = b3['0.3']
    readings['new_default_C'] = {
        'best_at_0.3': x.get('best'), 'margin': x.get('margin'),
        'ign': RV['C'][0.3][x['best']]['ign'] if x.get('best') else None,
        'propose': (x.get('margin') is not None and x['margin'] >= 0.02 and
                    RV['C'][0.3][x['best']]['ign'] == 3) if x.get('complete') else None}

    # ------------------------------------------------------- shortlist
    def shortlist(side, b):
        cr = complete_rows(side, b)
        comp = len(cr) == 57
        if not cr:
            return {'complete': False}
        o = ordered(side, b, cr)
        pick = {}
        pick['a_best'] = o[0]
        o2 = [r for r in o if row_size(r) == 2]
        o3 = [r for r in o if row_size(r) == 3]
        pick['b_best_two'] = o2[0] if o2 else None
        pick['c_best_three'] = o3[0] if o3 else None
        o33 = [r for r in o if RV[side][b][r]['ign'] == 3]
        pick['d_worst_3of3'] = o33[-1] if o33 else None
        pick['e_default'] = DEFAULT_ROW
        mapped = dict((k, EGO_TO_DEG.get(v, v) if v else v) for k, v in pick.items())
        rows = []
        for k in ('a_best', 'b_best_two', 'c_best_three', 'd_worst_3of3', 'e_default'):
            if mapped[k] and mapped[k] not in rows:
                rows.append(mapped[k])
        new = [r for r in rows if r != DEFAULT_ROW]
        return {'beta': b, 'complete': comp, 'picks': pick, 'picks_after_twin_rule': mapped,
                'rows': rows, 'new_rows': new, 'n_new': len(new), 'within_limit_4': len(new) <= 4,
                'values': dict((r, {'chi': r4(RV[side][b][r]['chi']), 'ign': RV[side][b][r]['ign']})
                               for r in rows)}
    sl = {'C': shortlist('C', 0.3), 'B': shortlist('B', 0.5),
          'B_alt_beta_0.3 (D-G7.2 alternative)': shortlist('B', 0.3)}
    b04 = sorted(set(EGO_TO_DEG.get(r, r) for r in ROWS for s in PAIR_SEEDS
                     if cell('C', r, 0.4, s) and cell('C', r, 0.4, s)['ignites']))
    b04_missing = sum(1 for r in ROWS for s in PAIR_SEEDS if not cell('C', r, 0.4, s))
    sl['C_beta_0.4_rows'] = {'rows': b04, 'missing_cells': b04_missing,
                             'complete': b04_missing == 0}
    sl['C_all'] = sl['C'].get('rows', []) + [r for r in b04 if r not in sl['C'].get('rows', [])]
    amb('shortlist', 'Shortlist: (b), (c), (d) are ranked at the same beta as (a) (side C 0.3, '
        'side B 0.5; side B at 0.3 also given as the D-G7.2 alternative). (d) "worst row that '
        'ignites on 3 of 3" = last of the (iii) ordering among rows with 3 of 3. The twin rule '
        '(take the degree row) is applied to every pick, including the beta 0.4 rows.')

    # ---- validation of this script on G5 records (Table G7.S5 Spearman)
    g5check = {}
    for b, (ew, ec, ep, en) in G7S5_SPEARMAN.items():
        cl = []
        for s in PAIR_SEEDS:
            p = pair_name(b, s)
            refs = [ref_c['chosen'].get(p)] + [g5rows[g]['chosen'].get(p) for g in
                                               sorted(FIVE_TO_G5.values())]
            for rc in refs:
                if rc and rc['chi'] is not None and rc['chi'] >= IGN:
                    cl.append({'chi': rc['chi'], 'wrong': rc['found'] - rc['correct'],
                               'correct': rc['correct'], 'precision': rc['correct'] / float(rc['found']),
                               'found': rc['found']})
        sp = spear_block(cl) if len(cl) >= 2 else {}
        g5check[str(b)] = {'n': len(cl), 'expected_n': en,
                           'rho': dict((k, None if v is None else round(v, 3)) for k, v in sp.items()),
                           'expected': {'wrong': ew, 'correct': ec, 'precision': ep},
                           'match': len(cl) == en and sp and round(sp['wrong'], 3) == ew and
                           round(sp['correct'], 3) == ec and round(sp['precision'], 3) == ep}

    # ------------------------------------------------------- outputs
    results = {
        'spec': 'overleaf_writeups/exp_G7.tex, Part H', 'expected_commit': EXPECTED_COMMIT,
        'jobs': JOBS, 'rows': ROWS, 'twins': TWINS, 'pairs': [pair_name(b, s) for b, s in PAIRS],
        'inventory': inventory, 'logs': logs_summary,
        'references': {'default_C': ref_c, 'default_B': ref_b, 'G5_stage1_C0': alt_c0,
                       'G5_stage1_B0': alt_b0, 'G5_stage2_C1_C6': g5rows,
                       'G5_stage2_duplicates': g5_dups},
        'checks_1': {'1a_C': c1a_c, '1a_B': c1a_b, 'info_C0_stage1': c1a_c0s1,
                     'info_B0_stage1': c1a_b0s1, '1b': c1b, '1c': c1c},
        'row_values': dict((side, dict((str(b), RV[side][b]) for b in BETAS)) for side in SIDES),
        'main_effects': main_effects, 'interactions': interactions,
        'best_worst_per_size': best_per_size, 'spearman': spear,
        'spearman_posthoc_distinct_rows_only': spear_posthoc, 'spread': spreads,
        'predictions': V, 'prediction_summary': pred_summary, 'readings': readings,
        'shortlist': sl, 'validation_G7S5_spearman_on_G5_records': g5check,
        'ambiguities': AMBIGUITIES, 'self_check_failures': SELF_CHECK_FAILURES,
    }
    with open(os.path.join(OUT, 'g7_results.json'), 'w') as fh:
        json.dump(results, fh, indent=1, sort_keys=False, default=str)

    # TSV
    cols = ['side', 'row', 'features', 'size', 'beta', 'pair_seed', 'found', 'correct', 'wrong',
            'precision', 'chi', 'gamma', 'mapped', 'ignites', 'seeds_found', 'seeds_correct',
            'run_id', 'host', 'seconds']
    with open(os.path.join(OUT, 'g7_cells.tsv'), 'w') as fh:
        fh.write('\t'.join(cols) + '\n')
        for side in SIDES:
            for r in ROWS:
                for b, s in PAIRS:
                    c = cell(side, r, b, s)
                    if not c:
                        continue
                    vals = []
                    for k in cols:
                        v = c[k]
                        if isinstance(v, float) and k in ('precision', 'chi', 'gamma'):
                            v = '%.6f' % v
                        vals.append('' if v is None else str(v))
                    fh.write('\t'.join(vals) + '\n')

    write_md(results, RV, cells, c1a_c, c1a_b, c1b, c1c, ref_c, ref_b)

    # stdout summary
    print('G7 Part H analysis  (records scanned %d, G7 records %d)' % (
        scan['n_files'], len(all_cells)))
    for side in SIDES:
        iv = inventory['sides'][side]
        print('  side %s: %d of 855 cells valid; %d invalid records; hosts %s; %.0f s' % (
            side, iv['valid_cells'], iv['invalid_records'], iv['hosts'], iv['seconds_total']))
    print('  duplicates %d; unreadable records %d; self-check failures %d' % (
        len(duplicates), len(scan['unreadable']), len(SELF_CHECK_FAILURES)))
    print('  logs: %d files, %d done lines, %d mismatches with records, %d without record; '
          'ABORT %d, Traceback %d' % (
              len(logs), n_log_done, len(log_mismatch), len(log_no_record),
              sum(len(l['abort']) for l in logs), sum(l['traceback'] for l in logs)))
    for p in sorted(pred_summary):
        print('  (%s) %s   [%s]' % (p, pred_summary[p], ', '.join(
            '%s %s' % (k, V[k]['verdict']) for k in PRED_PARTS[p])))
    for side in SIDES:
        for p, v in c1c[side]['per_pair'].items():
            for f in v['fail']:
                print('  CHECK (1c) side %s %s %s/%s: %s' % (side, p, f['rows'][0], f['rows'][1],
                                                         '; '.join(f['diffs'])))
    for chk in [c1a_c, c1a_b] + list(c1b.values()):
        for p, v in chk['per_pair'].items():
            if v['status'] == 'fail':
                print('  CHECK %s %s: %s' % (chk['label'], p, '; '.join(v['diffs'])))
    print('  shortlist C %s (+beta 0.4 rows %s), B %s' % (
        sl['C'].get('rows'), b04, sl['B'].get('rows')))
    print('  validation on G5 records (G7.S5 Spearman): %s' % dict(
        (b, g5check[b]['match']) for b in g5check))
    print('  outputs: %s' % ', '.join(os.path.join(OUT, f) for f in (
        'g7_results.json', 'g7_tables.md', 'g7_cells.tsv')))
    return 2 if SELF_CHECK_FAILURES else 0


# ---------------------------------------------------------------------- md
def write_md(R, RV, cells, c1a_c, c1a_b, c1b, c1c, ref_c, ref_b):
    L = []
    w = L.append
    inv = R['inventory']
    w('# G7 Part H analysis (generated by analyze_g7.py)\n')
    w('Spec: `overleaf_writeups/exp_G7.tex`. Cells marked `*` are provisional (fewer than 3 '
      'pairs, or not all rows present). chi to 4 decimals.\n')
    w('## Inventory\n')
    w('| Side | Valid cells of 855 | Records | Invalid | not ok | Wrong commit | Dirty (any) | '
      'Dirty code | cuda false | Hosts | Seconds (valid cells) |')
    w('|---|---|---|---|---|---|---|---|---|---|---|')
    for side in SIDES:
        iv = inv['sides'][side]
        w('| %s | %d | %d | %d | %d | %d | %d | %d | %s | %s | %.1f |' % (
            side, iv['valid_cells'], iv['records'], iv['invalid_records'], iv['not_ok'],
            iv['wrong_commit'], iv['dirty'], iv['dirty_code'],
            '-' if iv['cuda_false'] is None else iv['cuda_false'],
            ', '.join('%s (%d)' % kv for kv in sorted(iv['hosts'].items())), iv['seconds_total']))
    w('')
    w('Valid cells per pair (of 57): ' + '; '.join(
        '%s C %d B %d' % (p.replace('cit-HepTh_', ''), inv['sides']['C']['per_pair'][p]['valid'],
                          inv['sides']['B']['per_pair'][p]['valid'])
        for p in R['pairs']) + '\n')
    w('Duplicates: %d. Invalid records: %d. Unreadable records: %d. Self-check failures: %d.\n' % (
        len(inv['duplicates']), len(inv['invalid']), len(inv['unreadable']),
        len(inv['self_check_failures'])))
    for d in inv['duplicates']:
        w('- duplicate %s %s %s: %s; used %s' % (d['side'], d['row'], d['pair'], d['records'],
                                                 d['used']))
    for d in inv['invalid']:
        w('- invalid %s %s %s %s: %s' % (d['side'], d['row'], d['pair'], d['run_id'],
                                         '; '.join(d['reasons'])))
    lg = R['logs']
    w('\nLogs: %d files, %d "done" lines; mismatches with records %d; done lines without a record '
      '%d.' % (lg['files'], lg['done_lines'], len(lg['mismatch_with_record']),
               len(lg['done_lines_without_record'])))
    for t in lg['tasks']:
        if t['abort'] or t['traceback'] or t['failed_rows'] or t['lost_rows'] or t['warnings']:
            w('- log %s task %s (%s): ABORT %s; Traceback %d; FAILED %s; rows started without '
              '"done" %s; warnings %s' % (t['side'], t['task'], t['pair'], t['abort'],
                                          t['traceback'], t['failed_rows'], t['lost_rows'],
                                          t['warnings'][:3]))
    w('')

    # G7.1
    w('## Table G7.1 Built-in checks (prediction (1))\n')
    w('| Check | Pairs that pass, of 15 | Differences |')
    w('|---|---|---|')

    def diffs_text(chk):
        out = []
        for p, v in chk['per_pair'].items():
            if v['status'] == 'fail':
                out.append('%s: %s' % (p.replace('cit-HepTh_', ''), '; '.join(v['diffs'])))
        miss = chk['missing']
        s = '; '.join(out) if out else 'none'
        return s + ('' if not miss else ' (%d pairs missing)' % miss)
    w('| (1a) F111111 = C0 (side C) | %d (fail %d, missing %d) | %s |' % (
        c1a_c['pass'], c1a_c['fail'], c1a_c['missing'], diffs_text(c1a_c)))
    w('| (1a) F111111 = B0 (side B) | %d (fail %d, missing %d) | %s |' % (
        c1a_b['pass'], c1a_b['fail'], c1a_b['missing'], diffs_text(c1a_b)))
    pb = sum(v['pass'] for v in c1b.values())
    fb = sum(v['fail'] for v in c1b.values())
    mb = sum(v['missing'] for v in c1b.values())
    pairs_all = sum(1 for p in R['pairs'] if all(c1b[r]['per_pair'][p]['status'] == 'pass'
                                                 for r in c1b))
    dt = '; '.join('%s: %s' % (r, diffs_text(v)) for r, v in c1b.items() if v['fail'])
    w('| (1b) five-feature rows = C1 to C6 | %d with all 6 rows equal (row-pair cells: pass %d, '
      'fail %d, missing %d of 90) | %s |' % (pairs_all, pb, fb, mb, dt or 'none'))
    for side in SIDES:
        x = c1c[side]
        fl = []
        for p, v in x['per_pair'].items():
            for f in v['fail']:
                fl.append('%s %s/%s: %s' % (p.replace('cit-HepTh_', ''), f['rows'][0], f['rows'][1],
                                            ', '.join(f['diffs'])))
        w('| (1c) 15 pairs of equal rows, side %s | strict (same lists) %d; numbers only %d '
          '(twin cells of 225: pass %d, numbers differ %d, lists differ %d, missing %d; '
          'chi-to-4-decimals reading fails %d) | %s |' % (
              side, x['pairs_pass'], x['pairs_pass_counts'], x['twin_cells_pass'],
              x['twin_cells_counts_fail'], x['twin_cells_list_fail'], x['twin_cells_missing'],
              x['fail_cells_loose_reading'], '; '.join(fl[:20]) or 'none'))
    w('\nReference records used (one per pair; see g7_results.json "references" for all '
      'candidates): default C = kind ours_composite_centrality under runs/sweep_nominal; '
      'default B = kind adv_gd_w_control, arm B, GAE seed 0, under runs/sweep_nominal.\n')
    w('| Pair | default C record | default B record |')
    w('|---|---|---|')
    for p in R['pairs']:
        a = ref_c['chosen'].get(p)
        b = ref_b['chosen'].get(p)
        w('| %s | %s (%s) | %s (%s) |' % (p, a and a['run_id'], a and a['why'],
                                         b and b['run_id'], b and b['why']))
    w('')

    def rv_cell(side, r, b, seeds=False):
        v = RV[side][b][r]
        if v['n'] == 0:
            return 'missing'
        s = '%s (%d)' % (fmt(v['chi']), v['ign'])
        if seeds:
            s += '; seeds %.1f/%.1f' % (v['seeds_correct'], v['seeds_found'])
        if not v['complete']:
            s += ' *%d/3' % v['n']
        return s

    for tab, side, seeds in (('G7.2', 'C', False), ('G7.3', 'B', True)):
        w('## Table %s Side %s: mean chi (ignition count)%s of each row by beta\n' % (
            tab, side, ', mean seeds correct/found' if seeds else ''))
        w('| Row | Features | beta 0.1 | 0.2 | 0.3 | 0.4 | 0.5 |')
        w('|---|---|---|---|---|---|---|')
        for r in R['rows']:
            w('| %s | %s | %s |' % (r, feats_short(r), ' | '.join(rv_cell(side, r, b, seeds)
                                                                  for b in BETAS)))
        w('')

    w('## Table G7.4 Main effects (i) by side and beta: chi; correct; wrong; ignition count\n')
    w('Side B "final" uses the final anchors; "seeds" the seed anchors (correct, wrong only).\n')
    w('| Feature | Side | beta 0.1 | 0.2 | 0.3 | 0.4 | 0.5 |')
    w('|---|---|---|---|---|---|---|')
    ME = R['main_effects']
    for side, lab in (('C', 'C'), ('B', 'B final'), ('B', 'B seeds')):
        for f in FEATURES:
            cs_ = []
            for b in BETAS:
                m = ME[side][str(b)][f]
                star = '' if m['chi']['complete'] else ' *'
                if lab == 'B seeds':
                    cs_.append('c %s; w %s%s' % (fmt(m['seeds_correct']['value'], 1, True),
                                                 fmt(m['seeds_wrong']['value'], 1, True), star))
                else:
                    cs_.append('%s; c %s; w %s; ign %s%s' % (
                        fmt(m['chi']['value'], 4, True), fmt(m['correct']['value'], 1, True),
                        fmt(m['wrong']['value'], 1, True), fmt(m['ign']['value'], 2, True), star))
            w('| %s | %s | %s |' % (f, lab, ' | '.join(cs_)))
    w('')
    w('## Table G7.5 Interactions (ii) on chi for the 15 feature pairs, by side and beta\n')
    w('| Pair of features | Side | beta 0.1 | 0.2 | 0.3 | 0.4 | 0.5 |')
    w('|---|---|---|---|---|---|---|')
    for side in SIDES:
        for f, g in FPAIRS:
            k = '%s x %s' % (f, g)
            w('| %s x %s | %s | %s |' % (SHORT[f], SHORT[g], side, ' | '.join(
                fmt(R['interactions'][side][str(b)][k]['value'], 4, True) +
                ('' if R['interactions'][side][str(b)][k]['complete'] else ' *') for b in BETAS)))
    w('')
    w('## Table G7.6 Best and worst row per size (iii), by side and beta\n')
    w('| Size | Side | beta 0.1 | 0.2 | 0.3 | 0.4 | 0.5 |')
    w('|---|---|---|---|---|---|---|')
    for side in SIDES:
        for k in (2, 3, 4, 5, 6):
            cs_ = []
            for b in BETAS:
                x = R['best_worst_per_size'][side][str(b)][str(k)]
                if not x.get('best'):
                    cs_.append('missing')
                    continue
                s = 'best %s %s (%d)' % (x['best'], fmt(x['best_chi']), x['best_ign'])
                if k < 6:
                    s += '; worst %s %s (%d)' % (x['worst'], fmt(x['worst_chi']), x['worst_ign'])
                if x['tie_on_chi_best'] or x['tie_on_chi_worst']:
                    s += ' [tie on chi]'
                if not x['complete']:
                    s += ' *%d/%d rows' % (x['n'], x['n_expected'])
                cs_.append(s)
            w('| %d | %s | %s |' % (k, side, ' | '.join(cs_)))
    w('')
    w('## Table G7.7 Spearman rho (iv) of chi with wrong / correct / precision / found, over '
      'igniting cells\n')
    w('| Side, anchors | beta 0.1 | 0.2 | 0.3 | 0.4 | 0.5 |')
    w('|---|---|---|---|---|---|')
    for side, key, lab in (('C', 'anchors', 'C, composite anchors'), ('B', 'seeds', 'B, seeds'),
                           ('B', 'final', 'B, final anchors')):
        cs_ = []
        for b in BETAS:
            sp = R['spearman'][side][str(b)]
            if not sp['computed']:
                s = 'n < 10 (%d igniting)' % sp['n_ignite']
            else:
                a = sp[key]
                s = '%s / %s / %s / %s (n=%d)' % tuple(
                    [fmt(a[k2], 3, True) for k2 in ('wrong', 'correct', 'precision', 'found')] +
                    [sp['n_ignite']])
            fs = sp.get('found_spread_' + key) or {}
            if fs.get('igniting_cells') is not None:
                s += '; found range/mean %.2f' % fs['igniting_cells']
            if not sp['complete']:
                s += ' *%d/%d cells' % (sp['n_cells'], sp['n_expected'])
            cs_.append(s)
        w('| %s | %s |' % (lab, ' | '.join(cs_)))
    w('')
    w('## Table G7.8 Spread (v): range and IQR of chi over the 57 rows, per pair\n')
    w('| Pair | Side C range (min-max), IQR | Side B range (min-max), IQR |')
    w('|---|---|---|')
    for p in R['pairs']:
        cs_ = []
        for side in SIDES:
            x = R['spread'][side][p]
            if not x['n']:
                cs_.append('missing')
                continue
            s = '%s (%s-%s), IQR %s [type 6: %s]' % (fmt(x['range']), fmt(x['min']), fmt(x['max']),
                                                     fmt(x['iqr']), fmt(x['iqr_type6']))
            if not x['complete']:
                s += ' *%d/57 rows' % x['n']
            cs_.append(s)
        w('| %s | %s |' % (p, ' | '.join(cs_)))
    w('')
    w('## Verdicts of the predictions\n')
    w('| Prediction | Part | Verdict | Deciding numbers |')
    w('|---|---|---|---|')
    V = R['predictions']
    for p, parts in (('1', ['1a', '1b', '1c']), ('2', ['2a', '2b', '2c', '2d']),
                     ('3', ['3a', '3b']), ('4', ['4a', '4b', '4c']), ('5', ['5a', '5b', '5c']),
                     ('6', ['6']), ('7', ['7a', '7b', '7c']), ('8', ['8a', '8b'])):
        w('| (%s) | all | **%s** | |' % (p, R['prediction_summary'][p]))
        for k in parts:
            w('| (%s) | %s | %s | %s |' % (p, k, V[k]['verdict'], deciding(k, V[k])))
    w('')
    w('## Readings ("How the outcomes will be read")\n')
    rd = R['readings']
    w('- Needed features (side C): ' + '; '.join(
        'beta %s: %s' % (b, ', '.join('%s %s' % (SHORT[f], v) for f, v in d.items()))
        for b, d in rd['needed_features_C'].items()))
    for b, d in rd['enough_sets_C'].items():
        if not d.get('complete') and 'default_chi' not in d:
            w('- Enough sets beta %s: incomplete (F111111 missing)' % b)
            continue
        a = d['reading_abs_within_0.02']
        bb = d['reading_not_below_by_more_than_0.02']
        w('- Enough sets beta %s%s: |diff|<=0.02: %d rows, smallest size %s %s; '
          '>= F111111-0.02: %d rows, smallest size %s %s' % (
              b, '' if d['complete'] else ' *', len(a['rows']), a['smallest_size'],
              a['smallest_rows'], len(bb['rows']), bb['smallest_size'], bb['smallest_rows']))
    def inc(v):
        return 'incomplete' if v is None else v
    for side in SIDES:
        fd = rd['findings_ge_0.02_at_beta_0.2_0.3'][side]
        w('- Findings (|effect| >= 0.02 at beta 0.2/0.3), side %s%s: %s%s' % (
            side, '' if fd['complete'] else ' (incomplete)', ', '.join(
                '%s %s %s' % (x['beta'], x['what'], fmt(x['value'], 4, True))
                for x in fd['findings']) or 'none',
            '' if fd['complete'] else '; provisional on partial rows, not to be read: ' + (
                ', '.join('%s %s %s' % (x['beta'], x['what'], fmt(x['value'], 4, True))
                          for x in fd['provisional_on_partial_rows']) or 'none')))
    x = rd['chi_follows_wrong_more_than_correct']
    w('- chi follows wrong more than correct: %s (4a/4b %s; |rho wrong| > |rho correct| at %s; '
      'found range under 20%% of mean at %s%s)' % (
          x['holds'], x['pred4_main'], x['betas_abs_wrong_gt_abs_correct'],
          x['cannot_separate_at'], '' if x['complete'] else ', provisional'))
    x = rd['refinement_removes_differences']
    w('- Refinement of B removes seed-set differences: beta 0.1-0.3 %s (%d of 9 pairs, %d '
      'undecided; 5c %s); beta 0.4-0.5 %s' % (
          inc(x['beta_0.1_0.3']['holds']), x['beta_0.1_0.3']['pairs_where_5a_and_5b_hold'],
          x['beta_0.1_0.3']['undecided'], x['beta_0.1_0.3']['5c'],
          inc(x['beta_0.4_0.5']['holds'])))
    x = rd['new_default_C']
    w('- New default of C: %s (best at 0.3 %s, margin %s, ignition %s)' % (
        inc(x['propose']), x['best_at_0.3'], fmt(x['margin'], 4, True), x['ign']))
    w('')
    w('## Part G shortlist (rule applied mechanically)\n')
    sl = R['shortlist']
    for k in ('C', 'B', 'B_alt_beta_0.3 (D-G7.2 alternative)'):
        x = sl[k]
        if not x.get('picks'):
            w('- %s: no complete rows' % k)
            continue
        w('- %s (beta %s)%s: picks %s; after twin rule %s; rows %s; new rows %d' % (
            k, x['beta'], '' if x['complete'] else ' *incomplete', x['picks'],
            x['picks_after_twin_rule'], x['rows'], x['n_new']))
    w('- side C rows igniting on a beta 0.4 pair: %s%s' % (
        sl['C_beta_0.4_rows']['rows'], '' if sl['C_beta_0.4_rows']['complete'] else
        ' *(%d cells missing)' % sl['C_beta_0.4_rows']['missing_cells']))
    w('')
    w('## Validation of this script on the G5 records (Table G7.S5 Spearman rows)\n')
    for b, x in R['validation_G7S5_spearman_on_G5_records'].items():
        w('- beta %s: n %d (entry %d), rho %s, entry %s, match %s' % (
            b, x['n'], x['expected_n'], x['rho'], x['expected'], x['match']))
    w('')
    w('## Ambiguities in the entry and how they are resolved\n')
    for a in R['ambiguities']:
        w('- **%s**: %s' % (a['key'], a['text']))
    with open(os.path.join(OUT, 'g7_tables.md'), 'w') as fh:
        fh.write('\n'.join(L) + '\n')


def deciding(k, v):
    keep = ('reading_counts_and_chi', 'igniting', 'missing', 'of', 'limit', 'rows_3of3', 'unknown', 'need', 'qualifying',
            'violations', 'n_pairs_holding', 'alt_type6', 'reading_abs', 'reading_B', 'side_C',
            'side_B', 'per_row', 'per_side', 'largest_signed', 'largest_abs',
            'betas_with_abs_wrong_ge_abs_correct', 'betas_evaluated', 'igniting_cells',
            'outside_scope_igniting', 'cells_outside_scope')
    parts = []
    if k == '2a':
        parts.append('; '.join('beta %s: %s%s' % (b, ' < '.join(
            '%s' % ('n/a' if x['mean_correct_by_size'][s] is None else
                    '%.1f' % x['mean_correct_by_size'][s]) for s in ('2', '3', '4', '5')),
            '' if x['complete'] else ' *') for b, x in v['per_beta'].items()))
    elif k in ('3a',):
        x = v['beta_0_2']
        parts.append('F111111 %s; best %s %s; rows above %s' % (
            fmt(x.get('default_chi')), x.get('best'), fmt(x.get('best_chi')),
            len(x.get('rows_above_default') or [])))
    elif k == '3b':
        parts.append('; '.join('beta %s: best %s margin %s (%s)' % (
            b, v['detail'][b].get('best'), fmt(v['detail'][b].get('margin'), 4, True), s)
            for b, s in v['per_beta'].items()))
    elif k in ('4a', '4b'):
        parts.append('; '.join('beta %s: %s' % (b, (
            'rho w %s, p %s (n=%d)' % (fmt(x['rho']['wrong'], 3, True),
                                       fmt(x['rho']['precision'], 3, True), x['n_ignite'])
            if x['status'] == 'computed' else x['status'])) for b, x in v['per_beta'].items()))
    elif k == '7c':
        parts.append('; '.join('%s: %s' % (sb, 'equal' if x['equal'] else (
            'incomplete' if not x['complete'] else 'diff %s' % x['deg_minus_ego']))
            for sb, x in v['per_side_beta'].items()))
    elif k == '7a':
        parts.append('; '.join('beta %s: largest %s (abs %s)' % (b, x['largest_signed'],
                                                                 x['largest_abs'])
                               for b, x in v['per_beta'].items()))
    for key in keep:
        if key in v:
            parts.append('%s=%s' % (key, v[key]))
    if v.get('lean'):
        parts.append('(lean)')
    return '; '.join(parts).replace('|', '/')


if __name__ == '__main__':
    sys.exit(main())
