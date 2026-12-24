#!/usr/bin/env python3
"""G9 analysis (overleaf_writeups/experiments/exp_G9.tex): controlled starts into
refinement on HepTh. 23 rows T_k{k}_m{m}_d{d} x 9 pairs = 621 cells.

Computes every item of Table G9.S6 (the statistical analysis plan, fixed before any
cell) and the five count rules (T1) to (T5). Python 3.6, standard library only.
Reads results/runs/index.jsonl and results/runs/<run_id>/record.json (read only).
Writes only into out/ next to this script: one TSV per table and g9_results.json.
Prints the TikZ coordinates of Figure G9.2 and a summary to stdout.
Runs on partial data: a missing or invalid cell leaves the analysis and is listed.
Exit status 0; 2 if a data check failed (outputs are still written).
"""
import collections
import itertools
import json
import math
import os
import statistics
import sys
from fractions import Fraction

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # analysis/g9/ -> repo root
RUNS = os.path.join(REPO, 'results', 'runs')
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')
EXPECTED_GIT = '606a88ce7e87'
NOTE_PREFIX = 'G9 stage 1 row T_k'
KIND = 'adv_gd_w_control_ablation'

KS = [0, 2, 5, 10, 20, 50, 100, 200]
MS = [0, 50, 500]
DS = [0, 1, 2]
BETAS = ['0.1', '0.3', '0.5']
CUT = Fraction(1, 2)
CUTS_SENS = [Fraction(1, 4), Fraction(3, 4)]
Z95 = 1.959963984540054

# Table G9.S5 of the entry, copied: pair -> (structural correct, structural found, |P|,
# B0 final correct, B0 final found, take-off cut count, B0 record, arm C record).
S5 = collections.OrderedDict([
    ('cit-HepTh_b10_s0', (506, 667, 947, 838, 858, 419, '20261127T0110Z_cit-HepTh_b10_s0_806bd47c', '20261029T0306Z_cit-HepTh_b10_s0_a1c0464e')),
    ('cit-HepTh_b10_s1', (468, 640, 953, 867, 877, 434, '20261127T0110Z_cit-HepTh_b10_s1_d3b8792a', '20261029T0309Z_cit-HepTh_b10_s1_f8dc8913')),
    ('cit-HepTh_b10_s2', (488, 645, 946, 852, 871, 426, '20261127T0111Z_cit-HepTh_b10_s2_a943ffae', '20261029T0315Z_cit-HepTh_b10_s2_8982f260')),
    ('cit-HepTh_b30_s0', (193, 552, 905, 744, 778, 372, '20261127T0113Z_cit-HepTh_b30_s0_98b3c7dc', '20261029T0332Z_cit-HepTh_b30_s0_a5b2431f')),
    ('cit-HepTh_b30_s1', (181, 556, 905, 738, 777, 369, '20261127T0113Z_cit-HepTh_b30_s1_5aee5e76', '20261029T0338Z_cit-HepTh_b30_s1_e1bda1cc')),
    ('cit-HepTh_b30_s2', (181, 555, 901, 764, 798, 382, '20261127T0114Z_cit-HepTh_b30_s2_915da8e7', '20261029T0342Z_cit-HepTh_b30_s2_3444991b')),
    ('cit-HepTh_b50_s0', (82, 553, 871, 628, 697, 314, '20261127T0116Z_cit-HepTh_b50_s0_06f5a1bf', '20261029T0415Z_cit-HepTh_b50_s0_9d9291c5')),
    ('cit-HepTh_b50_s1', (82, 546, 867, 641, 702, 321, '20261127T0116Z_cit-HepTh_b50_s1_bc4795bc', '20261029T0416Z_cit-HepTh_b50_s1_2aff4907')),
    ('cit-HepTh_b50_s2', (76, 536, 859, 645, 707, 323, '20261127T0117Z_cit-HepTh_b50_s2_6a165432', '20261029T0422Z_cit-HepTh_b50_s2_840ee994')),
])
PAIRS = list(S5)
BETA_OF = {p: '0.%s' % p.split('_b')[1][0] for p in PAIRS}
PS_OF = {p: int(p.rsplit('_s', 1)[1]) for p in PAIRS}
PAIRS_AT = {b: [p for p in PAIRS if BETA_OF[p] == b] for b in BETAS}

errors = []


def load(run_id):
    with open(os.path.join(RUNS, run_id, 'record.json')) as f:
        return json.load(f)


def rows():
    return [(k, m) for k in KS for m in MS if not (k == 0 and m == 0)]


# ---------------------------------------------------------------- denominators
def check_denominators():
    out = {}
    for p, (sc, sf, nP, b0c, b0f, cutc, b0id, cid) in S5.items():
        b0 = load(b0id)
        mt = b0['metrics']
        got = (mt['seed_anchors_correct'], mt['seed_anchors_found'], mt['anchors_correct'], mt['anchors_found'])
        if got != (sc, sf, b0c, b0f) or b0.get('pair') != p or b0.get('ablation_row') != 'B0':
            errors.append('B0 record %s gives %s, Table G9.S5 has %s' % (b0id, got, (sc, sf, b0c, b0f)))
        armc = load(cid)
        if armc['metrics']['seed_anchors_correct'] != nP or armc.get('pair') != p:
            errors.append('arm C record %s gives |P| %s, table %s' % (cid, armc['metrics']['seed_anchors_correct'], nP))
        if cutc != -(-b0c // 2):
            errors.append('cut of %s: table %d, ceil(B0/2) %d' % (p, cutc, -(-b0c // 2)))
        out[p] = {'structural_correct': sc, 'structural_found': sf, 'n_P': nP, 'b0_correct': b0c,
                  'b0_found': b0f, 'cut_count': cutc, 'b0_run': b0id, 'armc_run': cid}
    return out


# ---------------------------------------------------------------- cells
def parse_row(name):
    a, b, c = name[2:].split('_')  # T_k{k}_m{m}_d{d}
    return int(a[1:]), int(b[1:]), int(c[1:])


def load_cells():
    recs = []
    with open(os.path.join(RUNS, 'index.jsonl')) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            e = json.loads(line)
            if e.get('kind') == KIND and (e.get('note') or '').startswith(NOTE_PREFIX):
                recs.append(e['run_id'])
    by_key = collections.defaultdict(list)
    invalid = []
    for rid in recs:
        r = load(rid)
        k, m, d = parse_row(r['ablation_row'])
        p = r['pair']
        key = (p, k, m, d)
        reasons = []
        if not r['env']['cuda'].get('available'):
            reasons.append('env.cuda.available false')
        if r.get('w0_uses_ground_truth') is not True:
            reasons.append('w0_uses_ground_truth not true')
        mt = r['metrics']
        if mt['seed_anchors_correct'] != k or mt['seed_anchors_found'] != k + m:
            reasons.append('seed counts %s / %s, expected %d / %d' % (mt['seed_anchors_correct'], mt['seed_anchors_found'], k, k + m))
        meta = r.get('seed_file_meta') or {}
        if (meta.get('k'), meta.get('m'), meta.get('d')) != (k, m, d):
            reasons.append('seed_file_meta k, m, d %s' % ((meta.get('k'), meta.get('m'), meta.get('d')),))
        # A tree that is dirty only by run records (results/runs/, written by the
        # earlier tasks of the same job) runs the committed code.
        code_dirt = [x for x in r['git'].get('dirty_paths') or [] if not x.startswith('results/runs/')]
        if r['git']['head'] != EXPECTED_GIT or code_dirt:
            reasons.append('git %s, dirty outside results/runs/: %s' % (r['git']['head'], code_dirt))
        if r.get('status_exit') != 'ok':
            reasons.append('status_exit %s' % r.get('status_exit'))
        if p not in S5:
            reasons.append('pair not in G9')
        if meta.get('n_P') is not None and p in S5 and meta['n_P'] != S5[p][2]:
            reasons.append('meta n_P %s, table %d' % (meta['n_P'], S5[p][2]))
        last = r['refine_scored'][-1]
        if last['round'] != 5 or last['correct'] != mt['anchors_correct']:
            reasons.append('refine_scored last round %s correct %s, metrics %s' % (last['round'], last['correct'], mt['anchors_correct']))
        c = {'run_id': rid, 'pair': p, 'beta': BETA_OF.get(p), 'ps': PS_OF.get(p), 'k': k, 'm': m, 'd': d,
             'correct': mt['anchors_correct'], 'found': mt['anchors_found'],
             'seconds': r.get('seconds'), 'started': r.get('started_utc'), 'supersedes': r.get('supersedes'),
             'n_repaired': meta.get('n_repaired'), 'records_dirt': bool(r['git'].get('dirty')),
             'reasons': reasons}
        if reasons:
            invalid.append(c)
        else:
            by_key[key].append(c)
    cells = {}
    dup = []
    for key, cs in by_key.items():
        if len(cs) > 1:
            # A later record that names the earlier one in supersedes replaces it.
            sup = [c for c in cs if c['supersedes'] in {x['run_id'] for x in cs}]
            if len(sup) == 1 and len(cs) == 2:
                cells[key] = sup[0]
            else:
                dup.append({'key': list(key), 'run_ids': [c['run_id'] for c in cs]})
                errors.append('cell %s has %d valid records' % (key, len(cs)))
                cells[key] = sorted(cs, key=lambda c: c['started'])[0]
        else:
            cells[key] = cs[0]
    for c in cells.values():
        c['s'] = Fraction(c['correct'], S5[c['pair']][3])
        c['precision'] = (c['correct'] / c['found']) if c['found'] else None
    expected = [(p, k, m, d) for p in PAIRS for (k, m) in rows() for d in DS]
    missing = [key for key in expected if key not in cells]
    extra = [key for key in cells if key not in set(expected)]
    if extra:
        errors.append('cells outside the grid: %s' % extra)
    return recs, cells, invalid, missing, dup


# ---------------------------------------------------------------- statistics
def wilson(x, n):
    if n == 0:
        return None
    ph = x / n
    den = 1 + Z95 ** 2 / n
    cen = (ph + Z95 ** 2 / (2 * n)) / den
    half = Z95 * math.sqrt(ph * (1 - ph) / n + Z95 ** 2 / (4 * n * n)) / den
    return [round(max(0.0, cen - half), 4), round(min(1.0, cen + half), 4)]


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.factorial(n) // (math.factorial(i) * math.factorial(n - i)) for i in range(min(b, c) + 1))
    return min(1.0, 2 * tail / 2 ** n)


def sign_flip_p(values):
    obs = abs(sum(values))
    hits = 0
    for signs in itertools.product((1, -1), repeat=len(values)):
        if abs(sum(s * v for s, v in zip(signs, values))) >= obs:
            hits += 1
    return hits, 2 ** len(values)


def fmt(x, nd=3):
    return ('%.' + str(nd) + 'f') % float(x)


def takes_off(c, cut):
    return c['s'] >= cut


# ---------------------------------------------------------------- analysis at one cut
def analyse(cells, cut, structural):
    sel = lambda **kw: [c for c in cells.values() if all(c[a] == v for a, v in kw.items())]
    to = lambda cs: sum(1 for c in cs if takes_off(c, cut))

    table2 = []
    for b in BETAS:
        for k in KS:
            cs = [c for c in cells.values() if c['beta'] == b and c['k'] == k]
            row = {'beta': b, 'k': k, 'n': len(cs), 'takeoff': to(cs),
                   'by_m': [], 'by_pair': [],
                   's_median': None, 's_min': None, 's_max': None, 'precision_median': None,
                   'wilson95_descriptive': wilson(to(cs), len(cs))}
            for m in MS:
                cm = [c for c in cs if c['m'] == m]
                row['by_m'].append(None if (k == 0 and m == 0) else [to(cm), len(cm)])
            for p in PAIRS_AT[b]:
                cp = [c for c in cs if c['pair'] == p]
                row['by_pair'].append([to(cp), len(cp)])
            if cs:
                ss = [c['s'] for c in cs]
                row['s_median'] = float(statistics.median(ss))
                row['s_min'] = float(min(ss))
                row['s_max'] = float(max(ss))
                pr = [c['precision'] for c in cs if c['precision'] is not None]
                row['precision_median'] = statistics.median(pr) if pr else None
            table2.append(row)

    def kstar(cs_of_k):
        # smallest grid k such that every cell with that k or a larger one takes off
        best = None
        for k in reversed(KS):
            cs = cs_of_k(k)
            if cs and all(takes_off(c, cut) for c in cs):
                best = k
            elif cs:
                break
        return best

    table3 = []
    kst = {}
    for b in BETAS:
        ks = kstar(lambda k: [c for c in cells.values() if c['beta'] == b and c['k'] == k])
        kp = [kstar(lambda k, p=p: [c for c in cells.values() if c['pair'] == p and c['k'] == k]) for p in PAIRS_AT[b]]
        mixed = []
        for k in KS:
            cs = [c for c in cells.values() if c['beta'] == b and c['k'] == k]
            t = to(cs)
            if 0 < t < len(cs):
                mixed.append(k)
        kst[b] = ks
        table3.append({'beta': b, 'kstar': ks, 'kstar_pair': kp, 'mixed_k': mixed})

    preds = collections.OrderedDict()
    # (T1)
    c0 = [c for c in cells.values() if c['k'] == 0]
    preds['T1'] = {'count': to(c0), 'n': len(c0), 'rule': '0 of 54 take off',
                   'by_pair': [[p, to([c for c in c0 if c['pair'] == p]), len([c for c in c0 if c['pair'] == p])] for p in PAIRS],
                   'holds': to(c0) == 0}
    # (T2)
    c50 = [c for c in cells.values() if c['beta'] == '0.1' and c['k'] >= 50]
    c20 = [c for c in cells.values() if c['beta'] == '0.1' and c['k'] == 20]
    preds['T2'] = {'count': to(c50), 'n': len(c50), 'rule': 'beta 0.1, k >= 50: 81 of 81; lean k = 20: 27 of 27',
                   'by_pair': [[p, to([c for c in c50 if c['pair'] == p]), len([c for c in c50 if c['pair'] == p])] for p in PAIRS_AT['0.1']],
                   'holds': to(c50) == len(c50) == 81,
                   'lean_count': to(c20), 'lean_n': len(c20),
                   'lean_by_pair': [[p, to([c for c in c20 if c['pair'] == p]), len([c for c in c20 if c['pair'] == p])] for p in PAIRS_AT['0.1']],
                   'lean_holds': to(c20) == len(c20) == 27}
    # (T3)
    c50 = [c for c in cells.values() if c['beta'] == '0.5' and c['k'] >= 50]
    c10 = [c for c in cells.values() if c['beta'] == '0.5' and c['k'] == 10]
    mixed10 = 0 < to(c10) < len(c10)
    preds['T3'] = {'count': to(c50), 'n': len(c50), 'rule': 'beta 0.5, k >= 50: 81 of 81; and mixed at k = 10',
                   'by_pair': [[p, to([c for c in c50 if c['pair'] == p]), len([c for c in c50 if c['pair'] == p])] for p in PAIRS_AT['0.5']],
                   'part1_holds': to(c50) == len(c50) == 81,
                   'k10_count': to(c10), 'k10_n': len(c10),
                   'k10_by_pair': [[p, to([c for c in c10 if c['pair'] == p]), len([c for c in c10 if c['pair'] == p])] for p in PAIRS_AT['0.5']],
                   'part2_mixed_holds': mixed10,
                   'holds': (to(c50) == len(c50) == 81) and mixed10}
    # (T4) and secondary (a)
    matched = []
    for p in PAIRS:
        for d in DS:
            for k in [20, 50, 100, 200]:
                a = cells.get((p, k, 0, d))
                z = cells.get((p, k, 500, d))
                if a and z:
                    matched.append((p, d, k, takes_off(a, cut), takes_off(z, cut), z['s'] - a['s']))
    differ = [x for x in matched if x[3] != x[4]]
    only0 = sum(1 for x in matched if x[3] and not x[4])
    only500 = sum(1 for x in matched if x[4] and not x[3])
    preds['T4'] = {'count': len(differ), 'n': len(matched), 'rule': 'at most 10 of 108 differ',
                   'by_pair': [[p, sum(1 for x in differ if x[0] == p), sum(1 for x in matched if x[0] == p)] for p in PAIRS],
                   'holds': len(differ) <= 10,
                   'differ_cells': [[x[0], x[1], x[2], 'm0' if x[3] else 'm500'] for x in differ]}
    # (T5)
    t5 = []
    for b in BETAS:
        smallest = min(structural[p] for p in PAIRS_AT[b])
        ks = kst[b]
        ratio = None if ks is None else (None if ks == 0 else Fraction(smallest, ks))
        if ks is None:
            ok, lean = None, None
        elif ks == 0:
            ok, lean = True, True
        else:
            need = 3 if b in ('0.1', '0.3') else Fraction(3, 2)
            ok = ratio >= need
            lean = ratio >= 3
        t5.append({'beta': b, 'smallest_structural_correct': smallest, 'kstar': ks,
                   'ratio': None if ratio is None else float(ratio), 'holds': ok,
                   'lean_3x_holds': lean if b == '0.5' else None})
    decided = [x['holds'] for x in t5]
    preds['T5'] = {'per_beta': t5, 'rule': 'ratio >= 3 at 0.1 and 0.3, >= 1.5 at 0.5 (lean 3)',
                   'holds': None if any(v is None for v in decided) else all(decided),
                   'undecidable_beta': [x['beta'] for x in t5 if x['holds'] is None]}

    secondary_a = {'n_matched': len(matched), 'takeoff_m0_only': only0, 'takeoff_m500_only': only500,
                   'both': sum(1 for x in matched if x[3] and x[4]), 'neither': sum(1 for x in matched if not x[3] and not x[4]),
                   'mcnemar_exact_two_sided_p': mcnemar_exact(only0, only500)}
    per_pair = []
    for p in PAIRS:
        ds = [x[5] for x in matched if x[0] == p]
        per_pair.append((p, (sum(ds, Fraction(0)) / len(ds)) if ds else None, len(ds)))
    vals = [v for _, v, _ in per_pair if v is not None]
    hits, tot = sign_flip_p(vals) if vals else (0, 0)
    secondary_b = {'per_pair': [[p, None if v is None else float(v), n] for p, v, n in per_pair],
                   'median': float(statistics.median(vals)) if vals else None,
                   'min': float(min(vals)) if vals else None, 'max': float(max(vals)) if vals else None,
                   'sum': float(sum(vals, Fraction(0))) if vals else None,
                   'sign_flip_patterns_ge': hits, 'sign_flip_patterns': tot,
                   'sign_flip_exact_two_sided_p': (hits / tot) if tot else None,
                   'n_zero_values': sum(1 for v in vals if v == 0)}

    chains = []
    for m in MS:
        bad = []
        n = 0
        for p in PAIRS:
            for d in DS:
                seq = [(k, cells.get((p, k, m, d))) for k in KS if not (k == 0 and m == 0)]
                seq = [(k, c) for k, c in seq if c is not None]
                if not seq:
                    continue
                n += 1
                seen = None
                for k, c in seq:
                    if takes_off(c, cut):
                        seen = k if seen is None else seen
                    elif seen is not None:
                        bad.append('%s d%d (took off at k=%d, fails at k=%d)' % (p, d, seen, k))
                        break
        chains.append({'m': m, 'chains': n, 'non_monotone': len(bad), 'which': bad})

    full = []
    for row in table2:
        if row['n'] and row['takeoff'] == row['n']:
            pairs_full = sum(1 for x in row['by_pair'] if x[1] and x[0] == x[1])
            full.append({'set': 'beta %s, k %d' % (row['beta'], row['k']), 'n': row['n'],
                         'bound_if_independent': round(0.05 ** (1.0 / row['n']), 4),
                         'pairs_full': pairs_full,
                         'bound_pairs_as_unit': round(0.05 ** (1.0 / pairs_full), 4) if pairs_full else None})
    sets = [('beta 0.1, k >= 50 (T2)', [c for c in cells.values() if c['beta'] == '0.1' and c['k'] >= 50]),
            ('beta 0.5, k >= 50 (T3)', [c for c in cells.values() if c['beta'] == '0.5' and c['k'] >= 50])]
    for b in BETAS:
        if kst[b] is not None:
            sets.append(('beta %s, k >= k* = %d' % (b, kst[b]), [c for c in cells.values() if c['beta'] == b and c['k'] >= kst[b]]))
    for name, cs in sets:
        if cs and to(cs) == len(cs):
            full.append({'set': name, 'n': len(cs), 'bound_if_independent': round(0.05 ** (1.0 / len(cs)), 4),
                         'pairs_full': 3, 'bound_pairs_as_unit': round(0.05 ** (1.0 / 3), 4)})

    return {'cut': float(cut), 'n_takeoff': to(list(cells.values())), 'n_cells': len(cells),
            'table2': table2, 'table3': table3, 'predictions': preds,
            'secondary_a': secondary_a, 'secondary_b': secondary_b, 'chains': chains, 'full_counts': full}


def verdicts(res):
    p = res['predictions']
    return collections.OrderedDict([
        ('T1', p['T1']['holds']), ('T2', p['T2']['holds']), ('T2 lean', p['T2']['lean_holds']),
        ('T3', p['T3']['holds']), ('T4', p['T4']['holds']), ('T5', p['T5']['holds']),
        ('T5 lean', p['T5']['per_beta'][2]['lean_3x_holds'])])


# ---------------------------------------------------------------- output
def write_tsv(name, header, body):
    with open(os.path.join(OUT, name), 'w') as f:
        f.write('\t'.join(header) + '\n')
        for r in body:
            f.write('\t'.join('' if v is None else str(v) for v in r) + '\n')


def main():
    if not os.path.isdir(OUT):
        os.makedirs(OUT)
    den = check_denominators()
    recs, cells, invalid, missing, dup = load_cells()
    structural = {p: den[p]['structural_correct'] for p in PAIRS}

    main_res = analyse(cells, CUT, structural)
    sens = collections.OrderedDict()
    v05 = verdicts(main_res)
    for cut in CUTS_SENS:
        r = analyse(cells, cut, structural)
        changed = sum(1 for c in cells.values() if takes_off(c, cut) != takes_off(c, CUT))
        vc = verdicts(r)
        sens[str(float(cut))] = {'n_takeoff': r['n_takeoff'], 'cells_change_class': changed,
                                 'verdicts': vc,
                                 'predictions_that_change': [k for k in vc if vc[k] != v05[k]],
                                 'kstar': [x['kstar'] for x in r['table3']],
                                 'T4_count': r['predictions']['T4']['count'],
                                 'T1_count': r['predictions']['T1']['count'],
                                 'T2_count': r['predictions']['T2']['count'],
                                 'T3_count': r['predictions']['T3']['count'],
                                 'table2': r['table2']}

    secs = [c['seconds'] for c in cells.values() if c['seconds'] is not None]
    allsecs = secs + [c['seconds'] for c in invalid if c['seconds'] is not None]
    run_ids = sorted(recs)
    result = collections.OrderedDict([
        ('entry', 'G9'), ('expected_git', EXPECTED_GIT),
        ('n_records', len(recs)), ('n_valid_cells', len(cells)), ('n_expected', 621),
        ('missing', [list(x) for x in missing]), ('invalid', [{'run_id': c['run_id'], 'key': [c['pair'], c['k'], c['m'], c['d']], 'reasons': c['reasons']} for c in invalid]),
        ('duplicates', dup), ('errors', errors),
        ('n_cells_tree_dirty_by_records_only', sum(1 for c in cells.values() if c['records_dirt'])),
        ('first_run_id', run_ids[0] if run_ids else None), ('last_run_id', run_ids[-1] if run_ids else None),
        ('seconds_sum', round(sum(allsecs), 1)), ('gpu_hours', round(sum(allsecs) / 3600.0, 4)),
        ('seconds_median', statistics.median(allsecs) if allsecs else None),
        ('n_repaired', {p: {d: sorted({c['n_repaired'] for c in cells.values() if c['pair'] == p and c['d'] == d}) for d in DS} for p in PAIRS}),
        ('denominators', den),
        ('main', main_res), ('sensitivity', sens),
    ])

    def default(o):
        if isinstance(o, Fraction):
            return float(o)
        raise TypeError(o)
    with open(os.path.join(OUT, 'g9_results.json'), 'w') as f:
        json.dump(result, f, indent=1, default=default)

    # raw cells
    write_tsv('g9_cells.tsv', ['run_id', 'pair', 'beta', 'pair_seed', 'k', 'm', 'd', 'final_correct', 'final_found',
                               'b0_correct', 's', 'takeoff_0.5', 'takeoff_0.25', 'takeoff_0.75', 'precision', 'seconds'],
              [[c['run_id'], c['pair'], c['beta'], c['ps'], c['k'], c['m'], c['d'], c['correct'], c['found'],
                S5[c['pair']][3], fmt(c['s'], 4), int(takes_off(c, CUT)), int(takes_off(c, CUTS_SENS[0])),
                int(takes_off(c, CUTS_SENS[1])), None if c['precision'] is None else fmt(c['precision'], 4), c['seconds']]
               for c in sorted(cells.values(), key=lambda c: (c['pair'], c['k'], c['m'], c['d']))])
    # Table G9.2
    t2rows = []
    for cutname, t2 in [('0.5', main_res['table2'])] + [(k, v['table2']) for k, v in sens.items()]:
        for r in t2:
            t2rows.append([cutname, r['beta'], r['k'], r['takeoff'], r['n'],
                           ' / '.join('-' if x is None else '%d/%d' % tuple(x) for x in r['by_m']),
                           ' / '.join('%d/%d' % tuple(x) for x in r['by_pair']),
                           None if r['s_median'] is None else fmt(r['s_median']),
                           None if r['s_min'] is None else fmt(r['s_min']),
                           None if r['s_max'] is None else fmt(r['s_max']),
                           None if r['precision_median'] is None else fmt(r['precision_median']),
                           r['wilson95_descriptive']])
    write_tsv('g9_table2_takeoff.tsv', ['cut', 'beta', 'k', 'takeoff', 'n', 'by_m_0/50/500', 'by_pair_s0/s1/s2',
                                        's_median', 's_min', 's_max', 'precision_median', 'wilson95_descriptive'], t2rows)
    write_tsv('g9_table3_kstar.tsv', ['beta', 'kstar', 'kstar_pair_s0/s1/s2', 'mixed_k'],
              [[r['beta'], r['kstar'], ' / '.join(str(x) for x in r['kstar_pair']), ' '.join(str(x) for x in r['mixed_k'])]
               for r in main_res['table3']])
    pr = main_res['predictions']
    bp = lambda xs: ' / '.join('%d/%d' % (a, b) for _, a, b in xs)
    write_tsv('g9_table4_predictions.tsv', ['prediction', 'count', 'n', 'by_pair', 'extra', 'holds'], [
        ['T1', pr['T1']['count'], pr['T1']['n'], bp(pr['T1']['by_pair']), '', pr['T1']['holds']],
        ['T2', pr['T2']['count'], pr['T2']['n'], bp(pr['T2']['by_pair']),
         'lean k=20: %d/%d (%s)' % (pr['T2']['lean_count'], pr['T2']['lean_n'], bp(pr['T2']['lean_by_pair'])),
         '%s; lean %s' % (pr['T2']['holds'], pr['T2']['lean_holds'])],
        ['T3', pr['T3']['count'], pr['T3']['n'], bp(pr['T3']['by_pair']),
         'k=10: %d/%d (%s), mixed %s' % (pr['T3']['k10_count'], pr['T3']['k10_n'], bp(pr['T3']['k10_by_pair']), pr['T3']['part2_mixed_holds']),
         pr['T3']['holds']],
        ['T4', pr['T4']['count'], pr['T4']['n'], bp(pr['T4']['by_pair']), '', pr['T4']['holds']],
        ['T5', '', '', '', '; '.join('beta %s: %d / %s = %s' % (x['beta'], x['smallest_structural_correct'], x['kstar'],
                                                                 None if x['ratio'] is None else fmt(x['ratio'], 2)) for x in pr['T5']['per_beta']),
         '%s; lean(0.5) %s' % (pr['T5']['holds'], pr['T5']['per_beta'][2]['lean_3x_holds'])]])
    sa, sb = main_res['secondary_a'], main_res['secondary_b']
    write_tsv('g9_table5_wrong_pairs.tsv', ['quantity', 'value'], [
        ['matched cells', sa['n_matched']], ['takeoff at m=0 only', sa['takeoff_m0_only']],
        ['takeoff at m=500 only', sa['takeoff_m500_only']], ['both', sa['both']], ['neither', sa['neither']],
        ['McNemar exact two-sided p', sa['mcnemar_exact_two_sided_p']]] +
        [['mean s(500)-s(0) %s' % p, None if v is None else fmt(v, 4)] for p, v, n in sb['per_pair']] +
        [['median', fmt(sb['median'], 4)], ['min', fmt(sb['min'], 4)], ['max', fmt(sb['max'], 4)],
         ['sum', fmt(sb['sum'], 4)], ['sign-flip patterns with |sum| >= observed', '%d of %d' % (sb['sign_flip_patterns_ge'], sb['sign_flip_patterns'])],
         ['sign-flip exact two-sided p', fmt(sb['sign_flip_exact_two_sided_p'], 4)]])
    write_tsv('g9_table6_chains.tsv', ['m', 'chains', 'non_monotone', 'which'],
              [[c['m'], c['chains'], c['non_monotone'], '; '.join(c['which'])] for c in main_res['chains']])
    write_tsv('g9_table7_sensitivity.tsv', ['cut', 'takeoff_of_cells', 'n_cells', 'change_class_vs_0.5', 'predictions_that_change', 'verdicts', 'kstar_0.1/0.3/0.5'],
              [['0.5', main_res['n_takeoff'], main_res['n_cells'], '', '', json.dumps(v05), ' / '.join(str(x['kstar']) for x in main_res['table3'])]] +
              [[k, v['n_takeoff'], main_res['n_cells'], v['cells_change_class'], ' '.join(v['predictions_that_change']) or 'none',
                json.dumps(v['verdicts']), ' / '.join(str(x) for x in v['kstar'])] for k, v in sens.items()])
    write_tsv('g9_table8_missing_invalid.tsv', ['item', 'count', 'cells'], [
        ['invalid', len(invalid), '; '.join('%s %s' % (c['run_id'], ','.join(c['reasons'])) for c in invalid)],
        ['missing', len(missing), '; '.join('%s k%d m%d d%d' % x for x in missing)],
        ['duplicates', len(dup), json.dumps(dup)]])
    write_tsv('g9_full_counts.tsv', ['set', 'n', 'bound_if_independent', 'pairs_full', 'bound_pairs_as_unit'],
              [[x['set'], x['n'], x['bound_if_independent'], x['pairs_full'], x['bound_pairs_as_unit']] for x in main_res['full_counts']])
    # Figure G9.2: share of cells that take off against the k index
    fig = []
    for r in main_res['table2']:
        fig.append([r['beta'], KS.index(r['k']), r['k'], r['takeoff'], r['n'], fmt(r['takeoff'] / r['n'], 4) if r['n'] else None])
    write_tsv('g9_fig2_coords.tsv', ['beta', 'x_index', 'k', 'takeoff', 'n', 'share'], fig)

    print('records %d, valid cells %d of 621, invalid %d, missing %d, duplicates %d' % (len(recs), len(cells), len(invalid), len(missing), len(dup)))
    print('seconds sum %.1f (%.4f GPU-h)' % (sum(allsecs), sum(allsecs) / 3600.0))
    for b in BETAS:
        pts = ' '.join('(%d,%s)' % (x[1], x[5]) for x in fig if x[0] == b and x[5] is not None)
        print('fig2 beta %s: \\draw plot coordinates {%s};' % (b, pts))
    print('verdicts at 0.5:', json.dumps(v05))
    for k, v in sens.items():
        print('cut %s: takeoff %d, change %d, predictions that change %s' % (k, v['n_takeoff'], v['cells_change_class'], v['predictions_that_change']))
    if errors:
        print('ERRORS:')
        for e in errors:
            print('  ' + e)
        return 2
    print('checks: OK')
    return 0


if __name__ == '__main__':
    sys.exit(main())
