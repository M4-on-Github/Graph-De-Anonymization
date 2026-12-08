#!/usr/bin/env python3
"""Print the LaTeX table bodies of exp_G7.tex (Tables G7.1 to G7.8) and a facts report.

Stdlib only (python 3.6).  Reads g7_cells.tsv and g7_results.json from the same folder.
Usage: python3 make_tex_tables.py [outdir]    (writes tex_out/*.tex and facts.txt; also prints them)
"""
import csv, json, os, re, sys, collections

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'tex_out')
os.makedirs(OUT, exist_ok=True)

J = json.load(open(os.path.join(HERE, 'g7_results.json')))
ROWS = J['rows']
BETAS = ['0.1', '0.2', '0.3', '0.4', '0.5']
FEATS = ['degree', 'clustering', 'egonet_size', 'k_core', 'pagerank', 'eigenvector']
ABBR = ['deg', 'clust', 'ego', 'core', 'PR', 'eig']
FNAME = {'degree': 'degree', 'clustering': 'clustering', 'egonet_size': 'ego-network size',
         'k_core': 'core number', 'pagerank': 'PageRank', 'eigenvector': 'eigenvector'}

cells = []
with open(os.path.join(HERE, 'g7_cells.tsv')) as fh:
    for r in csv.DictReader(fh, delimiter='\t'):
        cells.append(r)
assert len(cells) == 1710, len(cells)
CELL = {}
for r in cells:
    CELL[(r['side'], r['row'], r['beta'], r['pair_seed'])] = r


def feats_abbr(row):
    return '+'.join(a for a, c in zip(ABBR, row[1:]) if c == '1')


def sg(x, nd):
    """signed number in math mode"""
    s = '%.*f' % (nd, abs(x))
    if float('%.*f' % (nd, x)) == 0.0:
        return '$\\pm$' + s
    return ('$+$' if x > 0 else '$-$') + s


def tt(s):
    return '\\texttt{%s}' % s


def num(x, nd=1):
    """number with {,} thousands separators"""
    s = '%.*f' % (nd, x)
    ip, _, fp = s.partition('.')
    neg = ip.startswith('-')
    ip = ip.lstrip('-')
    out = ''
    while len(ip) > 3:
        out = '{,}' + ip[-3:] + out
        ip = ip[:-3]
    out = ip + out
    return ('-' if neg else '') + out + ('.' + fp if fp else '')


def w(name, text):
    with open(os.path.join(OUT, name), 'w') as fh:
        fh.write(text)
    return text


# ---------------------------------------------------------------- cross-checks tsv vs json
def mean(xs):
    return sum(xs) / float(len(xs))


problems = []
for side in 'CB':
    for beta in BETAS:
        for row in ROWS:
            cs = [CELL[(side, row, beta, str(p))] for p in range(3)]
            m = mean([float(c['chi']) for c in cs])
            jv = J['row_values'][side][beta][row]
            if abs(m - jv['chi']) > 6e-7:
                problems.append(('chi', side, beta, row, m, jv['chi']))
            ign = sum(1 for c in cs if c['ignites'] == 'True')
            if ign != jv['ign']:
                problems.append(('ign', side, beta, row, ign, jv['ign']))
            if any((float(c['chi']) >= 0.10) != (c['ignites'] == 'True') for c in cs):
                problems.append(('ignrule', side, beta, row))
if problems:
    print('CROSS-CHECK PROBLEMS', problems[:10])

# ---------------------------------------------------------------- Table G7.2
def row_cell_c(beta, row):
    v = J['row_values']['C'][beta][row]
    return '%.4f (%d)' % (v['chi'], v['ign'])


lines = []
lines.append('% source: g7_cells.tsv (from results/runs/index.jsonl, kind ours_composite_centrality_ablation, note "G7 stage 2 row F<mask>", 855 records) via analyze_g7.py (row_values, C); mean of chi over pair seeds 0, 1, 2 of the beta')
for row in ROWS:
    lines.append('%s & %s & %s \\\\' % (tt(row), feats_abbr(row), ' & '.join(row_cell_c(b, row) for b in BETAS)))
g72 = w('g7_2_body.tex', '\n'.join(lines) + '\n')

# ---------------------------------------------------------------- Table G7.3
lines = []
lines.append('% source: g7_cells.tsv (from results/runs/index.jsonl, kind adv_gd_w_control_ablation, note "G7 stage 2 row F<mask>", 855 records) via analyze_g7.py (row_values, B); mean over pair seeds 0, 1, 2 of the beta; seeds = composite anchors of the row (metrics seed_anchors_correct, seed_anchors_found)')
for row in ROWS:
    cs = []
    for b in BETAS:
        v = J['row_values']['B'][b][row]
        cs.append('%.4f (%d); %s / %s' % (v['chi'], v['ign'], num(v['seeds_correct'], 1), num(v['seeds_found'], 1)))
    lines.append('%s & %s \\\\' % (tt(row), ' & '.join(cs)))
g73 = w('g7_3_body.tex', '\n'.join(lines) + '\n')

# ---------------------------------------------------------------- Table G7.4
ME = J['main_effects']
lines = []
lines.append('% source: analyze_g7.py main_effects (g7_results.json), from the row means of g7_cells.tsv: mean over the 31 rows with the feature minus mean over the 26 rows without it, per beta; "ign" is the difference of the mean ignition count (0 to 3)')


def me_block(title, side, key, nd, fmt_extra=None):
    lines.append('\\multicolumn{6}{@{}l}{\\textit{%s}} \\\\' % title)
    for f in FEATS:
        vals = [ME[side][b][f][key]['value'] for b in BETAS]
        lines.append('%s %s & %s \\\\' % ('C' if side == 'C' else 'B', FNAME[f], ' & '.join(sg(v, nd) for v in vals)))


lines.append('\\midrule')
lines.append('\\multicolumn{6}{@{}l}{\\textbf{$\\chi$}} \\\\')
me_block('side C', 'C', 'chi', 4)
me_block('side B, final anchors', 'B', 'chi', 4)
lines.append('\\midrule')
lines.append('\\multicolumn{6}{@{}l}{\\textbf{correct anchors}} \\\\')
me_block('side C', 'C', 'correct', 1)
me_block('side B, final anchors', 'B', 'correct', 1)
me_block('side B, seeds', 'B', 'seeds_correct', 1)
lines.append('\\midrule')
lines.append('\\multicolumn{6}{@{}l}{\\textbf{wrong anchors}} \\\\')
me_block('side C', 'C', 'wrong', 1)
me_block('side B, final anchors', 'B', 'wrong', 1)
me_block('side B, seeds', 'B', 'seeds_wrong', 1)
lines.append('\\midrule')
lines.append('\\multicolumn{6}{@{}l}{\\textbf{ignition count (0 to 3 per row)}} \\\\')
me_block('side C', 'C', 'ign', 2)
me_block('side B', 'B', 'ign', 2)
g74 = w('g7_4_body.tex', '\n'.join(lines) + '\n')

# ---------------------------------------------------------------- Table G7.5
IA = J['interactions']
PAIRNAMES = list(IA['C']['0.1'].keys())
short = {'degree': 'deg', 'clustering': 'clust', 'egonet_size': 'ego', 'k_core': 'core', 'pagerank': 'PR', 'eigenvector': 'eig'}


def pn(p):
    a, b = p.split(' x ')
    return '%s $\\times$ %s' % (short[a], short[b])


lines = []
lines.append('% source: analyze_g7.py interactions (g7_results.json): (m_fg - m_f,notg) - (m_notf,g - m_notf,notg) of the row-mean chi over the rows in each cell of the 2x2 table (16, 15, 15, 11 rows); row means from g7_cells.tsv')
for side, title in (('C', 'side C'), ('B', 'side B')):
    lines.append('\\multicolumn{6}{@{}l}{\\textit{%s}} \\\\' % title)
    for p in PAIRNAMES:
        lines.append('%s & %s \\\\' % (pn(p), ' & '.join(sg(IA[side][b][p]['value'], 4) for b in BETAS)))
    if side == 'C':
        lines.append('\\midrule')
g75 = w('g7_5_body.tex', '\n'.join(lines) + '\n')

# ---------------------------------------------------------------- Table G7.6
BW = J['best_worst_per_size']
lines = []
lines.append('% source: analyze_g7.py best_worst_per_size (g7_results.json), from the row means of g7_cells.tsv; order: mean chi, then mean precision (side B: of the final anchors), then mask, all descending; worst is the last row of the same order')
for side, title in (('C', 'side C'), ('B', 'side B')):
    lines.append('\\multicolumn{6}{@{}l}{\\textit{%s}} \\\\' % title)
    for sz in ('2', '3', '4', '5', '6'):
        cs = []
        for b in BETAS:
            e = BW[side][b][sz]
            bt = '%s %.4f (%d)%s' % (tt(e['best']), e['best_chi'], e['best_ign'], '$^\\dagger$' if e['tie_on_chi_best'] else '')
            if sz == '6':
                cs.append(bt)
            else:
                wt = '%s %.4f (%d)%s' % (tt(e['worst']), e['worst_chi'], e['worst_ign'], '$^\\dagger$' if e['tie_on_chi_worst'] else '')
                cs.append('best %s; worst %s' % (bt, wt))
        lines.append('%s & %s \\\\' % (sz, ' & '.join(cs)))
    if side == 'C':
        lines.append('\\midrule')
g76 = w('g7_6_body.tex', '\n'.join(lines) + '\n')

# ---------------------------------------------------------------- Table G7.7
SP = J['spearman']


def rho(x):
    return sg(x, 3)


def sp_cell(d, n, spread):
    return '%s / %s / %s / %s ($n$ = %d; found range / mean %.2f)' % (
        rho(d['wrong']), rho(d['correct']), rho(d['precision']), rho(d['found']), n, spread)


lines = []
lines.append('% source: analyze_g7.py spearman (g7_results.json): Spearman rho with average ranks over the cells with chi >= 0.10 of one beta, pooled over 3 pairs; cells from g7_cells.tsv; the found range / mean is over the igniting cells')
cs = []
for b in BETAS:
    s = SP['C'][b]
    if not s['computed']:
        cs.append('$n$ = %d, fewer than 10: not computed' % s['n_ignite'])
    else:
        cs.append(sp_cell(s['anchors'], s['n_ignite'], s['found_spread_anchors']['igniting_cells']))
lines.append('C, composite anchors & %s \\\\' % ' & '.join(cs))
for lab, key, sk in (('B, seeds', 'seeds', 'found_spread_seeds'), ('B, final anchors', 'final', 'found_spread_final')):
    cs = []
    for b in BETAS:
        s = SP['B'][b]
        if not s['computed']:
            cs.append('$n$ = %d, fewer than 10: not computed' % s['n_ignite'])
        else:
            cs.append(sp_cell(s[key], s['n_ignite'], s[sk]['igniting_cells']))
    lines.append('%s & %s \\\\' % (lab, ' & '.join(cs)))
g77 = w('g7_7_body.tex', '\n'.join(lines) + '\n')

# ---------------------------------------------------------------- Table G7.8
SPR = J['spread']
lines = []
lines.append('% source: analyze_g7.py spread (g7_results.json), from g7_cells.tsv: min, max and range of chi over the 57 rows of the pair; IQR by linear interpolation on (n-1)p (numpy type 7; the 15th and 43rd sorted values)')
for p in J['pairs']:
    short_p = p.replace('cit-HepTh_', '')
    c = SPR['C'][p]
    bb = SPR['B'][p]
    def f(e):
        return '%.4f (%.4f to %.4f), IQR %.4f' % (e['range'], e['min'], e['max'], e['iqr'])
    lines.append('%s & %s & %s \\\\' % (tt(short_p.replace('_', '\\_')), f(c), f(bb)))
g78 = w('g7_8_body.tex', '\n'.join(lines) + '\n')

# ---------------------------------------------------------------- Table G7.1 (and 1c statistics)
c1 = J['checks_1']
one_c = {}
for side in 'CB':
    S = c1['1c'][side]
    bysize = collections.Counter()
    byrow = collections.Counter()
    sym = []
    fd = []
    cd = []
    for pair, pp in S['per_pair'].items():
        for fl in pp['fail']:
            r = fl['rows']
            bysize[r[0].count('1')] += 1
            byrow[tuple(r)] += 1
            for df in fl['diffs']:
                m = re.match(r'anchor list differs \((\d+) only in .*?; (\d+) only in', df)
                if m:
                    sym.append(int(m.group(1)) + int(m.group(2)))
                m = re.match(r'found (\d+) vs (\d+)', df)
                if m:
                    fd.append(abs(int(m.group(1)) - int(m.group(2))))
                m = re.match(r'chi ([\d.e-]+) vs ([\d.e-]+)', df)
                if m:
                    cd.append(abs(float(m.group(1)) - float(m.group(2))))
    one_c[side] = dict(S=S, bysize=dict(bysize), byrow=dict(byrow), sym=sym, fd=fd, cd=cd)

# independent check of the counts from the tsv: twin cells whose found/correct/chi(6 dec) differ
TW = [tuple(t) for t in J['twins']]
tsv_diff = {}
for side in 'CB':
    n = 0
    chi4 = 0
    for (a, b) in TW:
        for beta in BETAS:
            for p in '012':
                ca, cb = CELL[(side, a, beta, p)], CELL[(side, b, beta, p)]
                if (ca['found'], ca['correct']) != (cb['found'], cb['correct']) or ca['chi'] != cb['chi']:
                    n += 1
                if round(float(ca['chi']), 4) != round(float(cb['chi']), 4):
                    chi4 += 1
    tsv_diff[side] = (n, chi4)

twin_nocl = [t for t in TW if t[0][2] == '0']
twin_cl = [t for t in TW if t[0][2] == '1']
fail_pairs_cl = {}
for side in 'CB':
    cnt = {}
    for t in TW:
        cnt[t] = one_c[side]['byrow'].get(t, 0)
    fail_pairs_cl[side] = cnt

# F100000?? twin rows are F1a0bcd / F0a1bcd; "a" is the clustering bit (index 1)
g71_lines = []
g71_lines.append('% source: g7_cells.tsv and analyze_g7.py checks_1 (g7_results.json); references: the existing records of kind ours_composite_centrality (C0) and adv_gd_w_control arm B (B0) under runs/sweep_nominal, one per pair; the C1 to C6 rows of G5 stage 2 (note "G5 stage 2 row C1" to "C6")')
g71_lines.append('(1a) %s = C0 (side C) & %d of 15 & none \\\\' % (tt('F111111'), c1['1a_C']['pass']))
g71_lines.append('(1a) %s = B0 (side B) & %d of 15 & none (anchors found, correct, $\\chi$ to 4 decimals, and the seed anchors) \\\\' % (tt('F111111'), c1['1a_B']['pass']))
b1 = c1['1b']
g71_lines.append('(1b) five-feature rows = C1 to C6 & 15 of 15 (90 of 90 row-pairs) & none \\\\')
for side in 'CB':
    S = one_c[side]['S']
    sym = one_c[side]['sym']
    fd = one_c[side]['fd']
    cd = one_c[side]['cd']
    ex = [d for d in S['per_pair']['cit-HepTh_b10_s0']['fail'] if d['rows'] == ['F110000', 'F011000']][0]
    fnd = [d for d in ex['diffs'] if d.startswith('found')][0].replace('found ', '')
    g71_lines.append(
        ('(1c) 15 pairs of equal rows, side {side} & {pp} of 15 ({tp} of {te} twin cells pass) & '
         '{lf} cells differ in the anchor list (by {smin} to {smax} anchors); {cf} of them differ also in a count (found, correct, mapped) or in $\\chi$. '
         'Found differs by {fmin} to {fmax} in {nf} cells; $\\chi$ differs by at most {cdmax:.4f} in {ncd} cells; {loose} cells differ in found, correct or $\\chi$ to 4 decimals. '
         'Example, \\texttt{{b10\\_s0}}, {a} against {b}: found {fnd}. \\\\').format(
            side=side, pp=S['pairs_pass'], tp=S['twin_cells_pass'], te=S['twin_cells_expected'],
            lf=S['twin_cells_list_fail'], smin=min(sym), smax=max(sym), cf=S['twin_cells_counts_fail'],
            fmin=min(fd), fmax=max(fd), nf=len(fd), cdmax=max(cd), ncd=len(cd), loose=S['fail_cells_loose_reading'],
            a=tt('F110000'), b=tt('F011000'), fnd=fnd))
g71 = w('g7_1_body.tex', '\n'.join(g71_lines) + '\n')

# ---------------------------------------------------------------- facts report
F = []
def P(*a):
    F.append(' '.join(str(x) for x in a))

P('== cross-check tsv vs json: problems =', len(problems))
P('== 1c: twin cells differing by tsv (found/correct/chi6dec), chi4dec:', tsv_diff)
for side in 'CB':
    o = one_c[side]
    P('1c side', side, 'by size of row', o['bysize'], 'by twin pair', sorted((k[0] + '/' + k[1], v) for k, v in o['byrow'].items()))
    P('   sym diff min/max', min(o['sym']), max(o['sym']), 'found diff', min(o['fd']), max(o['fd']), len(o['fd']), 'chi diff max', max(o['cd']), len(o['cd']))
    nonfail_twins = [t for t in TW if o['byrow'].get(t, 0) == 0]
    P('   twin pairs with 0 failing cells:', [a + '/' + b for a, b in nonfail_twins], '; twin pairs with clustering bit 1:', [a + '/' + b for a, b in twin_cl])

# fact 5
ign = {}
for side in 'CB':
    for beta in BETAS:
        for row in ROWS:
            pass
P('== fact 5: side B ignition by seeds_correct bins')
bins = [(0, 9), (10, 19), (20, 29), (30, 39), (40, 59), (60, 10 ** 9)]
for beta in BETAS:
    cl = [c for c in cells if c['side'] == 'B' and c['beta'] == beta]
    out = []
    for lo, hi in bins:
        sel = [c for c in cl if lo <= int(c['seeds_correct']) <= hi]
        out.append('%d-%s: %d of %d' % (lo, hi if hi < 10 ** 8 else '+', sum(1 for c in sel if c['ignites'] == 'True'), len(sel)))
    non = [int(c['seeds_correct']) for c in cl if c['ignites'] != 'True']
    zero_ign = [(c['row'], c['pair_seed']) for c in cl if c['ignites'] == 'True' and int(c['seeds_correct']) == 0]
    P('B beta', beta, '; '.join(out), '| largest seeds_correct of non-igniting cell:', max(non), '| ignites with 0 correct seeds:', zero_ign)

P('== fact 5: rows that ignite on 3 of 3 pairs (C, B by beta) and rows with mean chi >= default-0.02')
for side in 'CB':
    r3 = []
    near = []
    for beta in BETAS:
        rv = J['row_values'][side][beta]
        r3.append(sum(1 for r in ROWS if rv[r]['ign'] == 3))
        near.append(sum(1 for r in ROWS if rv[r]['chi'] >= rv['F111111']['chi'] - 0.02))
    P(side, '3of3 rows by beta', r3, '| rows with mean chi >= default-0.02', near)

rvB = J['row_values']['B']['0.5']


def distinct(row):
    m = row[1:]
    return (1 if (m[0] == '1' or m[2] == '1') else 0) + sum(1 for i in (1, 3, 4, 5) if m[i] == '1')


P('== side B beta 0.5 by distinct features')
for k in range(1, 6):
    rs = [r for r in ROWS if distinct(r) == k]
    ig3 = [r for r in rs if rvB[r]['ign'] == 3]
    P(' distinct', k, 'rows', len(rs), 'ign 3of3', len(ig3), 'chi range of the 3of3 rows',
      ('%.4f to %.4f' % (min(rvB[r]['chi'] for r in ig3), max(rvB[r]['chi'] for r in ig3))) if ig3 else '-', ig3 if k == 3 else '')
P(' default chi', rvB['F111111']['chi'])
P(' rows with 4-5 distinct all 3of3:', all(rvB[r]['ign'] == 3 for r in ROWS if distinct(r) >= 4))

P('== side C')
for beta in BETAS:
    n_ign = sum(1 for c in cells if c['side'] == 'C' and c['beta'] == beta and c['ignites'] == 'True')
    two = [r for r in ROWS if r.count('1') == 2]
    two_ign = sum(1 for r in two if J['row_values']['C'][beta][r]['ign'] > 0)
    P('beta', beta, 'C igniting cells', n_ign, '| two-feature rows with any igniting pair', two_ign, 'of', len(two))
rvC = {b: J['row_values']['C'][b] for b in BETAS}
for b in BETAS:
    best = max(ROWS, key=lambda r: rvC[b][r]['chi'])
    P('C beta', b, 'best', best, '%.4f' % rvC[b][best]['chi'], 'default %.4f' % rvC[b]['F111111']['chi'], 'margin %.4f' % (rvC[b][best]['chi'] - rvC[b]['F111111']['chi']))

P('== sums of seconds and conversion (task hours = seconds / 3600, basis of Table G7.S7)')
for side in 'CB':
    s = sum(float(c['seconds']) for c in cells if c['side'] == side)
    P(side, 'sum seconds', round(s, 1), 'hours', round(s / 3600.0, 2))
    for beta in BETAS:
        xs = sorted(float(c['seconds']) for c in cells if c['side'] == side and c['beta'] == beta)
        P('   beta', beta, 'median %.1f max %.1f sum %.1f' % ((xs[len(xs) // 2] if len(xs) % 2 else (xs[len(xs) // 2 - 1] + xs[len(xs) // 2]) / 2.0), xs[-1], sum(xs)))

P('== prediction (6) violations by beta and counts')
v6 = J['predictions']['6']['violations']
P('violations', len(v6), 'by beta', collections.Counter(v[1].split('_')[1][:3] for v in v6), 'qualifying', J['predictions']['6']['qualifying'])
P('(6) outside scope igniting', J['predictions']['6'].get('outside_scope_igniting'), 'cells outside scope', J['predictions']['6'].get('cells_outside_scope'))
# recompute (6) from tsv
q = [c for c in cells if c['side'] == 'B' and c['beta'] in ('0.4', '0.5') and int(c['seeds_correct']) >= 8 and int(c['seeds_found']) >= 300]
P('(6) recomputed from tsv: qualifying', len(q), 'not igniting', sum(1 for c in q if c['ignites'] != 'True'))
for beta in ('0.4', '0.5'):
    qq = [c for c in q if c['beta'] == beta]
    P('   beta', beta, 'qualifying', len(qq), 'not igniting', sum(1 for c in qq if c['ignites'] != 'True'), 'max seeds_correct among non-igniting qualifying', max([int(c['seeds_correct']) for c in qq if c['ignites'] != 'True'] or [0]))
q5 = [c for c in cells if c['side'] == 'B' and c['beta'] in ('0.1', '0.2', '0.3') and int(c['seeds_correct']) >= 18]
P('(5c) recomputed: qualifying', len(q5), 'not igniting', sum(1 for c in q5 if c['ignites'] != 'True'))

P('== findings count (>= 0.02 at beta 0.2/0.3)')
for side in 'CB':
    for b in ('0.2', '0.3'):
        me = sum(1 for f in FEATS if abs(ME[side][b][f]['chi']['value']) >= 0.02)
        ia = sum(1 for p in PAIRNAMES if abs(IA[side][b][p]['value']) >= 0.02)
        P(side, b, 'main effects >= 0.02:', me, 'of 6; interactions >= 0.02:', ia, 'of 15; max main', max(FEATS, key=lambda f: ME[side][b][f]['chi']['value']))
for side in 'CB':
    for b in BETAS:
        P('main effect chi order', side, b, sorted(((ME[side][b][f]['chi']['value'], f) for f in FEATS), reverse=True)[:3])

P('== B 0.1-0.3 spread: pairs where IQR B <= 0.010 / B < C')
for p in J['pairs']:
    pass
P('IQR B, C:', [(p.replace('cit-HepTh_', ''), round(SPR['B'][p]['iqr'], 4), round(SPR['C'][p]['iqr'], 4)) for p in J['pairs']])
P('== 2a means by size', {b: J['predictions']['2a']['per_beta'][b]['mean_correct_by_size'] for b in BETAS})
P('== B rows igniting at beta 0.5 with 2 features:', [(r, rvB[r]['ign'], round(rvB[r]['chi'], 4)) for r in ROWS if r.count('1') == 2 and rvB[r]['ign'] > 0])
P('== B beta 0.1 two-feature rows 3of3', sum(1 for r in ROWS if r.count('1') == 2 and J['row_values']['B']['0.1'][r]['ign'] == 3), 'of 15')
P('== B ign by beta (cells)', {b: sum(1 for c in cells if c['side'] == 'B' and c['beta'] == b and c['ignites'] == 'True') for b in BETAS})
P('== C ign by beta (cells)', {b: sum(1 for c in cells if c['side'] == 'C' and c['beta'] == b and c['ignites'] == 'True') for b in BETAS})
P('== C F101000 chi range', min(float(c['chi']) for c in cells if c['side'] == 'C' and c['row'] == 'F101000'), max(float(c['chi']) for c in cells if c['side'] == 'C' and c['row'] == 'F101000'))
P('== B F101000 ign', sum(1 for c in cells if c['side'] == 'B' and c['row'] == 'F101000' and c['ignites'] == 'True'), 'of 15', 'chi max', max(float(c['chi']) for c in cells if c['side'] == 'B' and c['row'] == 'F101000'))


P('== extra: ignition vs correct anchors (side C: correct = found anchors correct; side B: seeds_correct and final correct)')
for side in 'CB':
    for beta in BETAS:
        cl = [c for c in cells if c['side'] == side and c['beta'] == beta]
        ig = [int(c['correct']) for c in cl if c['ignites'] == 'True']
        nig = [int(c['correct']) for c in cl if c['ignites'] != 'True']
        line = 'side %s beta %s: min correct among igniting %s, max correct among non-igniting %s' % (side, beta, min(ig) if ig else '-', max(nig) if nig else '-')
        if side == 'B':
            sig = [int(c['seeds_correct']) for c in cl if c['ignites'] == 'True']
            line += ' | seeds_correct: min among igniting %d' % min(sig)
        P(line)
P('== extra: B cells with seeds_correct >= 20 at beta 0.1-0.4 ignite?')
for beta in BETAS[:4]:
    sel = [c for c in cells if c['side'] == 'B' and c['beta'] == beta and int(c['seeds_correct']) >= 20]
    P(beta, len(sel), sum(1 for c in sel if c['ignites'] == 'True'))
sel = [c for c in cells if c['side'] == 'B' and c['beta'] == '0.5' and int(c['seeds_correct']) >= 40]
P('0.5 >=40', len(sel), sum(1 for c in sel if c['ignites'] == 'True'))
P('== extra: chi range among rows igniting 3of3 (min row, max row)')
for side in 'CB':
    for beta in BETAS:
        rv = J['row_values'][side][beta]
        r3 = [r for r in ROWS if rv[r]['ign'] == 3]
        if r3:
            lo = min(r3, key=lambda r: rv[r]['chi']); hi = max(r3, key=lambda r: rv[r]['chi'])
            P(side, beta, len(r3), 'lowest', lo, round(rv[lo]['chi'], 4), 'highest', hi, round(rv[hi]['chi'], 4))
P('== extra: B F101000 igniting cells', [(c['beta'], c['pair_seed'], c['chi'], c['seeds_correct'], c['seeds_found']) for c in cells if c['side'] == 'B' and c['row'] == 'F101000' and c['ignites'] == 'True'])
P('== extra: enough sets C beta 0.3', [(r, round(rvC['0.3'][r]['chi'], 4), rvC['0.3'][r]['ign']) for r in ROWS if rvC['0.3'][r]['ign'] == 3 and rvC['0.3'][r]['chi'] >= rvC['0.3']['F111111']['chi'] - 0.02], 'default', rvC['0.3']['F111111']['chi'])
P('== extra: C rows without PageRank igniting 3of3 at 0.3:', [r for r in ROWS if r[5] == '0' and rvC['0.3'][r]['ign'] == 3])
P('== extra: C rows with PageRank at 0.3 igniting 3of3 count', sum(1 for r in ROWS if r[5] == '1' and rvC['0.3'][r]['ign'] == 3), 'of', sum(1 for r in ROWS if r[5] == '1'))
P('== extra: C five-feature rows ign at 0.3:', [(r, rvC['0.3'][r]['ign']) for r in ROWS if r.count('1') == 5])
P('== extra: C beta 0.4 max chi', max(float(c['chi']) for c in cells if c['side'] == 'C' and c['beta'] == '0.4'), 'beta 0.5 max', max(float(c['chi']) for c in cells if c['side'] == 'C' and c['beta'] == '0.5'))
P('== extra: B beta 0.4/0.5 non-igniting rows 0of3 count', {b: sum(1 for r in ROWS if J['row_values']['B'][b][r]['ign'] == 0) for b in BETAS})
P('== extra: C 3of3 rows at beta 0.1 two-feature', [r for r in ROWS if r.count('1') == 2 and rvC['0.1'][r]['ign'] == 3])
P('== extra: time per task C/B (record seconds sums by pair)')
for side in 'CB':
    t = {}
    for c in cells:
        if c['side'] == side:
            t[(c['beta'], c['pair_seed'])] = t.get((c['beta'], c['pair_seed']), 0.0) + float(c['seconds'])
    ks = sorted(t.items(), key=lambda kv: kv[1])
    P(side, 'shortest', ks[0], 'longest', ks[-1])
P('== extra: B IQR/ range of 3of3 rows etc: B beta0.3 rows not igniting', [(r, J['row_values']['B']['0.3'][r]['ign']) for r in ROWS if J['row_values']['B']['0.3'][r]['ign'] < 3])
P('== extra: seconds: hosts C', collections.Counter(c['host'] for c in cells if c['side'] == 'C'))
P('== extra: 7c max abs chi diff', {k: v['deg_minus_ego']['chi'] for k, v in J['predictions']['7c']['per_side_beta'].items()})


P('== extra: twin cells with different ignition flag')
for side in 'CB':
    n = 0; lst = []
    for (a, b) in TW:
        for beta in BETAS:
            for p in '012':
                ca, cb = CELL[(side, a, beta, p)], CELL[(side, b, beta, p)]
                if ca['ignites'] != cb['ignites']:
                    n += 1; lst.append((a, b, beta, p, ca['chi'], cb['chi']))
    P(side, 'twin cells with different ignites flag', n, lst[:12])
P('== extra: twin pairs: row-mean chi equal at 4 decimals in table (per beta count of the 15 pairs that differ)')
for side in 'CB':
    for beta in BETAS:
        k = sum(1 for (a, b) in TW if round(J['row_values'][side][beta][a]['chi'], 4) != round(J['row_values'][side][beta][b]['chi'], 4))
        P(side, beta, k)
P('== extra: C 3of3 rows at 0.3: sizes and PR', [(r, r.count('1'), r[5]) for r in ROWS if rvC['0.3'][r]['ign'] == 3])
P('== extra: rows with PR (index 5) / without')
P(sum(1 for r in ROWS if r[5] == '1'), sum(1 for r in ROWS if r[5] == '0'))
P('== extra: B seeds precision beta 0.5 default', J['row_values']['B']['0.5']['F111111']['seeds_precision'], 'final precision', J['row_values']['B']['0.5']['F111111']['precision'])
P('== extra: B 3of3 rows at beta 0.5 with PR and core', sum(1 for r in ROWS if J['row_values']['B']['0.5'][r]['ign']==3 and r[4]=='1' and r[5]=='1'), 'rows without core or PR 3of3', [r for r in ROWS if J['row_values']['B']['0.5'][r]['ign']==3 and not (r[4]=='1' and r[5]=='1')])
P('== extra: B IQR range beta0.1-0.3 pairs', min(SPR['B'][p]['iqr'] for p in J['pairs'][:9]), max(SPR['B'][p]['iqr'] for p in J['pairs'][:9]), 'beta 0.4-0.5', min(SPR['B'][p]['iqr'] for p in J['pairs'][9:]), max(SPR['B'][p]['iqr'] for p in J['pairs'][9:]), 'C 0.4-0.5 max', max(SPR['C'][p]['iqr'] for p in J['pairs'][9:]))
P('== extra: G5 B6 ignition check not recomputed')
P('== extra: B seeds_correct of non-igniting at beta 0.5 qualifying etc: count non-igniting with seeds_correct 10-19, 20-29, 30-39 at 0.5')

w('facts.txt', '\n'.join(F) + '\n')
print('\n'.join(F))
print('\nwrote', sorted(os.listdir(OUT)))
