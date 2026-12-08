# builds the G4 block (part 7b) of the deck
def f(v): 
    s = ("%.4f" % v).rstrip('0').rstrip('.')
    return s if s else "0"

SEP = "%----------------------------------------------------------------------------------------------------\n"
out = []

# ---------- frame G4-1: question, design, stop rule
out.append(SEP + r'''\begin{frame}[t]{G4: Gplus at higher noise, $\beta$ 0.6, 0.7 and 0.8}

\footnotesize
\textbf{Question.} On Gplus, at which $\beta$ above 0.5 do A, B and C stop igniting, and does B stay above C? A, B and C are the pipelines defined earlier; a cell \emph{ignites} if $\chi\ge 0.10$.
% source: exp_G4.tex line 19 (question), line 24 (names of G3)

\smallskip
\textbf{Design.} Pair seeds 0, 1, 2 at each of the three $\beta$: 9 new pairs, with overlap targets $(1-\beta)^2=0.16,\ 0.09,\ 0.04$. One run per pipeline and pair (27 cells), A with align seed 0, GAE seed 0. Exploratory. Planned and approved 2026-11-26.
% source: exp_G4.tex lines 6, 12, 25, 43 (Procedure), Table G4.S3 (27 cells), line 168 (approval)

\smallskip
\textbf{Stop rule.} If a pipeline ignites on 0 of the 3 pairs at some $\beta$, it is not run at a higher $\beta$. C is exempt: it runs on all 9 pairs.
% source: exp_G4.tex Procedure steps 7 and 12 (lines 28, 33); decision D-G4.1 (line 172)

\medskip
\centering
\begin{tikzpicture}[node distance=0.3cm]
\node[stage,text width=1.9cm] (p) {\textbf{Pairs}\\ all 9 made first};
\node[stage,text width=1.9cm,right=of p] (s1) {\textbf{$\beta$ 0.6}\\ A, then B};
\node[diamond,aspect=2,draw=ink!70,fill=soft,font=\tiny,align=center,inner sep=0pt,right=of s1] (r1) {stop\\ rule};
\node[stage,text width=1.9cm,right=of r1] (s2) {\textbf{$\beta$ 0.7}\\ A and B, if they continue};
\node[diamond,aspect=2,draw=ink!70,fill=soft,font=\tiny,align=center,inner sep=0pt,right=of s2] (r2) {stop\\ rule};
\node[stage,text width=1.9cm,right=of r2] (s3) {\textbf{$\beta$ 0.8}\\ A and B, if they continue};
\draw[flow] (p)--(s1); \draw[flow] (s1)--(r1); \draw[flow] (r1)--(s2); \draw[flow] (s2)--(r2); \draw[flow] (r2)--(s3);
\node[ccstage,text width=1.9cm,below=0.4cm of p] (c) {\textbf{C}\\ all 9 pairs, CPU};
\draw[flow] (p)--(c);
\node[under,text width=5.5cm,right=0.2cm of c,align=left] {C does not wait for the stop rule};
\end{tikzpicture}
% source: exp_G4.tex Table G4.S3 (stages P, C, 1, 2, 3); Procedure steps 4 to 12 (lines 25-33)

\takeaway{The question is where each pipeline stops. The stop rule only saves runs of A and B.}
\end{frame}

''')

# ---------- frame G4-2: predictions
out.append(SEP + r'''\begin{frame}[t]{G4: what we predicted before the runs (2026-11-26)}

\centering\footnotesize
\renewcommand{\arraystretch}{1.0}
\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%
\begin{tabular}{@{}rp{12.9cm}@{}}
\toprule
(1) & \textbf{Pairs.} The measured overlap of each of the 9 pairs is within 0.001 of $(1-\beta)^2$. \\
(2) & \textbf{Matchable nodes.} Fewer than 100{,}395 on each $\beta$ 0.6 pair, and fewer at each higher $\beta$ for the same pair seed. \\
(3) & \textbf{C anchors, $\beta$ 0.6.} Fewer than 1{,}561 correct anchors and a precision below 0.5183 (the G3 values at $\beta$ 0.5). \\
(4) & \textbf{C, $\beta$ 0.6 (lean).} Ignites on all 3 pairs, with $\chi$ from 0.30 to 0.45. \\
(5) & \textbf{B, $\beta$ 0.6 (lean).} Ignites on all 3 pairs, with $\chi$ from 0.38 to 0.50 and a final anchor precision of at least 0.70. \\
(6) & \textbf{B $-$ C} is at least $+$0.03 on each $\beta$ 0.6 pair where both ignite. \\
(7) & \textbf{A, $\beta$ 0.6 (lean).} Ignites on at most 1 of the 3 pairs. \\
(8) & \textbf{Order.} On each pair seed, the $\chi$ of each pipeline that runs is lower at each higher $\beta$. \\
\bottomrule
\end{tabular}}
% source: exp_G4.tex line 165 (predictions (1) to (8), written 2026-11-26 before any G4 job); grounds in the % source line 166

\smallskip
\raggedright
\textbf{No prediction:} whether A, B or C ignite at $\beta$ 0.7 and 0.8. ``These cells are the purpose of the run.'' ``Lean'' marks the predictions the entry itself labels as leans.
% source: exp_G4.tex line 165

\takeaway{Every number comes from the G3 results at $\beta$ 0.1 to 0.5, extended one step.}
% source: exp_G4.tex line 166 (grounds: (2) Table G3.2, (3) Table G4.S2, (4) and (5) the growing steps of the means)
\end{frame}

''')

# ---------- frame G4-3: reading rules
out.append(SEP + r'''\begin{frame}[t]{G4: how the outcomes would be read (fixed in advance)}

\footnotesize
Three decision rules, written with the predictions on 2026-11-26:

\medskip
\centering
\begin{tikzpicture}
\ifthen{2.4}{\textbf{If} B ignites at a $\beta$ where C does not}{\textbf{then} the E3 pattern on HepTh (B holds where C fails) holds on Gplus at that overlap.}
\ifthen{1.2}{\textbf{If} C ignites at $\beta$ 0.8 (overlap 0.04)}{\textbf{then} composite anchors alone reach the end of the tested range on Gplus.}
\ifthen{0}{\textbf{If} A does not ignite at a $\beta$ where B ignites}{\textbf{then} the adversarial step is not needed there.}
\end{tikzpicture}
% source: exp_G4.tex line 165 (Decision rule: three sentences)

\takeaway{These are the readings we committed to before seeing any result at $\beta$ 0.6 to 0.8.}
\end{frame}

''')

# ---------- frame G4-4: chart
A = {'s0':[0.0028,0.4198,0.0108,0.0036],'s1':[0.5315,0.0001,0.2490,0.0017],'s2':[0.0030,0.0051,0.2189,0.0228]}
B = {'s0':[0.5573,0.4333,0.2585,0.0333],'s1':[0.5563,0.4250,0.2618,0.0268],'s2':[0.5572,0.4298,0.2171,0.0266]}
C = {'s0':[0.5125,0.3180,0.0089,0.0050],'s1':[0.5097,0.3258,0.0090,0.0054],'s2':[0.5106,0.3250,0.0093,0.0048]}
xs = [1,3,5,7]
def pts(d, dx, mark, line):
    s = ''
    for k in ('s0','s1','s2'):
        co = ["(%s,%s)" % (f(x+dx), f(4*v)) for x,v in zip(xs,d[k])]
        s += "\\draw[%s] %s; %% pair %s\n" % (line, " -- ".join(co), k)
    for k in ('s0','s1','s2'):
        s += " ".join("\\node[%s] at (%s,%s) {};" % (mark, f(x+dx), f(4*v)) for x,v in zip(xs,d[k])) + " %% pair %s\n" % k
    return s
chart = r'''\begin{frame}[t]{Gplus $\beta$ 0.5 to 0.8: C fails from 0.7, B from 0.8}

\centering
\begin{tikzpicture}
\chiaxesg
% plotted points (x = 20*beta - 9 + dodge, y = 4*chi), one line per pair across beta:
% source A, B, C: exp_G4.tex Table G4.4 (lines 309-344; beta 0.5 cells are the G3 records of Table G3.3, run ids in the source comments there); beta 0.6 to 0.8 cells: Table G4.2 (lines 213-242)
'''
chart += pts(A,-0.24,'mA','lAthin') + pts(B,0,'mB','lBthin') + pts(C,0.24,'mC','lCthin')
chart += r'''% ignition counts per beta, of 3 pairs: A 1, 1, 2, 0; B 3, 3, 3, 0; C 3, 3, 0, 0
% source: exp_G4.tex Table G4.4 Reading (line 344: A 1 of 3, 1, 2, 0), Table G4.2 Reading (line 242: B 3, 3, 0 at 0.6, 0.7, 0.8; C 3, 0, 0), Table G4.S1 Reading (B and C ignite on all 15 pairs at beta 0.1 to 0.5, so 3 of 3 at 0.5)
\node[tick,anchor=east,text=adv] at (-0.1,-0.95) {A}; \node[tick,anchor=east,text=accent] at (-0.1,-1.25) {B}; \node[tick,anchor=east,text=cc] at (-0.1,-1.55) {C};
\node[tick,text=adv] at (1,-0.95) {1/3}; \node[tick,text=adv] at (3,-0.95) {1/3}; \node[tick,text=adv] at (5,-0.95) {2/3}; \node[tick,text=adv] at (7,-0.95) {0/3};
\node[tick,text=accent] at (1,-1.25) {3/3}; \node[tick,text=accent] at (3,-1.25) {3/3}; \node[tick,text=accent] at (5,-1.25) {3/3}; \node[tick,text=accent] at (7,-1.25) {0/3};
\node[tick,text=cc] at (1,-1.55) {3/3}; \node[tick,text=cc] at (3,-1.55) {3/3}; \node[tick,text=cc] at (5,-1.55) {0/3}; \node[tick,text=cc] at (7,-1.55) {0/3};
\node[tick,anchor=west] at (7.75,-0.95) {pairs that ignite};
% legend
\node[mA] at (8.9,2.55) {}; \node[tick,anchor=west,text width=3.0cm,align=left] at (9.05,2.55) {A: Adv-GD, one run per pair};
\node[mB] at (8.9,2.05) {}; \node[tick,anchor=west,text width=3.0cm,align=left] at (9.05,2.05) {B: centrality + fit + refine};
\node[mC] at (8.9,1.55) {}; \node[tick,anchor=west,text width=3.0cm,align=left] at (9.05,1.55) {C: centrality alone};
\draw[ink!50,dashed,line width=0.5pt] (8.75,1.1) -- (9.05,1.1); \node[tick,anchor=west,text width=3.0cm,align=left] at (9.1,1.1) {ignition, $\chi=0.10$};
\node[tick,anchor=north west,text width=3.4cm,align=left] at (8.75,0.8) {One mark per pair; a line joins a pair across $\beta$. $\beta$ 0.5 is G3, 0.6 to 0.8 is G4. The $\chi$ axis stops at 0.6. Marks shifted by pipeline. Exploratory.};
\end{tikzpicture}

\takeaway{B ignites on 9 of 9 pairs at $\beta$ 0.5 to 0.7, A on 4 of 9 (one align seed per cell).}
\end{frame}

'''
out.append(SEP + chart)

# ---------- frame G4-5: numbers
rows = [
 ('b60_s0',0.4198,0.4333,0.3180,'+0.1153','1{,}138 / 2{,}927','3{,}130 / 3{,}463'),
 ('b60_s1',0.0001,0.4250,0.3258,'+0.0992','1{,}146 / 2{,}921','3{,}127 / 3{,}435'),
 ('b60_s2',0.0051,0.4298,0.3250,'+0.1048','1{,}156 / 2{,}908','2{,}410 / 2{,}875'),
 ('b70_s0',0.0108,0.2585,0.0089,'+0.2496','756 / 2{,}805','2{,}408 / 2{,}888'),
 ('b70_s1',0.2490,0.2618,0.0090,'+0.2528','766 / 2{,}797','2{,}752 / 3{,}219'),
 ('b70_s2',0.2189,0.2171,0.0093,'+0.2078','764 / 2{,}788','1{,}615 / 2{,}506'),
 ('b80_s0',0.0036,0.0333,0.0050,'+0.0283','434 / 2{,}737','2{,}335 / 2{,}904'),
 ('b80_s1',0.0017,0.0268,0.0054,'+0.0214','467 / 2{,}739','2{,}105 / 2{,}760'),
 ('b80_s2',0.0228,0.0266,0.0048,'+0.0218','420 / 2{,}745','2{,}083 / 2{,}757'),
]
def cell(v):
    s = "%.4f" % v
    return (r"\textbf{%s}" % s) if v < 0.10 else s
t = r'''\begin{frame}[t]{Gplus $\beta$ 0.6 to 0.8 in numbers: $\chi$ of every pair}

\centering\scriptsize
\renewcommand{\arraystretch}{1.0}
% the table is scaled down only if it is wider than the text block
\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%
\begin{tabular}{@{}lccccll@{}}
\toprule
pair & {\color{adv}\textbf{A}} $\chi$ & {\color{accent}\textbf{B}} $\chi$ & {\color{cc}\textbf{C}} $\chi$ & B $-$ C & C anchors correct / found & B anchors correct / found \\
\midrule
'''
for i,(p,a,b,c,d,ca,ba) in enumerate(rows):
    t += "\\texttt{%s} & %s & %s & %s & $%s$ & %s & %s \\\\\n" % (p.replace('_','\\_'), cell(a), cell(b), cell(c), d.replace('+','+'), ca, ba)
    t += "%% source: exp_G4.tex Table G4.2 row %s (line %d; run ids in the source comment under the row)\n" % (p, 219+2*i)
    if i in (2,5): t += "\\midrule\n"
t += r'''\bottomrule
\end{tabular}}

\smallskip
\raggedright
{\scriptsize One run per cell, exploratory. Bold: $\chi<0.10$, no ignition. B $-$ C is taken from the unrounded $\chi$. Anchors are those passed to propagation; for B they are the anchors after the fit and the refinement. Pair \texttt{b60\_s0} is $\beta$ 0.6, pair seed 0.\par}
% source: exp_G4.tex Table G4.2 Fields (line 240)

\takeaway{At $\beta$ 0.7, B ignites on 3 of 3 pairs and C on none. At 0.8 none of the three ignites.}
\end{frame}

'''
out.append(SEP + t)

# ---------- frames G4-6, G4-7: verdicts
def verdict_table(title, rows, srcs, note, take):
    s = r'''\begin{frame}[t]{%s}

\centering\footnotesize
\renewcommand{\arraystretch}{1.1}
\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%%
\begin{tabular}{@{}rp{4.1cm}p{6.1cm}p{2.1cm}@{}}
\toprule
 & predicted & observed & verdict \\
\midrule
''' % title
    for (n,p,o,v,src) in rows:
        s += "%s & %s & %s & %s \\\\\n%% source: %s\n" % (n,p,o,v,src)
    s += r'''\bottomrule
\end{tabular}}

\smallskip
\raggedright
{\scriptsize %s\par}

\takeaway{%s}
\end{frame}

''' % (note, take)
    return s
H = r'{\color{cc}holds}'
out.append(SEP + verdict_table(r'G4 verdicts, 1 of 2: pairs, anchors and C at $\beta$ 0.6', [
 ('(1)', r'overlap within 0.001 of $(1-\beta)^2$', r'within 0.0001 on 9 of 9 pairs; largest gap 0.00008 (\texttt{b70\_s1})', H, 'exp_G4.tex line 403 (Prediction (1)); Table G4.1'),
 ('(2)', r'matchable nodes below 100{,}395 at $\beta$ 0.6; fewer at higher $\beta$', r'98{,}045, 98{,}021, 97{,}952 at $\beta$ 0.6; the count falls with $\beta$ on all three pair seeds', H, 'exp_G4.tex line 405 (Prediction (2)); Table G4.1'),
 ('(3)', r'C: below 1{,}561 correct anchors, precision below 0.5183', r'1{,}138, 1{,}146, 1{,}156 correct; precision 0.3888, 0.3923, 0.3975', H, 'exp_G4.tex line 407 (Prediction (3)); Table G4.3 rows b60 (C)'),
 ('(4)', r'C ignites on 3 of 3, $\chi$ 0.30 to 0.45', r'3 of 3; $\chi$ 0.3180, 0.3258, 0.3250', H, 'exp_G4.tex line 409 (Prediction (4)); Table G4.2 rows b60'),
 ], '', 'Records are exploratory: these verdicts compare results with the written expectations. They are not confirmatory tests.',
 'The pair, anchor and C predictions hold at $\\beta$ 0.6.').replace('% source','% source') )
out.append(SEP + verdict_table(r'G4 verdicts, 2 of 2: B, A, the gaps and the order', [
 ('(5)', r'B ignites on 3 of 3, $\chi$ 0.38 to 0.50, final precision $\ge 0.70$', r'3 of 3; $\chi$ 0.4333, 0.4250, 0.4298; precision 0.9038, 0.9103, 0.8383', H, 'exp_G4.tex line 411 (Prediction (5)); Tables G4.2, G4.3 rows b60'),
 ('(6)', r'B $-$ C $\ge +0.03$ on each $\beta$ 0.6 pair', r'$+0.1153$, $+0.0992$, $+0.1048$', H, 'exp_G4.tex line 413 (Prediction (6)); Table G4.2 rows b60'),
 ('(7)', r'A ignites on at most 1 of 3', r'1 of 3: $\chi$ 0.4198 (s0), 0.0001 (s1), 0.0051 (s2)', H, 'exp_G4.tex line 415 (Prediction (7)); Table G4.2 rows b60'),
 ('(8)', r'$\chi$ lower at each higher $\beta$, on every pair seed', r'B and C: yes on all 3 pair seeds. A: $\chi$ rises from $\beta$ 0.6 to 0.7 on s1 (0.0001 to 0.2490) and s2 (0.0051 to 0.2189)', r'{\color{adv}fails} for A on 2 of 3 pair seeds', 'exp_G4.tex line 417 (Prediction (8)); Tables G4.2, G4.4'),
 ], '', 'Records are exploratory: these verdicts compare results with the written expectations. They are not confirmatory tests.',
 'Seven hold. (8) fails for A, whose $\\chi$ rises from 0.6 to 0.7 on 2 of 3 pair seeds.'))

# ---------- frame G4-8: rules applied
out.append(SEP + r'''\begin{frame}[t]{G4: the three reading rules, applied}

\centering\footnotesize
\renewcommand{\arraystretch}{1.1}
\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%
\begin{tabular}{@{}p{3.0cm}p{10.4cm}@{}}
\toprule
rule & outcome \\
\midrule
B ignites where C does not & \textbf{Yes}, at $\beta$ 0.7 on 3 of 3 pairs (B 0.2585, 0.2618, 0.2171; C 0.0089, 0.0090, 0.0093). The E3 pattern holds on Gplus at overlap 0.09. At 0.8 neither ignites, so it does not extend to overlap 0.04. \\
% source: exp_G4.tex line 419 (decision rule (a)); Table G4.2
C ignites at $\beta$ 0.8 & \textbf{No}: 0.0050, 0.0054, 0.0048. C stops igniting between $\beta$ 0.6 and 0.7. \\
% source: exp_G4.tex line 419 (decision rule (b)), line 421
A does not ignite where B does & B ignites on all 6 pairs at $\beta$ 0.6 and 0.7. A does not on 3 of them (\texttt{b60\_s1}, \texttt{b60\_s2}, \texttt{b70\_s0}). On the other 3 both ignite: B $-$ A is $+0.0135$, $+0.0128$, $-0.0018$. With one align seed per A cell, ``the adversarial step is not needed'' holds on those 3 pairs only as far as A is not repeated. \\
% source: exp_G4.tex line 419 (decision rule (c)); Table G4.2
\bottomrule
\end{tabular}}

\smallskip
\raggedright
{\scriptsize Without a prediction: C stops igniting between $\beta$ 0.6 and 0.7, B and A between 0.7 and 0.8 (A ignites on 2 of 3 pairs at 0.7, on 0 of 3 at 0.8). The stop rule left out no cell.\par}
% source: exp_G4.tex line 421

\takeaway{The stop points are intervals between tested $\beta$; no $\beta$ was tested inside them.}
% source: exp_G4.tex line 435 (Limits)
\end{frame}

''')

# ---------- frame G4-9: beta 0.8
B_corr = {0.6:[3130,3127,2410],0.7:[2408,2752,1615],0.8:[2335,2105,2083]}
B_share = {0.6:[0.5555,0.5394,0.5599],0.7:[0.3554,0.3589,0.3277],0.8:[0.0601,0.0453,0.0441]}
def bars(vals_by_beta, scale, xoff, fmt, ticks, tickfmt, title):
    s = ''
    # axes
    top = max(max(v) for v in vals_by_beta.values())*scale
    s += "\\draw[axis] (%s,0) -- (%s,0); \\draw[axis] (%s,0) -- (%s,%s);\n" % (f(xoff),f(xoff+4.6),f(xoff),f(xoff),f(2.75))
    for tv in ticks:
        y = tv*scale
        s += "\\draw[ink!15,line width=0.3pt] (%s,%s) -- (%s,%s); \\node[tick,anchor=east] at (%s,%s) {%s};\n" % (f(xoff),f(y),f(xoff+4.6),f(y),f(xoff),f(y),tickfmt(tv))
    s += "\\node[tick,anchor=south west] at (%s,2.75) {%s};\n" % (f(xoff-0.4), title)
    for gi,(b,vals) in enumerate(sorted(vals_by_beta.items())):
        gx = xoff + 0.85 + gi*1.55
        for j,v in enumerate(vals):
            x0 = gx + (j-1)*0.36
            s += "\\fill[accent] (%s,0) rectangle (%s,%s);" % (f(x0-0.15),f(x0+0.15),f(v*scale))
        s += " \\node[tick,anchor=north] at (%s,0) {$\\beta$ %s};\n" % (f(gx),f(b))
    return s
frame = r'''\begin{frame}[t]{At $\beta$ 0.8, B has the anchors but maps few nodes}

\footnotesize
\textbf{Mapped nodes} are the pairs in the mapping $\phi$. \textbf{Coverage} $=$ mapped $/$ matchable nodes. With $\gamma=$ correct $/$ mapped, the score splits as $\chi=\text{coverage}\times\gamma$.
% source: exp_G4.tex Table G4.5 caption (line 345: chi = share x gamma); meth_metrics.tex lines 13, 14 (chi and gamma as defined on the slide above)

\medskip
\centering
\begin{tikzpicture}
% three bars per beta = pair seeds s0, s1, s2 (left to right); pipeline B only
% left panel: 0.8 cm per 1{,}000 correct anchors; right panel: 4.4 cm per 1.0 of coverage
% source (left): exp_G4.tex Table G4.3 (B anchors correct, lines 251-299): 3130, 3127, 2410; 2408, 2752, 1615; 2335, 2105, 2083
% source (right): exp_G4.tex Table G4.5 (B mapped share, lines 351-367): 0.5555, 0.5394, 0.5599; 0.3554, 0.3589, 0.3277; 0.0601, 0.0453, 0.0441
'''
frame += bars(B_corr, 0.8/1000, 0.0, None, [0,1000,2000,3000], lambda t: "{,}".join(["%d" % (t//1000), "%03d" % (t%1000)]) if t>=1000 else "0", "B: correct anchors")
frame += bars(B_share, 4.4, 6.9, None, [0,0.2,0.4,0.6], lambda t: ("%.1f" % t) if t else "0", "B: coverage (mapped / matchable)")
frame += r'''\end{tikzpicture}

\raggedright\footnotesize
At $\beta$ 0.8 B has 2{,}083 to 2{,}335 correct anchors (precision 0.7555 to 0.8041) and coverage 0.0441 to 0.0601. Per pair (s0, s1, s2): coverage $\times\ \gamma=\chi$ is $0.0601\times 0.5542=0.0333$, $0.0453\times 0.5927=0.0268$, $0.0441\times 0.6040=0.0266$. Hypothesis, not tested: propagation does not spread at overlap 0.04.
% source: exp_G4.tex Tables G4.5, G4.3, G4.2 (s0 to s2 at beta 0.8: lines 363-367, 285-299, 231-236); hypothesis: exp_G4.tex line 433 (test not planned)

\takeaway{At $\beta$ 0.8 B keeps its correct anchors but maps few nodes: a result, not a shown cause.}
% source: exp_G4.tex line 431 (main point, confidence medium-low)
\end{frame}

'''
out.append(SEP + frame)
open('/tmp/claude-6016032/-home-mmyatmau-Graph-De-Anonymization/0c254aee-2b15-4db0-bb6f-c38e525bbe12/scratchpad/g4block.tex','w').write(''.join(out))
print(len(out))
