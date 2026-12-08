def f(v):
    s = ("%.4f" % v).rstrip('0').rstrip('.')
    return s if s else "0"
SEP = "%----------------------------------------------------------------------------------------------------\n"
out = []

# ---------- G5-1 definitions, rows of C
out.append(SEP + r'''\begin{frame}[t]{G5: component ablations, the rows of pipeline C}

\footnotesize
\textbf{Ablation row.} One run of a pipeline in which exactly one component is changed from its default. Every other component keeps its default. \textbf{C0} is the default itself. A \emph{component} is a box below.
% source: exp_G5.tex Procedure step 3 (line 25); Table G5.S3 (rows C0 to C13, lines 98-124); Table G5.S1 (components and defaults, lines 51-69)

\medskip
\centering
\begin{tikzpicture}[node distance=0.42cm]
\node[ccstage] (a) {\textbf{Features}\\ six columns};
\node[ccstage,right=of a] (b) {\textbf{z-score}\\ per graph and column};
\node[ccstage,right=of b] (c) {\textbf{Similarity}\\ CSLS, $k=10$};
\node[ccstage,right=of c] (d) {\textbf{Anchor pool}\\ top $N_{anch}$ by degree};
\node[ccstage,right=of d] (e) {\textbf{Anchor rule}\\ mutual best match};
\draw[flow] (a)--(b); \draw[flow] (b)--(c); \draw[flow] (c)--(d); \draw[flow] (d)--(e);
\node[tag,above=0.1cm of a] {C1 to C6};
\node[tag,above=0.1cm of b] {C7};
\node[tag,above=0.1cm of c] {C8, C9, C10};
\node[tag,above=0.1cm of d] {C12, C13};
\node[tag,above=0.1cm of e] {C11};
\node[under,below=0.12cm of a] {drop one: degree (C1), clustering (C2), ego size (C3), core (C4), PageRank (C5), eigenvector (C6)};
\node[under,below=0.12cm of b] {off: raw features};
\node[under,below=0.12cm of c] {C8 cosine; C9 $k=1$; C10 $k=50$};
\node[under,below=0.12cm of d] {C12 halved, C13 doubled ($N_{anch}$ 1{,}000 HepTh, 5{,}000 Gplus by default)};
\node[under,below=0.12cm of e] {no mutual test: each row's best match, one anchor per $G^u$ node};
\end{tikzpicture}
% source: exp_G5.tex Table G5.S3 (Change column, lines 104-117) and Table G5.S1 (defaults, lines 57-63)

\raggedright\footnotesize
\smallskip
Candidates and propagation are shared code and are not ablated. Rows with a single feature are left out: with one column, cosine and CSLS see only the sign of the z-score.
% source: exp_G5.tex Table G5.S3 Reading (line 123)

\takeaway{Each row changes one box. C0 is the default and the reference for every share below.}
\end{frame}

''')

# ---------- G5-2 rows of B
out.append(SEP + r'''\begin{frame}[t]{G5: the rows of pipeline B}

\footnotesize
Pipeline B takes the anchors of C as \emph{seeds}, fits $W_0$ on them, refines, then propagates. A \emph{round} is one matching pass (CSLS under $W$, mutual best matches) followed by a refit; the default has 5. \textbf{B0} is the default.
% source: exp_G5.tex Table G5.S2 (lines 74-93: seeds, fit, refinement 5 rounds, candidates), Table G5.S4 (rows B0 to B8, lines 126-146)

\medskip
\centering
\begin{tikzpicture}[node distance=0.42cm]
\node[stage] (a) {\textbf{Embeddings}\\ cached GAE, read only};
\node[ccstage,right=of a] (b) {\textbf{Seeds}\\ all anchors of C};
\node[stage,right=of b] (c) {\textbf{Fit}\\ Procrustes $W_0$ on the seeds};
\node[stage,right=of c] (d) {\textbf{Refinement}\\ 5 rounds};
\node[stage,right=of d] (e) {\textbf{Anchors, candidates}\\ under the final $W$};
\draw[flow] (a)--(b); \draw[flow] (b)--(c); \draw[flow] (c)--(d); \draw[flow] (d)--(e);
\node[tag,above=0.1cm of b] {B3 to B6};
\node[tag,above=0.1cm of d] {B1, B2};
\node[tag,above=0.1cm of e] {B7, B8};
\node[under,below=0.12cm of b] {B3: a random 10\% of the seeds (no ground truth). B4, B5, B6: keep 50, 25, 10\% of the correct seeds and all wrong ones (ground truth)};
\node[under,below=0.12cm of d] {B1: 0 rounds. B2: 1 round. Round 0 is the pass under $W_0$, before any refit};
\node[under,below=0.12cm of e] {B7: candidates of C. B8: anchors of C (the seeds), candidates of B};
\end{tikzpicture}
% source: exp_G5.tex Table G5.S4 (Change column, lines 133-140); Table G5.S7 (round 0 is the pass under W_0, line 219)

\raggedright\footnotesize
\smallskip
Rows B4 to B6 use the ground truth to build their seeds: they are controls, not seed-free pipelines. B with no fit and no refinement is C, so it is not a row.
% source: exp_G5.tex Procedure step 46 (line 46); Table G5.S4 Fields (line 144)

\takeaway{B7 and B8 swap the anchors and the candidates between B and C.}
\end{frame}

''')

# ---------- G5-3 stages
out.append(SEP + r'''\begin{frame}[t]{G5: three stages, and how stage 3 was chosen}

\footnotesize
\centering
\begin{tikzpicture}[node distance=0.5cm]
\node[stage,text width=3.9cm,minimum height=1.5cm] (s1) {\textbf{Stage 1: anchors}\\ no propagation. Rows C0 to C13, B0, B3 to B6; 15 HepTh and 6 Gplus pairs};
\node[stage,text width=3.9cm,minimum height=1.5cm,right=of s1] (s2) {\textbf{Stage 2: $\chi$ on HepTh}\\ with propagation. Rows C1 to C13, B1 to B8; 15 HepTh pairs};
\node[ccstage,text width=3.9cm,minimum height=1.5cm,right=of s2] (s3) {\textbf{Stage 3: Gplus $\beta$ 0.5}\\ with propagation, 3 pairs. Rows chosen by a rule from stages 1 and 2};
\draw[flow] (s1)--(s2); \draw[flow] (s2)--(s3);
\end{tikzpicture}
% source: exp_G5.tex Procedure steps 31-38 (lines 31-38), Table G5.S6 (lines 175-190); Data (line 14: HepTh beta 0.1 to 0.5 x 3 pair seeds = 15 pairs; Gplus beta 0.1, 0.5 x 3 = 6 pairs); 732 records in all, Notes line 691

\raggedright
\smallskip
\textbf{C rule.} Rank C1 to C13 by the change of the mean correct anchors on the 3 Gplus $\beta$ 0.5 pairs, as a share of C0. A row enters if that share is 10\% or more, or if its ignition differs from C0 on a HepTh stage 2 pair. At most 3 rows, largest first. Chosen: C7 ($-99.2\%$), C13 ($+61.8\%$), C5 ($-52.8\%$).
% source: exp_G5.tex Procedure steps 39-41 (lines 39-41); Notes lines 683-684 (stage 3 list; shares)

\smallskip
\textbf{B rule.} B1, B7, B8 always enter. Of B3 to B6, at most one: the row whose final correct anchors fall below 50\% of B0 on 2 or more Gplus $\beta$ 0.5 pairs. None did (0.959 to 1.012 of B0).
% source: exp_G5.tex Procedure steps 42-43 (lines 42-43); Notes line 687

\takeaway{The C rule was read as an absolute change, after the stage 1 results were known.}
% source: exp_G5.tex Notes line 686 (decreases only would give C7, C5, C6)
\end{frame}

''')

# ---------- G5-4, G5-5 predictions
def pred_frame(title, rows, nopred, src, take):
    s = r'''\begin{frame}[t]{%s}

\centering\footnotesize
\renewcommand{\arraystretch}{1.1}
\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%%
\begin{tabular}{@{}rp{12.9cm}@{}}
\toprule
''' % title
    for n,t in rows:
        s += "%s & %s \\\\\n" % (n,t)
    s += r'''\bottomrule
\end{tabular}}
%% source: %s

\smallskip
\raggedright
\textbf{No prediction:} %s These are ``the purpose of the run''. Written 2026-11-26 before any G5 code or job.

\takeaway{%s}
\end{frame}

''' % (src, nopred, take)
    return s
out.append(SEP + pred_frame(r'G5: what we predicted before the runs, 1 of 2', [
 ('(1)', r'\textbf{Check.} The C0 records equal the existing C records (anchors found and correct) on all 21 pairs. The B0 records equal the existing B records (seeds, final anchors, scores per round) on all 21.'),
 ('(2)', r'C1 (no degree) and C3 (no ego size) give the same anchor list on every pair. Ego size is degree $+1$, so the two z-scored columns are equal.'),
 ('(3)', r'C11 (no mutual test) finds at least as many anchors as C0 on every pair. Lean: with a lower precision on every pair.'),
 ('(4)', r'Lean: C7 (no z-score) finds fewer correct anchors than C0 on every pair.'),
 ], r'which single feature matters most (C1 to C6, apart from (2)); C8, C9, C10, C12, C13.',
 'exp_G5.tex line 224 (predictions (1) to (4)); Table G5.S1 row Duplicate column (line 58)',
 r'The 21 pairs are the 15 HepTh and the 6 Gplus pairs of stage 1.'))
out.append(SEP + pred_frame(r'G5: what we predicted before the runs, 2 of 2', [
 ('(5)', r'B1 (0 rounds) has the round-0 anchors of the existing B record on every pair. Lean: on Gplus $\beta$ 0.5 its $\chi$ is within 0.01 of B0 on all 3 pairs.'),
 ('(6)', r'Lean: on HepTh at $\beta$ 0.1 to 0.3, the $\chi$ of B1 is within 0.02 of B0 on every pair.'),
 ('(7)', r'Lean: on HepTh at $\beta$ 0.1 to 0.3, B3 (10\% of the seeds) ends with final correct anchors within 5\% of B0 on every pair.'),
 ('(8)', r'Lean: for B4, B5, B6 the final correct anchors do not increase as the kept share falls from 0.5 to 0.25 to 0.1, on every pair.'),
 ], r'B1 on HepTh $\beta$ 0.4 and 0.5; B3 on Gplus; the share of correct seeds at which B stops igniting; B7 and B8.',
 'exp_G5.tex line 224 (predictions (5) to (8))',
 r'Predictions (1) to (8) were written before any stage ran; the records are all exploratory.'))

# ---------- G5-6 rules pre
out.append(SEP + r'''\begin{frame}[t]{G5: how the outcomes would be read (fixed in advance)}

\footnotesize
\centering
\begin{tikzpicture}
\ifthen{3.45}{\textbf{If} every C row except C7 stays within 10\% of C0's correct anchors on every pair}{\textbf{then} C does not depend on any single design choice.}
\ifthen{2.3}{\textbf{If} a dropped feature stops C from igniting on HepTh $\beta$ 0.3 or Gplus $\beta$ 0.5}{\textbf{then} that feature carries C there.}
\ifthen{1.15}{\textbf{If} B1 matches B0 on Gplus}{\textbf{then} the refinement rounds add nothing on Gplus.}
\ifthen{0}{\textbf{If} B7 is near B0 and B8 near C0}{\textbf{then} the gap between B and C comes from the anchors (if B8 is near B0: from the candidates).}
\end{tikzpicture}
% source: exp_G5.tex line 224 (Decision rule: four sentences)

\takeaway{Four decision rules, written with the predictions on 2026-11-26.}
\end{frame}

''')

# ---------- G5-7 C bars
C0 = 1596.3
c_means = {1:1587.7,2:1062.3,3:1587.7,4:995.3,5:754.0,6:916.7,7:13.3,8:1536.0,9:1721.0,10:1145.0,11:1739.0,12:917.7,13:2583.0}
sc = 1.8
b = r'''\begin{frame}[t]{Gplus $\beta$ 0.5: correct anchors of each C row, against C0}

\footnotesize
\textbf{Share of C0} $=$ mean correct anchors of the row $/$ those of C0 (1{,}596.3), over the 3 Gplus $\beta$ 0.5 pairs. Stage 1: anchors only, no propagation.
% source: exp_G5.tex Table G5.1 (column gplus beta 0.5, from line 241), Notes line 684 (C0 mean 1,596.3 and the shares)

\medskip
\centering
\begin{tikzpicture}
% 1.8 cm per 1.0 of share; bars C1 to C13 left to right; percent = round(100 * row mean / 1596.3)
% source: exp_G5.tex Table G5.1 gplus beta 0.5 means: C1 1587.7, C2 1062.3, C3 1587.7, C4 995.3, C5 754.0, C6 916.7, C7 13.3, C8 1536.0, C9 1721.0, C10 1145.0, C11 1739.0, C12 917.7, C13 2583.0 (per pair: Table G5.4)
\draw[axis] (0,0) -- (12.9,0); \draw[axis] (0,0) -- (0,3.15);
'''
for tv,lab in ((0,'0'),(0.5,'50\\%'),(1.0,'100\\%'),(1.5,'150\\%')):
    b += "\\draw[ink!15,line width=0.3pt] (0,%s) -- (12.9,%s); \\node[tick,anchor=east] at (0,%s) {%s};\n" % (f(tv*sc),f(tv*sc),f(tv*sc),lab)
b += "\\draw[ink!60,dashed,line width=0.5pt] (0,%s) -- (12.9,%s); \\draw[ink!50,dotted,line width=0.5pt] (0,%s) -- (12.9,%s) (0,%s) -- (12.9,%s);\n" % (f(sc),f(sc),f(0.9*sc),f(0.9*sc),f(1.1*sc),f(1.1*sc))
for i in range(1,14):
    x = 0.55 + 0.95*(i-1)
    share = c_means[i]/C0
    chosen = i in (5,7,13)
    col = "cc" if chosen else "cc!35"
    b += "\\fill[%s] (%s,0) rectangle (%s,%s); \\node[tick,anchor=south] at (%s,%s) {%d\\%%}; \\node[tick,anchor=north] at (%s,0) {C%d};\n" % (col,f(x-0.3),f(x+0.3),f(share*sc),f(x),f(share*sc),round(100*share),f(x),i)
    if chosen:
        b += "\\node[font=\\tiny,anchor=north] at (%s,-0.38) {stage 3};\n" % f(x)
b += r'''\fill[cc] (0.3,3.05) rectangle (0.5,3.25); \node[tick,anchor=west] at (0.55,3.15) {chosen for stage 3 (C5, C7, C13)};
\fill[cc!35] (4.6,3.05) rectangle (4.8,3.25); \node[tick,anchor=west] at (4.85,3.15) {not run on Gplus};
\draw[ink!60,dashed,line width=0.5pt] (7.3,3.15) -- (7.7,3.15); \node[tick,anchor=west] at (7.75,3.15) {C0, with $\pm10\%$ dotted};
\end{tikzpicture}

\takeaway{Without the z-score (C7) 1\% of the anchors remain. Of the dropped features only degree and ego size change little.}
% source: exp_G5.tex Notes line 684 (C7 -99.2%, C5 -52.8%, C6 -42.6%, C4 -37.7%, C2 -33.5%, C1 and C3 -0.5%)
\end{frame}

'''
out.append(SEP + b)

# ---------- G5-8 C chi dot chart
d = r'''\begin{frame}[t]{Gplus $\beta$ 0.5: the stage 3 rows of C against default C}

\begin{columns}[T,onlytextwidth]
\begin{column}{0.60\textwidth}
\centering
\begin{tikzpicture}
% x = 8.5*chi (cm); one mark per pair (s0, s1, s2); rows top to bottom: default C, C5, C13, C7
% source: exp_G5.tex Table G5.8 (lines 593-640): chi C7 0.0002, 0.0001, 0.0001; C13 0.4497, 0.4500, 0.4509; C5 0.4755, 0.4717, 0.4778
% source default C: exp_G4.tex Table G4.4 (C at beta 0.5, the G3 records): 0.5125, 0.5097, 0.5106
'''
rows = [("default C",3.0,[0.5125,0.5097,0.5106]),("C5, no PageRank",2.05,[0.4755,0.4717,0.4778]),("C13, pool doubled",1.1,[0.4497,0.4500,0.4509]),("C7, no z-score",0.15,[0.0002,0.0001,0.0001])]
d += "\\draw[axis] (0,-0.2) -- (5.4,-0.2);\n"
for tv in (0,0.2,0.4,0.6):
    d += "\\draw[ink!15,line width=0.3pt] (%s,-0.2) -- (%s,3.5); \\draw[axis] (%s,-0.2) -- (%s,-0.28); \\node[tick,anchor=north] at (%s,-0.26) {%s};\n" % (f(8.5*tv),f(8.5*tv),f(8.5*tv),f(8.5*tv),f(8.5*tv),'0' if tv==0 else f(tv))
d += "\\node[tick,anchor=west] at (5.45,-0.2) {$\\chi$};\n"
d += "\\draw[ink!50,dashed,line width=0.5pt] (0.85,-0.2) -- (0.85,3.5); \\node[tick,anchor=south west] at (0.9,3.45) {ignition, $\\chi=0.10$};\n"
for name,y,vals in rows:
    d += "\\node[tick,anchor=east,text width=2.6cm,align=right] at (-0.15,%s) {%s};\n" % (f(y),name)
    d += " ".join("\\node[mC] at (%s,%s) {};" % (f(8.5*v),f(y)) for v in vals) + "\n"
d += r'''\end{tikzpicture}
\end{column}
\begin{column}{0.37\textwidth}
\footnotesize
\textbf{Gplus $\beta$ 0.5, three pairs}
\begin{itemize}
\setlength{\itemsep}{2pt}
\item C5: $\chi$ 0.0328 to 0.0380 below default; 3 of 3 ignite.
\item C13: 0.0597 to 0.0628 below; 3 of 3 ignite.
\item C7: $\chi$ 0.0001 to 0.0002, 0.5096 to 0.5124 below; 0 of 3 ignite.
\end{itemize}
% source: exp_G5.tex Table G5.3 lower block (lines 362-374, row minus default per pair); Table G5.8 Reading
\smallskip
Default C is the existing C record of each pair, not a G5 cell.
% source: exp_G5.tex Table G5.3 Fields
\end{column}
\end{columns}

\takeaway{Of the three rows, only the z-score decides ignition; C5 and C13 lose 0.03 to 0.06 of $\chi$.}
\end{frame}

'''
out.append(SEP + d)

# ---------- G5-9 2x2
out.append(SEP + r'''\begin{frame}[t]{Anchors or candidates? B7 and B8 on Gplus $\beta$ 0.5}

\begin{columns}[T,onlytextwidth]
\begin{column}{0.60\textwidth}
\centering
\begin{tikzpicture}
% 2 x 2: rows = where the anchors come from, columns = where the candidates come from; chi = range over the 3 pairs
% source: exp_G5.tex Table G5.3 lower block (lines 362-374): B7 0.5566 to 0.5596; B8 0.5071 to 0.5141; default B 0.5563 to 0.5573; default C 0.5097 to 0.5125
\node[tick,text width=2.8cm,align=center] at (3.5,3.55) {candidates from B\\ embeddings under $W$};
\node[tick,text width=2.8cm,align=center] at (6.6,3.55) {candidates from C\\ fingerprint CSLS};
\node[tick,text width=1.9cm,align=right,anchor=east] at (1.85,2.5) {anchors from B\\ after fit and refinement};
\node[tick,text width=1.9cm,align=right,anchor=east] at (1.85,0.9) {anchors from C\\ composite};
\node[stage,text width=2.6cm,minimum height=1.3cm,fill=accent!12,draw=accent,line width=1.1pt] at (3.5,2.5) {\textbf{B (default)}\\ $\chi$ 0.5563 to 0.5573};
\node[stage,text width=2.6cm,minimum height=1.3cm,fill=accent!12,draw=accent,line width=1.1pt] at (6.6,2.5) {\textbf{B7}\\ $\chi$ 0.5566 to 0.5596};
\node[stage,text width=2.6cm,minimum height=1.3cm,fill=cc!12,draw=cc,line width=1.1pt] at (3.5,0.9) {\textbf{B8}\\ $\chi$ 0.5071 to 0.5141};
\node[stage,text width=2.6cm,minimum height=1.3cm,fill=cc!12,draw=cc,line width=1.1pt] at (6.6,0.9) {\textbf{C (default)}\\ $\chi$ 0.5097 to 0.5125};
\end{tikzpicture}
\end{column}
\begin{column}{0.37\textwidth}
\footnotesize
\textbf{Candidate recall:} the share of the top-$M$ nodes of $G^a$ whose true partner is in their 10 candidates. B: 0.4078, 0.4373, 0.4107. C: 0.3225, 0.3228, 0.3218.
% source: exp_G5.tex Table G5.8 Fields (line 638, recall of C0 and B0 per pair); Table G5.6 Fields (definition, line 540)

\smallskip
Swap the candidates only: $\chi$ moves by at most 0.0035. Swap the anchors only: by 0.0432 to 0.0492.
% source: exp_G5.tex Notes line 719 (B7 minus B0 +0.0023, +0.0014, -0.0006; B8 minus C0 -0.0013, -0.0026, +0.0035; B8 minus B0 -0.0461, -0.0492, -0.0432)

\smallskip
HepTh $\beta$ 0.4 and 0.5, where C fails: B8 equals C0 to 0.0002; B7 ignites.
% source: exp_G5.tex Interpretation line 729 (B8 within 0.0002 of C0; B7 0.4850 to 0.4928 and 0.2644 to 0.2759)
\end{column}
\end{columns}

\takeaway{On these 3 pairs the gap between B and C comes from the anchors, not from the candidates.}
% source: exp_G5.tex Interpretation line 728 (confidence medium-low: three pairs, one B record per pair, one GAE seed)
\end{frame}

''')

# ---------- G5-10 refinement ranges
def seg(y, lo, hi, style, mk):
    return "\\draw[%s] (%s,%s) -- (%s,%s); \\node[%s] at (%s,%s) {}; \\node[%s] at (%s,%s) {};\n" % (style,f(36*lo),f(y),f(36*hi),f(y),mk,f(36*lo),f(y),mk,f(36*hi),f(y))
r = r'''\begin{frame}[t]{B1 and B2: refinement rounds, HepTh against Gplus}

\begin{columns}[T,onlytextwidth]
\begin{column}{0.60\textwidth}
\centering
\begin{tikzpicture}
% x = 36*(chi of row - chi of B0) (cm); each segment spans the pairs of its group
% source B1 minus B0: exp_G5.tex Notes line 707 (HepTh beta 0.1 to 0.3, 9 pairs: -0.0047 to +0.0064), line 717 (HepTh beta 0.4: -0.0152 to -0.0107; beta 0.5: -0.1285 to -0.0564; Gplus beta 0.5: -0.0014 to +0.0011, line 705)
% source B2 minus B0: exp_G5.tex Interpretation line 731 (HepTh beta 0.5: -0.0258 to -0.0065)
\draw[axis] (-4.8,-0.2) -- (0.9,-0.2); \draw[ink!50,line width=0.5pt] (0,-0.2) -- (0,3.4);
'''
for tv in (-0.12,-0.08,-0.04,0,0.02):
    r += "\\draw[axis] (%s,-0.2) -- (%s,-0.28); \\node[tick,anchor=north] at (%s,-0.26) {%s};\n" % (f(36*tv),f(36*tv),f(36*tv),('0' if tv==0 else ("%+.2f" % tv).replace('-','$-$')))
r += "\\node[tick,anchor=north west] at (-4.8,-0.62) {$\\chi$ of the row minus $\\chi$ of B0};\n"
labels = [("HepTh $\\beta$ 0.1 to 0.3 (9 pairs)",3.0),("HepTh $\\beta$ 0.4 (3 pairs)",2.3),("HepTh $\\beta$ 0.5 (3 pairs)",1.6),("Gplus $\\beta$ 0.5 (3 pairs)",0.5)]
for t,y in labels:
    r += "\\node[tick,anchor=east,text width=2.7cm,align=right] at (-4.95,%s) {%s};\n" % (f(y),t)
r += seg(3.0,-0.0047,0.0064,"lB,line width=1.6pt","mB")
r += seg(2.3,-0.0152,-0.0107,"lB,line width=1.6pt","mB")
r += seg(1.6,-0.1285,-0.0564,"lB,line width=1.6pt","mB")
r += seg(1.3,-0.0258,-0.0065,"draw=accent!55,line width=1.6pt","mCo")
r += seg(0.5,-0.0014,0.0011,"lB,line width=1.6pt","mB")
r += r'''\node[tick,anchor=west] at (-4.7,3.5) {B1, 0 rounds};
\node[mB] at (-4.75,3.5) {};
\node[mCo] at (-1.85,3.5) {}; \node[tick,anchor=west] at (-1.7,3.5) {B2, 1 round (HepTh $\beta$ 0.5 only)};
\end{tikzpicture}
\end{column}
\begin{column}{0.37\textwidth}
\footnotesize
On Gplus $\beta$ 0.5, correct anchors in round 0 against the final round: 2{,}766 against 2{,}613; 2{,}831 against 2{,}763; 2{,}445 against 2{,}448.
% source: exp_G5.tex Table G5.S7 (lines 204-222) and Table G5.5 rows G b50
\smallskip

On HepTh at overlap 0.25, the precision is 0.655 to 0.799 in round 0 and 0.901 to 0.913 at the end.
% source: exp_G5.tex Table G5.S7 Reading (line 221)
\end{column}
\end{columns}

\takeaway{On HepTh at $\beta$ 0.5 the rounds matter. On Gplus $\beta$ 0.5, B1 is within 0.0014 of B (3 pairs).}
\end{frame}

'''
out.append(SEP + r)

# ---------- G5-11 seeds
H0 = [0.5079,0.5046,0.5076,0.2920,0.2942,0.2956]
H3 = [0.4968,0.4717,0.5082,0.0065,0.2833,0.0041]
H6 = [0.3798,0.4970,0.5100,0.2749,0.2941,0.2715]
xsx = [0.6,1.6,2.6,4.1,5.1,6.1]
s = r'''\begin{frame}[t]{B3 to B6: seed quality, and B3 on HepTh}

\begin{columns}[T,onlytextwidth]
\begin{column}{0.50\textwidth}
\centering
\begin{tikzpicture}
% y = 5*chi (cm); x = pair; B0 (square), B3 (diamond), B6 (hollow triangle) shifted by -0.2, 0, +0.2
% source: exp_G5.tex Table G5.7 (lines 544-591), chi column: B0 0.5079, 0.5046, 0.5076, 0.2920, 0.2942, 0.2956; B3 0.4968, 0.4717, 0.5082, 0.0065, 0.2833, 0.0041; B6 0.3798, 0.4970, 0.5100, 0.2749, 0.2941, 0.2715
\draw[axis] (0,0) -- (6.7,0); \draw[axis] (0,0) -- (0,3.05);
'''
for tv in (0.2,0.4,0.6):
    s += "\\draw[ink!15,line width=0.3pt] (0,%s) -- (6.7,%s); \\node[tick,anchor=east] at (0,%s) {%s};\n" % (f(5*tv),f(5*tv),f(5*tv),f(tv))
s += "\\node[tick,anchor=east] at (0,0) {0}; \\node[tick,anchor=south] at (0,3.05) {$\\chi$};\n"
s += "\\draw[ink!50,dashed,line width=0.5pt] (0,0.5) -- (6.7,0.5);\n"
for i,x in enumerate(xsx):
    s += "\\node[mB] at (%s,%s) {}; \\node[mD] at (%s,%s) {}; \\node[mCo] at (%s,%s) {};\n" % (f(x-0.2),f(5*H0[i]),f(x),f(5*H3[i]),f(x+0.2),f(5*H6[i]))
    s += "\\node[tick,anchor=north] at (%s,0) {s%d};\n" % (f(x),i%3)
s += r'''\node[tick,anchor=north] at (1.6,-0.35) {HepTh $\beta$ 0.4}; \node[tick,anchor=north] at (5.1,-0.35) {HepTh $\beta$ 0.5};
\node[mB] at (0.3,-1.05) {}; \node[tick,anchor=west] at (0.4,-1.05) {B0}; \node[mD] at (1.5,-1.05) {}; \node[tick,anchor=west] at (1.6,-1.05) {B3}; \node[mCo] at (2.7,-1.05) {}; \node[tick,anchor=west] at (2.8,-1.05) {B6}; \draw[ink!50,dashed,line width=0.5pt] (4.2,-1.05) -- (4.6,-1.05); \node[tick,anchor=west] at (4.65,-1.05) {$\chi=0.10$};
\end{tikzpicture}
\end{column}
\begin{column}{0.47\textwidth}
\footnotesize
\textbf{B3:} a random 10\% of the seeds, no ground truth, one draw. It holds on Gplus $\beta$ 0.5 and on HepTh $\beta$ 0.1 to 0.3. It collapses on 2 of 3 HepTh $\beta$ 0.5 pairs ($\chi$ 0.0065, 0.0041) and partly on one $\beta$ 0.4 pair (0.4717). All three $\beta$ 0.5 pairs have 9 correct seeds, so the count does not tell them apart.
% source: exp_G5.tex Interpretation line 732; Table G5.7 Reading (line 591)

\smallskip
\textbf{B4 to B6:} keep 50, 25, 10\% of the correct seeds and all wrong ones (ground truth: controls). B4 and B5 end within 2.0\% of the B0 correct anchors in every group; B6 within 1.3\% except on HepTh $\beta$ 0.5 (589.0 against 638.0).
% source: exp_G5.tex Table G5.2 Reading (line 307)
\end{column}
\end{columns}

\takeaway{Whether B3 collapses depends on the pair, not on the number of seeds. One random draw per row.}
% source: exp_G5.tex Interpretation lines 732 and 739 (hypothesis: depends on which seeds are drawn; confidence low)
\end{frame}

'''
out.append(SEP + s)

# ---------- G5-12, 13 verdicts
def vtable(title, rows, note, take):
    s = r'''\begin{frame}[t]{%s}

\centering\footnotesize
\renewcommand{\arraystretch}{1.1}
\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%%
\begin{tabular}{@{}rp{3.9cm}p{6.3cm}p{2.1cm}@{}}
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
HOLD = r'{\color{cc}holds}'
NOTE = r'Records are exploratory: these verdicts compare results with the written expectations. They are not confirmatory tests.'
out.append(SEP + vtable(r'G5 verdicts, 1 of 2: the check and the C rows', [
 ('(1)', r'C0 and B0 equal the existing C and B records', r'C0: 21 of 21 pairs. B0: 19 of 21; \texttt{cit-HepTh\_b10\_s0} and \texttt{b30\_s0} each have three earlier B records and B0 equals the earliest', r'{\color{accent}holds in part}', 'exp_G5.tex line 697 (Prediction (1)); line 695 (earlier B records)'),
 ('(2)', r'C1 and C3: the same anchor list', r'the same on 20 of 21 pairs; on \texttt{gplus\_combined\_b10\_s2} C1 has 4{,}149 correct anchors and C3 4{,}150', r'{\color{adv}fails} on 1 of 21 pairs', 'exp_G5.tex line 699 (Prediction (2)); Table G5.4 row G b10 s2'),
 ('(3)', r'C11: at least as many anchors as C0; lean: lower precision', r'at least as many on 21 of 21; precision lower on 21 of 21', HOLD, 'exp_G5.tex line 701 (Prediction (3))'),
 ('(4)', r'C7 (lean): fewer correct anchors than C0', r'fewer on 21 of 21; the largest share is 0.184 (14 against 76 on \texttt{cit-HepTh\_b50\_s2})', HOLD, 'exp_G5.tex line 703 (Prediction (4)); Table G5.4'),
 ], NOTE, r'Three hold, (1) in part, (2) fails on 1 of 21 pairs; its cause is not examined.'))
out.append(SEP + vtable(r'G5 verdicts, 2 of 2: the B rows', [
 ('(5)', r'B1 has the round-0 anchors; lean: $\chi$ within 0.01 of B0 on Gplus $\beta$ 0.5', r'anchors equal on all 18 B1 records. B1 $-$ B0 on Gplus $\beta$ 0.5: $+0.0002$, $-0.0014$, $+0.0011$', HOLD, 'exp_G5.tex line 705 (Prediction (5))'),
 ('(6)', r'HepTh $\beta$ 0.1 to 0.3 (lean): B1 within 0.02 of B0', r'B1 $-$ B0 is $-0.0047$ to $+0.0064$ on the 9 pairs', HOLD, 'exp_G5.tex line 707 (Prediction (6))'),
 ('(7)', r'HepTh $\beta$ 0.1 to 0.3 (lean): B3 final correct anchors within 5\% of B0', r'$-3.49\%$ to $+0.70\%$ on the 9 pairs', HOLD, 'exp_G5.tex line 709 (Prediction (7))'),
 ('(8)', r'B4, B5, B6 (lean): final correct anchors do not rise as the kept share falls', r'they rise on 9 of 21 pairs, by 1 to 37 anchors (868, 869, 863 on \texttt{cit-HepTh\_b10\_s1})', r'{\color{adv}fails} on 9 of 21 pairs', 'exp_G5.tex line 711 (Prediction (8)); Table G5.5'),
 ], NOTE, r'(5) to (7) hold. (8) fails, by amounts small against the differences between pairs.'))

# ---------- G5-14 rules applied
out.append(SEP + r'''\begin{frame}[t]{G5: the four reading rules, applied}

\centering\footnotesize
\renewcommand{\arraystretch}{1.1}
\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%
\begin{tabular}{@{}p{3.3cm}p{10.1cm}@{}}
\toprule
rule & outcome \\
\midrule
1. every C row but C7 within 10\% of C0 & \textbf{Not met.} C2, C4, C5, C6, C10, C12, C13 are outside 10\% on 20 or 21 pairs, C9 and C11 on 8, C8 on 1. Only C1 and C3 stay within (0.915 to 1.092 of C0). C depends on several design choices. \\
% source: exp_G5.tex line 713 (Decision rule 1)
2. a dropped feature stops C igniting & \textbf{Met in part.} C5 (no PageRank) does not ignite on one of three HepTh $\beta$ 0.3 pairs (\texttt{b30\_s2}, $\chi$ 0.0060; C0 0.5967). On Gplus $\beta$ 0.5 it ignites on 3 of 3. C2, C4, C6 were not run on Gplus: undecided there. \\
% source: exp_G5.tex line 715 (Decision rule 2)
3. B1 matches B0 on Gplus & \textbf{Met at $\beta$ 0.5} for $\chi$ (within 0.0014 on 3 pairs); not tested at $\beta$ 0.1. It does not extend to HepTh: B1 $-$ B0 is $-0.0152$ to $-0.0107$ at $\beta$ 0.4 and $-0.1285$ to $-0.0564$ at 0.5. \\
% source: exp_G5.tex line 717 (Decision rule 3)
4. B7 near B0, B8 near C0 & \textbf{Met on Gplus $\beta$ 0.5.} B7 $-$ B0: $+0.0023$, $+0.0014$, $-0.0006$. B8 $-$ C0: $-0.0013$, $-0.0026$, $+0.0035$. B8 is not near B0 ($-0.0461$, $-0.0492$, $-0.0432$). The gap comes from the anchors. \\
% source: exp_G5.tex line 719 (Decision rule 4)
\bottomrule
\end{tabular}}

\smallskip
\raggedright
{\scriptsize Each group has 3 pairs, one GAE seed, one record per cell, all exploratory. Stage 3 has no cell for C1 to C4, C6, C8 to C12, B3 to B6.\par}
% source: exp_G5.tex Notes line 723 (Limits)

\takeaway{Stage 3 rows were chosen after stage 1, so rules 2 and 3 on Gplus rest on 3 pairs each.}
\end{frame}

''')
open('g5block.tex','w').write(''.join(out))
print(len(out))
