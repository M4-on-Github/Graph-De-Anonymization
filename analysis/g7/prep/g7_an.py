import pickle
exec(open('/tmp/claude-6016032/-home-mmyatmau-Graph-De-Anonymization/0c254aee-2b15-4db0-bb6f-c38e525bbe12/scratchpad/g7_lib.py').read())
cells,sec,s1sec=pickle.load(open('/tmp/claude-6016032/-home-mmyatmau-Graph-De-Anonymization/0c254aee-2b15-4db0-bb6f-c38e525bbe12/scratchpad/hep.pkl','rb'))
BETAS=['b10','b20','b30','b40','b50']; SEEDS=['s0','s1','s2']
for k,v in list(cells.items()):
    if len(k)==5 and k[4]=='all':
        b=[x for x in v if x['arm']=='B'][0]; cells[('B','B0',k[2],k[3])]=b
print('C0 rids',[cells[('C','C0',b,s)]['rid'][-8:] for b in BETAS for s in SEEDS])
print('== seconds stage 2')
for side in 'CB':
    for b in BETAS:
        x=sec[(side,b)]; print(side,b,len(x),'median %.1f max %.1f min %.1f sum %.1f'%(median(x),max(x),min(x),sum(x)))
print('== seconds stage 1')
for side in 'CB':
    for b in BETAS:
        x=s1sec[(side,b)]; print(side,b,len(x),'median %.1f max %.1f sum %.1f'%(median(x),max(x),sum(x)))
print('== C rows chi by beta, per pair; anchors')
CR=['C0','C1','C2','C3','C4','C5','C6']
for b in BETAS:
    for row in CR+['C12','C13']:
        v=[cells[('C',row,b,s)] for s in SEEDS]
        print(b,row,' '.join('%.4f(%d/%d)'%(x['chi'],x['corr'],x['found']) for x in v), 'mean %.4f'%(sum(x['chi'] for x in v)/3))
print('== leave-one-out mean chi drop C0 - Cx per beta')
for b in BETAS:
    c0=sum(cells[('C','C0',b,s)]['chi'] for s in SEEDS)/3
    print(b, ' '.join('%s %+.4f'%(row, c0-sum(cells[('C',row,b,s)]['chi'] for s in SEEDS)/3) for row in CR[1:]),
      '| max per-pair drop', ' '.join('%s %+.4f'%(row, max(cells[('C','C0',b,s)]['chi']-cells[('C',row,b,s)]['chi'] for s in SEEDS)) for row in CR[1:]))
print('== range of chi over rows per pair')
for b in BETAS:
    for s in SEEDS:
        cc=[cells[('C',row,b,s)]['chi'] for row in CR]
        cc2=[cells[('C',row,b,s)]['chi'] for row in CR+['C12','C13']]
        bb=[cells[('B',row,b,s)]['chi'] for row in ['B0','B3','B4','B5','B6']]
        bb2=[cells[('B',row,b,s)]['chi'] for row in ['B0','B3']]
        print(b,s,'C0-C6 range %.4f [%.4f..%.4f]'%(max(cc)-min(cc),min(cc),max(cc)),' C0-6,12,13 %.4f'%(max(cc2)-min(cc2)),' B0,B3-B6 range %.4f [%.4f..%.4f]'%(max(bb)-min(bb),min(bb),max(bb)),' B0,B3 %.4f'%(max(bb2)-min(bb2)))
print('== spearman per beta, igniting cells')
for rows,lab in ((CR,'C0-C6'),(CR+['C8','C9','C10','C11','C12','C13'],'C0-C13 no C7')):
  for b in BETAS:
    ig=[cells[('C',row,b,s)] for row in rows for s in SEEDS if cells[('C',row,b,s)]['chi']>=0.10]
    if len(ig)<4: print(lab,b,'n',len(ig)); continue
    chi=[x['chi'] for x in ig]; w=[x['found']-x['corr'] for x in ig]; c=[x['corr'] for x in ig]; p=[x['corr']/x['found'] for x in ig]
    print(lab,b,'n %d  wrong %.3f correct %.3f prec %.3f'%(len(ig),spearman(chi,w),spearman(chi,c),spearman(chi,p)))
print('== B rows seeds and chi')
for b in BETAS:
    for row in ['B0','B3','B4','B5','B6']:
        out=[]
        for s in SEEDS:
            x=cells[('B',row,b,s)]
            sc=x.get('scorr'); sf=x.get('sfound')
            if row=='B0': sc=cells[('B','B0',b,s)]['scorr']; sf=cells[('B','B0',b,s)]['sfound']
            out.append('%s/%s %.4f'%(sc,sf,x['chi']))
        print(b,row,' | '.join(out))
print('== B ignition counts all rows')
for b in BETAS:
    print(b, {row: sum(cells[('B',row,b,s)]['chi']>=0.1 for s in SEEDS) for row in ['B0','B1','B2','B3','B4','B5','B6','B7','B8']})
print('== C range per pair over C0..C6 at b10-b30 excluding the C5 b30_s2 collapse; B range')
