from math import factorial
def comb(n,k): return factorial(n)//(factorial(k)*factorial(n-k))
def pge(n,k,p): return sum(comb(n,i)*p**i*(1-p)**(n-i) for i in range(k,n+1))
def ple(n,k,p): return sum(comb(n,i)*p**i*(1-p)**(n-i) for i in range(0,k+1))
q=5/9
print('P(A fails >=k of 9), q=5/9:', [(k,round(pge(9,k,q),3)) for k in range(0,10)])
for q in (5/9,0.4,0.3):
    for n in range(5,40):
        if pge(n,5,q)>=0.8: print('q=%.3f: n for P(>=5 fails)>=0.8:'%q,n); break
# exact one-sided sign test: min discordant m with 0.5^m<0.05 -> 5
print('0.5^m', [(m,0.5**m) for m in range(3,7)])
# Part R: failed cell rescued by >=1 of 2 independent runs, p_ign=4/9
p=4/9
r=1-(1-p)**2
print('rescue prob per failed cell',r, 'P(all 5)',r**5,'P(none)',(1-r)**5, 'P(1..4)',1-r**5-(1-r)**5)
print('A ignitions of 18 at p=4/9: P(4..14)', sum(comb(18,i)*p**i*(1-p)**(18-i) for i in range(4,15)), 'P(4..12)',sum(comb(18,i)*p**i*(1-p)**(18-i) for i in range(4,13)))
# times
A={'b50_s0':(13862.7,5694,8000),'b50_s1':(26905.5,5682,21069),'b50_s2':(12196.8,5646,6395),
   'b60_s0':(19360.3,5099,14110),'b60_s1':(14395.1,8185,6058),'b60_s2':(13101.2,7317,5628),
   'b70_s0':(14631.8,11508,2988),'b70_s1':(28476.8,13342,14987),'b70_s2':(24809.9,11501,13171)}
B={'b50_s0':17592.4,'b50_s1':14835.7,'b50_s2':15458.3,'b60_s0':13458.2,'b60_s1':13745.7,'b60_s2':17097.7,'b70_s0':18597.7,'b70_s1':16035.6,'b70_s2':13552.8}
F={'b50_s0':732,'b50_s1':731,'b50_s2':734,'b60_s0':546,'b60_s1':549,'b60_s2':500,'b70_s0':298,'b70_s1':303,'b70_s2':304}
C={'b50_s0':26410.4,'b50_s1':24317.9,'b50_s2':28099.4,'b60_s0':25838.6,'b60_s1':44966.0,'b60_s2':29603.8,'b70_s0':6205.9,'b70_s1':5434.4,'b70_s2':5706.8}
both=['b50_s1','b60_s0','b70_s1','b70_s2']
for k in A:
    a,g,pr=A[k]; an=a-g; bp=B[k]+F[k]
    print(k,'A=%.0f G=%.0f A-G=%.0f A_phase2=%.0f B=%.0f F=%d B+F=%.0f ratio(B+F)/(A-G)=%.3f  endtoend (B+G+F)/A=%.3f'%(a,g,an,an-pr,B[k],F[k],bp,bp/an,(B[k]+g+F[k])/a), '*' if k in both else '')
sA=sum(v[0] for v in A.values()); sAn=sum(v[0]-v[1] for v in A.values()); sB=sum(B.values()); sC=sum(C.values())
print('sum A %.0f s = %.2f h; sum A-G %.0f = %.2f h; x2 = %.2f h; sum B %.0f = %.2f h; sum C %.0f = %.2f h'%(sA,sA/3600,sAn,sAn/3600,2*sAn/3600,sB,sB/3600,sC,sC/3600))
print('min/max A-G', min(v[0]-v[1] for v in A.values()), max(v[0]-v[1] for v in A.values()))
print('B repeat s0x3', (B['b50_s0']+B['b60_s0']+B['b70_s0'])/3600)
print('Gs', sorted(v[1] for v in A.values()))
for b in ('b50','b60','b70'):
    ks=[k for k in A if k.startswith(b)]
    print(b,'A GPU-h %.2f'%(sum(A[k][0] for k in ks)/3600),'A-G GPU-h %.2f'%(sum(A[k][0]-A[k][1] for k in ks)/3600),'B %.2f'%(sum(B[k] for k in ks)/3600),'C %.2f'%(sum(C[k] for k in ks)/3600))
