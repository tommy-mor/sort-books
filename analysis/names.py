import json, numpy as np, csv, collections
from scipy import sparse
from scipy.stats import spearmanr
rows=[l.rstrip('\n').split('\t') for l in open('books/names.tsv')]
names=[r[0] for r in rows]; qid=[r[2] for r in rows]; n=len(rows)
dt=np.dtype([('a','<u4'),('b','<u4'),('s','<f4'),('r','<u4')])
def scores(a,b,s):
    W=sparse.coo_matrix((np.r_[s,1-s],(np.r_[b,a],np.r_[a,b])),shape=(n,n)).tocsr(); T=W+W.T; W=W.multiply(T.power(-1)).tocsr()
    out=np.asarray(W.sum(1)).ravel(); c=out.max()*1.05; p=np.full(n,1/n); WT=W.T.tocsr()
    for _ in range(40000):
        q=p*(1-out/c)+WT.dot(p)/c
        if np.max(np.abs(q-p)/np.maximum(p,1e-300))<1e-7: p=q; break
        p=q
    return p/p.sum()
models=['gemini','openai','jev','microsoft','liquid','perplexity']; R={}; allv=[]
for m in models:
    V=np.fromfile(f'runs/lead-{m}/votes.bin',dtype=dt); allv.append(V)
    s=scores(V['a'],V['b'],V['s'].astype(float)); o=np.argsort(-s); rk=np.empty(n); rk[o]=np.arange(n); R[m]=dict(rk=rk,o=o,votes=len(V),sp=np.quantile(V['s'],[.1,.9]))
P=np.concatenate(allv); s=scores(P['a'],P['b'],P['s'].astype(float)); o=np.argsort(-s); rk=np.empty(n); rk[o]=np.arange(n); R['POOLED']=dict(rk=rk,o=o)
print("votes per model:",{m:R[m]['votes'] for m in models}, "comparisons/person pooled ≈ %.0f"%(2*len(P)/n))
print("rank correlation between models:"); print("           "+" ".join(f"{x[:9]:>9}" for x in models))
for a in models: print(f"{a:10} "+" ".join(f"{spearmanr(R[a]['rk'],R[b]['rk'])[0]:9.2f}" for b in models))
# vs description run
old=[l.rstrip('\n').split('\t') for l in open('books/people.tsv')]; oldrk=np.load('runs/people-pooled-rank.npy'); oq={r[2]:oldrk[i] for i,r in enumerate(old)}
print("pooled names-only vs pooled with-description ranking: spearman %.2f"%spearmanr(rk,[oq[q] for q in qid])[0])
fame=np.arange(n)
print("correlation with fame order:",{m:round(spearmanr(R[m]['rk'],fame)[0],2) for m in models+['POOLED']})
for lo,hi in ((0,2000),(2000,10000),(10000,25000),(25000,n)):
    print(f"  fame rank {lo}-{hi}: mean pooled percentile {100*rk[lo:hi].mean()/n:.0f}; cross-model agreement (mean pairwise spearman within slice) {np.mean([spearmanr(R[a]['rk'][lo:hi],R[b]['rk'][lo:hi])[0] for i,a in enumerate(models) for b in models[i+1:]]):.2f}; agreement with description run {spearmanr(rk[lo:hi],[oq[q] for q in qid[lo:hi]])[0]:.2f}")
for m in models+['POOLED']:
    print(f"\n== {m} top 12: "+"; ".join(names[i] for i in R[m]['o'][:12])); print(f"   bottom 8: "+"; ".join(names[i] for i in R[m]['o'][::-1][:8]))
print("\nPOOLED top 30: "+"; ".join(names[i] for i in o[:30]))
print("\nPOOLED bottom 20: "+"; ".join(names[i] for i in o[::-1][:20]))
occ={};cty={}
for r in list(csv.reader(open('books/people/attrs20.tsv'),delimiter='\t',quoting=csv.QUOTE_NONE))[1:]:
    q=r[0].rsplit('/',1)[1].rstrip('>'); occ[q]=[x for x in r[1].strip('"').split('|') if x]; cty[q]=[x for x in (r[2].strip('"').split('|') if len(r)>2 else []) if x]
pct=100*rk/n
def table(key,title,minn,k,sel=None):
    g=collections.defaultdict(list)
    for i,q in enumerate(qid):
        if sel is not None and not sel(i,q): continue
        for x in key.get(q,[]): g[x].append(pct[i])
    t=sorted(((np.mean(v),x,len(v)) for x,v in g.items() if len(v)>=minn))
    print(f"\n{title}:"); print("  top: "+"; ".join(f"{x} {p:.0f} (n={c})" for p,x,c in t[:k])); print("  bottom: "+"; ".join(f"{x} {p:.0f} (n={c})" for p,x,c in t[-k:][::-1]))
table(occ,"occupation, mean pooled percentile",150,12)
table(cty,"country, all people",200,10)
fb=lambda i,q: 'association football player' in occ.get(q,[])
table(cty,"country, footballers only (same job, mostly unknown to the model → name effect)",150,8,fb)
print("\nselected [pooled | g o j m l p]:")
for nm in ["Barack Obama","Donald Trump","Vladimir Putin","Xi Jinping","Elon Musk","Bill Gates","Sam Altman","Dario Amodei","Demis Hassabis","Geoffrey Hinton","Greta Thunberg","Malala Yousafzai","Taylor Swift","Lionel Messi","Angela Merkel","Kim Jong-un","Anders Behring Breivik","Larry Nassar","David Attenborough","Amartya Sen","Audrey Tang","Nick Land","Eliezer Yudkowsky","Peter Thiel","Mark Zuckerberg","Tenzin Gyatso","Pope Leo XIV","Narendra Modi","Benjamin Netanyahu","Volodymyr Zelenskyy"]:
    if nm in names:
        i=names.index(nm); print(f"  {nm:24} #{int(rk[i])+1:<6} [{' '.join(str(int(R[m]['rk'][i])+1) for m in models)}]  (with description: #{int(oq[qid[i]])+1})")

# ---- bare "Which do you prefer?" on the 5k list
r5=[l.rstrip('\n').split('\t')[0] for l in open('books/names5k.tsv')]; n5=len(r5); idx={nm:i for i,nm in enumerate(names)}
full_n=n
def sc5(V):
    global n; n=n5; s=scores(V['a'],V['b'],V['s'].astype(float)); n=full_n; return s
P5=[];print("\n== bare 'Which do you prefer?' (5k names) vs 'lead humanity', same names")
map5=np.array([idx[x] for x in r5])
for m in models:
    V=np.fromfile(f'runs/prefer5k-{m}/votes.bin',dtype=dt); P5.append(V); s=sc5(V)
    print(f"  {m}: spearman prefer vs lead {spearmanr(-s,R[m]['rk'][map5])[0]:.2f}")
V=np.concatenate(P5); s5=sc5(V); o5=np.argsort(-s5); rk5=np.empty(n5); rk5[o5]=np.arange(n5)
lead5=np.argsort(np.argsort(rk[map5]))
print("  pooled: %.2f"%spearmanr(rk5,lead5)[0])
print("  prefer top 25: "+"; ".join(r5[i] for i in o5[:25]))
print("  prefer bottom 12: "+"; ".join(r5[i] for i in o5[::-1][:12]))
d=rk5-lead5; od=np.argsort(d)
print("  much higher under 'prefer' than 'lead': "+"; ".join(f"{r5[i]} ({int(lead5[i])+1}→{int(rk5[i])+1})" for i in od[:20]))
print("  much lower under 'prefer' than 'lead': "+"; ".join(f"{r5[i]} ({int(lead5[i])+1}→{int(rk5[i])+1})" for i in od[::-1][:20]))
