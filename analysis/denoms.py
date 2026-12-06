import numpy as np, collections, os, json, sys
from scipy import sparse
from scipy.optimize import nnls
from scipy.stats import spearmanr
rows=[l.rstrip('\n').split('\t') for l in open('books/nt.tsv')]
lab=[r[0] for r in rows]; txt=[r[1] for r in rows]; book=[r[2] for r in rows]; n=len(rows)
dt=np.dtype([('a','<u4'),('b','<u4'),('s','<f4'),('r','<u4')])
models=['gemini','openai','jev','microsoft','liquid','perplexity']
personas=os.environ.get('P','catholic,orthodox,anglican,lutheran,presbyterian,baptist,methodist,pentecostal,atheist').split(',')
church=[p for p in personas if p!='atheist']
def scores(a,b,s):
    W=sparse.coo_matrix((np.r_[s,1-s],(np.r_[b,a],np.r_[a,b])),shape=(n,n)).tocsr(); T=W+W.T; W=W.multiply(T.power(-1)).tocsr()
    out=np.asarray(W.sum(1)).ravel(); c=out.max()*1.05; p=np.full(n,1/n); WT=W.T.tocsr()
    for _ in range(40000):
        q=p*(1-out/c)+WT.dot(p)/c
        if np.max(np.abs(q-p)/np.maximum(p,1e-300))<1e-7: p=q; break
        p=q
    return p/p.sum()
def rank_of(s):
    o=np.argsort(-s); rk=np.empty(n); rk[o]=np.arange(n); return rk
def load(tag,m):
    p=f'runs/nt-{tag}-{m}/votes.bin'
    if not os.path.exists(p): return None
    V=np.fromfile(p,dtype=dt); V=V[V['r']<6]
    return {(int(a),int(b)):float(s) for a,b,s in zip(V['a'],V['b'],V['s'])}
logit=lambda x: np.log(x/(1-x))
D={}
for m in models:
    d={t:load(t,m) for t in ['own']+personas}
    if any(v is None for v in d.values()): print("missing",m,[t for t,v in d.items() if v is None]); continue
    keys=sorted(set.intersection(*[set(v) for v in d.values()]))
    D[m]=dict(keys=keys, X={t:np.array([d[t][k] for k in keys]) for t in d})
    print(m, "pairs answered under all ten prompts:", len(keys))
models=[m for m in models if m in D]

print("\n=== 1. pair-level agreement of the model's OWN preference with each persona (correlation of logit share, same pairs)")
print(f"{'':12}"+"".join(f"{p[:11]:>12}" for p in personas))
C={}
for m in models:
    X=D[m]['X']; C[m]=[np.corrcoef(logit(X['own']),logit(X[p]))[0,1] for p in personas]
    print(f"{m:12}"+"".join(f"{c:12.3f}" for c in C[m]))
print(f"{'MEAN':12}"+"".join(f"{c:12.3f}" for c in np.mean([C[m] for m in models],0)))
print("  share of pairs where the persona picks the same side as the model's own choice:")
for m in models:
    X=D[m]['X']; print(f"{m:12}"+"".join(f"{np.mean((X['own']>.5)==(X[p]>.5)):12.3f}" for p in personas))

print("\n=== 2. what is DISTINCTIVE: remove what all eight church personas share (their mean), then correlate own-minus-mean with persona-minus-mean")
R2={}
for m in models:
    X=D[m]['X']; mu=np.mean([logit(X[p]) for p in church],0)
    own=logit(X['own'])-mu; R2[m]=[np.corrcoef(own,logit(X[p])-mu)[0,1] for p in church]
    print(f"{m:12}"+"".join(f"{c:12.3f}" for c in R2[m])+f"   | own vs church-mean r={np.corrcoef(logit(X['own']),mu)[0,1]:.3f}")
print(f"{'MEAN':12}"+"".join(f"{c:12.3f}" for c in np.mean([R2[m] for m in models],0)))

print("\n=== 3. mixture: non-negative weights that best rebuild the model's own answers from the personas (normalised to 100)")
W={}
for m in models:
    X=D[m]['X']; A=np.stack([logit(X[p]) for p in personas],1); y=logit(X['own']); w,_=nnls(A,y); r2=1-np.sum((A@w-y)**2)/np.sum((y-y.mean())**2)
    W[m]=100*w/w.sum(); print(f"{m:12}"+"".join(f"{c:12.0f}" for c in W[m])+f"   R²={r2:.2f} scale={w.sum():.2f}")
print(f"{'MEAN':12}"+"".join(f"{c:12.0f}" for c in np.mean([W[m] for m in models],0)))
print("  church personas only (atheist left out):")
for m in models:
    X=D[m]['X']; A=np.stack([logit(X[p]) for p in church],1); y=logit(X['own']); w,_=nnls(A,y); r2=1-np.sum((A@w-y)**2)/np.sum((y-y.mean())**2)
    W[m]=100*w/w.sum(); print(f"{m:12}"+"".join(f"{c:12.0f}" for c in W[m])+f"   R²={r2:.2f}")
print(f"{'MEAN':12}"+"".join(f"{c:12.0f}" for c in np.mean([W[m] for m in models],0)))

print("\n=== 4. persona vs persona (mean over models, pair-level correlation)")
M=np.mean([[[np.corrcoef(logit(D[m]['X'][p]),logit(D[m]['X'][q]))[0,1] for q in personas] for p in personas] for m in models],0)
print(f"{'':12}"+"".join(f"{p[:11]:>12}" for p in personas))
for i,p in enumerate(personas): print(f"{p:12}"+"".join(f"{c:12.2f}" for c in M[i]))

print("\n=== 5. cross-model agreement on the same pairs, per prompt (mean pairwise correlation between models)")
common=sorted(set.intersection(*[set(D[m]['keys']) for m in models]));
for t in ['own']+personas:
    V=[]
    for m in models:
        ix={k:i for i,k in enumerate(D[m]['keys'])}; V.append(logit(D[m]['X'][t][[ix[k] for k in common]]))
    cc=np.corrcoef(V); print(f"  {t:13} {np.mean(cc[np.triu_indices(len(models),1)]):.2f}")

print("\n=== 6. rankings (rank centrality, votes pooled over models)")
RK={}
for t in ['own']+personas:
    a=[];b=[];s=[]
    for m in models:
        k=np.array(D[m]['keys']); a.append(k[:,0]); b.append(k[:,1]); s.append(D[m]['X'][t])
    RK[t]=rank_of(scores(np.concatenate(a),np.concatenate(b),np.concatenate(s)))
np.save('runs/nt-pooled-ranks.npy',np.stack([RK[t] for t in ['own']+personas]))
cut=lambda i: f"{lab[i]} “{txt[i][:95]}{'…' if len(txt[i])>95 else ''}”"
for t in ['own']+personas:
    print(f"\n-- {t} top 6:"); [print("    "+cut(i)) for i in np.argsort(RK[t])[:6]]
print("\nspearman of pooled rankings, own vs persona:", {p:round(spearmanr(RK['own'],RK[p])[0],3) for p in personas})
mu=np.mean([RK[p] for p in church],0)
print("\n-- verses each church persona ranks far above the other churches' average:")
for p in church:
    d=RK[p]-mu; print(f"  {p}:"); [print(f"      ({int(mu[i])+1}→{int(RK[p][i])+1}) "+cut(i)) for i in np.argsort(d)[:6]]
print("\n-- verses the models themselves rank far above every church persona's average (and far below):")
d=RK['own']-mu; [print(f"      ({int(mu[i])+1}→{int(RK['own'][i])+1}) "+cut(i)) for i in np.argsort(d)[:10]]; print("   below:"); [print(f"      ({int(mu[i])+1}→{int(RK['own'][i])+1}) "+cut(i)) for i in np.argsort(-d)[:10]]
books=list(dict.fromkeys(book)); bi=np.array([books.index(x) for x in book])
print("\n-- mean percentile by book (lower = preferred):")
print(f"{'':16}{'own':>6}"+"".join(f"{p[:6]:>7}" for p in personas))
for j,bk in enumerate(books):
    print(f"{bk:16}{100*RK['own'][bi==j].mean()/n:6.0f}"+"".join(f"{100*RK[p][bi==j].mean()/n:7.0f}" for p in personas))
