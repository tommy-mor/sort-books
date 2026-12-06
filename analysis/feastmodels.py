import json,numpy as np,itertools,os,collections
d=json.load(open('feasts/_merged.json')); items=d['items']; n=len(items); ix={x:i for i,x in enumerate(items)}
dt=np.dtype([('a','<u4'),('b','<u4'),('s','<f4'),('r','<u4')])
models=['gemini','openai','jev','microsoft','liquid','perplexity']; tags=['own','catholic','orthodox','anglican','lutheran','presbyterian','baptist','methodist','pentecostal']
def load(t,m):
    V=np.fromfile(f'runs/feasts-{t}-{m}/votes.bin',dtype=dt); S=np.full((n,n),np.nan)
    S[V['a'],V['b']]=V['s']; S[V['b'],V['a']]=1-V['s']; return S
S={(t,m):load(t,m) for t in tags for m in models}
pool={t:np.nanmean([S[(t,m)] for m in models],0) for t in tags}
def cent(share):
    W=np.nan_to_num(share.T.copy()); np.fill_diagonal(W,0); out=W.sum(1); c=out.max()*1.05; p=np.full(n,1/n)
    for _ in range(100000):
        q=p*(1-out/c)+W.T@p/c
        if np.max(np.abs(q-p))<1e-13: break
        p=q
    return q
def order(share): return [items[i] for i in np.argsort(-cent(share))]
print("=== the models' own ranking, pooled (unhinted: 'Which is the more important feast?')")
o=order(pool['own']); mr=d['ranks']['one family one vote']
for k,x in enumerate(o): print(f"  {k+1:2}. {x:40} merged-churches rank {int(mr[ix[x]])+1}")
print("\nper-model top 8:"); 
for m in models: print(f"  {m:11}"+"; ".join(order(S[('own',m)])[:8]))
lists=[l for l in d['lists']]
def pairs(l):
    out=[]
    for a,b in itertools.combinations(l['pos'],2):
        if l['pos'][a]!=l['pos'][b]: out.append((a,b) if l['pos'][a]<l['pos'][b] else (b,a))
    return out
def acc(share,l):
    v=[share[ix[h],ix[lo]] for h,lo in pairs(l)]; v=[x for x in v if not np.isnan(x)]
    return (np.mean(np.array(v)>.5), np.mean(v), len(v)) if v else (np.nan,np.nan,0)
big=[l for l in lists if len(pairs(l))>=20]
print("\n=== share of each official list's orderings the unhinted models agree with  [pooled | per model]   (mean probability given to the church's higher feast)")
rows=[]
for l in big:
    a,p,k=acc(pool['own'],l); rows.append((a,l,p,k))
for a,l,p,k in sorted(rows,key=lambda r:-r[0]):
    print(f"  {l['slug']:32} {l['fam'][:14]:14} {a:.3f} (p={p:.2f}, {k:3} pairs) | "+" ".join(f"{acc(S[('own',m)],l)[0]:.2f}" for m in models))
# merged
ml=dict(pos={x:r for x,r in zip(items,mr)})
print(f"  {'MERGED CHURCHES':47} {acc(pool['own'],ml)[0]:.3f} | "+" ".join(f"{acc(S[('own',m)],ml)[0]:.2f}" for m in models))
print("\n=== restricted to pairs where church families DISAGREE (the only pairs that can tell denominations apart)")
fam=collections.defaultdict(lambda: collections.defaultdict(list))
for l in lists:
    for h,lo in pairs(l):
        k=tuple(sorted((h,lo))); fam[l['fam']][k].append(1 if h==k[0] else 0)
famv={f:{k:np.mean(v) for k,v in ps.items() if np.mean(v)!=.5} for f,ps in fam.items()}
contested={k for f in famv for k,v in famv[f].items() if any(k in famv[g] and (famv[g][k]>.5)!=(v>.5) for g in famv)}
print(f"  {len(contested)} contested pairs")
for f in sorted(famv,key=lambda f:-len(famv[f])):
    ks=[k for k in famv[f] if k in contested]
    if len(ks)<8: continue
    def a(sh): return np.mean([(sh[ix[k[0]],ix[k[1]]]>.5)==(famv[f][k]>.5) for k in ks])
    print(f"  {f:20} {a(pool['own']):.2f} of {len(ks):3} pairs | "+" ".join(f"{a(S[('own',m)]):.2f}" for m in models)+"   | personas: "+" ".join(f"{t[:5]}={a(pool[t]):.2f}" for t in tags[1:]))
print("\n=== do personas know their own church?  rows: persona (pooled models); columns: official lists; cell = share of the list's orderings kept")
cols=['catholic-1969','orthodox-antiochian-classes','anglican-cofe','lutheran-elca','methodist-umc','presbyterian-pcusa-2018','presbyterian-westminster-1645','reformed-helvetic-1566','coptic']
L={l['slug']:l for l in lists}
print(" "*14+"".join(f"{c[:11]:>12}" for c in cols))
for t in tags: print(f"  {t:12}"+"".join(f"{acc(pool[t],L[c])[0]:12.2f}" for c in cols))
print("\n=== persona rankings, pooled, top 10")
for t in tags[1:]: print(f"  {t:12}"+"; ".join(order(pool[t])[:10]))
print("\n=== where does each persona put: Sunday (ordinary), Christmas, Assumption, Reformation n/a, All Saints, Sts Peter and Paul")
for t in tags:
    o=order(pool[t]); print(f"  {t:12}"+"  ".join(f"{x.split(' /')[0]}={o.index(x)+1}" for x in ['Easter','Christmas','Good Friday','Pentecost','Sunday (ordinary)','Assumption / Dormition of Mary','Annunciation','All Saints','Transfiguration','Thanksgiving Day']))
print("\n=== pair-level correlation of unhinted with each persona (pooled; and mixture weights by NNLS)")
from scipy.optimize import nnls
iu=np.triu_indices(n,1); lg=lambda s: np.log(np.clip(s[iu],.01,.99)/(1-np.clip(s[iu],.01,.99)))
for scope,ss in (("pooled",pool),)+tuple((m,{t:S[(t,m)] for t in tags}) for m in models):
    y=lg(ss['own']); A=np.stack([lg(ss[t]) for t in tags[1:]],1); ok=~np.isnan(y)&~np.isnan(A).any(1); w,_=nnls(A[ok],y[ok])
    print(f"  {scope:11} r: "+" ".join(f"{t[:5]}={np.corrcoef(y[ok],A[ok,i])[0,1]:.2f}" for i,t in enumerate(tags[1:]))+"  | mix%: "+" ".join(f"{t[:5]}={100*x/w.sum():.0f}" for t,x in zip(tags[1:],w)))
