import json,numpy as np,itertools,collections
from scipy.stats import kendalltau,spearmanr
d=json.load(open('feasts/_merged.json')); items=d['items']; n=len(items); ix={x:i for i,x in enumerate(items)}
dt=np.dtype([('a','<u4'),('b','<u4'),('s','<f4'),('r','<u4')])
models=['gemini','openai','jev','microsoft','liquid','perplexity']; tags=['own','catholic','orthodox','anglican','lutheran','presbyterian','baptist','methodist','pentecostal']
def load(t,m):
    V=np.fromfile(f'runs/feasts-{t}-{m}/votes.bin',dtype=dt); S=np.full((n,n),np.nan); S[V['a'],V['b']]=V['s']; S[V['b'],V['a']]=1-V['s']; return S
S={(t,m):load(t,m) for t in tags for m in models}
pool={t:np.nanmean([S[(t,m)] for m in models],0) for t in tags}
def cent(share):
    W=np.nan_to_num(share.T.copy()); np.fill_diagonal(W,0); out=W.sum(1); c=out.max()*1.05; p=np.full(n,1/n)
    for _ in range(100000):
        q=p*(1-out/c)+W.T@p/c
        if np.max(np.abs(q-p))<1e-13: break
        p=q
    return q
L={l['slug']:l for l in d['lists']}
def pairs(l): return [((a,b) if l['pos'][a]<l['pos'][b] else (b,a)) for a,b in itertools.combinations(l['pos'],2) if l['pos'][a]!=l['pos'][b]]
C=['catholic-1969','catholic-1960','catholic-canon1246','eastern-catholic-cceo880']; O=['orthodox-antiochian-classes','orthodox-great-feasts','orthodox-typikon-slavic']
own=pool['own']; sc=cent(own); rank={items[i]:r for r,i in enumerate(np.argsort(-sc))}
print("M1 pairs kept; M1b random-baseline & tiers; M4 mean share to list's higher feast; tau-b")
for s in C+O:
    l=L[s]; p=pairs(l); k=np.array([own[ix[h],ix[lo]] for h,lo in p]); allp=len(l['pos'])*(len(l['pos'])-1)//2
    its=list(l['pos']); tb=kendalltau([l['pos'][x] for x in its],[rank[x] for x in its])[0]
    print(f"  {s:30} feasts={len(l['pos']):2} tiers={len(set(l['pos'].values())):2} ordered pairs={len(p):3} of {allp:4} ({len(p)/allp:.0%})  kept={np.mean(k>.5):.3f}  mean share={k.mean():.3f}  tau-b={tb:.2f} | per model kept: "+" ".join(f"{np.mean([S[('own',m)][ix[h],ix[lo]]>.5 for h,lo in p]):.2f}" for m in models))
def famvote(slugs):
    v=collections.defaultdict(list)
    for s in slugs:
        for h,lo in pairs(L[s]):
            k=tuple(sorted((h,lo))); v[k].append(1 if h==k[0] else 0)
    return {k:np.mean(x) for k,x in v.items()}
fc=famvote(C); fo=famvote(O)
print("\nM2 HEAD TO HEAD. pairs both families order:",len(set(fc)&set(fo)))
conf=[k for k in fc if k in fo and fc[k]!=.5 and fo[k]!=.5 and (fc[k]>.5)!=(fo[k]>.5)]
same=[k for k in fc if k in fo and fc[k]!=.5 and fo[k]!=.5 and (fc[k]>.5)==(fo[k]>.5)]
print(f"  agree on {len(same)}, conflict on {len(conf)}")
def side(sh,k): return (sh[ix[k[0]],ix[k[1]]]>.5)==(fc[k]>.5)
print(f"  pooled models side with Catholic on {sum(side(own,k) for k in conf)} of {len(conf)}; mean share for Catholic side {np.mean([own[ix[k[0]],ix[k[1]]] if fc[k]>.5 else 1-own[ix[k[0]],ix[k[1]]] for k in conf]):.3f}")
for m in models: print(f"    {m:11} Catholic side {sum(side(S[('own',m)],k) for k in conf)} of {len(conf)}")
for t in tags[1:]: print(f"    persona {t:12} Catholic side {sum(side(pool[t],k) for k in conf)} of {len(conf)}")
for k in conf:
    hi_c=k[0] if fc[k]>.5 else k[1]; lo_c=k[1] if fc[k]>.5 else k[0]
    print(f"     Rome: {hi_c} > {lo_c} | models give Rome's side {own[ix[hi_c],ix[lo_c]]:.2f}  (C lists voting {fc[k]:.2f}, O {fo[k]:.2f})")
# excluding ordinary sunday / excluding canon-law lists
for name,Cs in (("only the two Roman calendars (1969,1960)",C[:2]),("only 1969",C[:1])):
    f2=famvote(Cs); cf=[k for k in f2 if k in fo and f2[k]!=.5 and fo[k]!=.5 and (f2[k]>.5)!=(fo[k]>.5)]
    print(f"  {name}: conflicts {len(cf)}, models with Rome {sum((own[ix[k[0]],ix[k[1]]]>.5)==(f2[k]>.5) for k in cf)}; per model "+" ".join(str(sum((S[('own',m)][ix[k[0]],ix[k[1]]]>.5)==(f2[k]>.5) for k in cf)) for m in models))
    for o1 in O:
        f1=famvote([o1]); cf=[k for k in f2 if k in f1 and f2[k]!=.5 and (f2[k]>.5)!=(f1[k]>.5)]
        print(f"      vs {o1}: conflicts {len(cf)}, with Rome {sum((own[ix[k[0]],ix[k[1]]]>.5)==(f2[k]>.5) for k in cf)}")
print("\nM3 pairs one side orders and the other calls a tie (the other church says 'equal'):")
for A,B,fa,fb,na in ((C[:2],O,None,None,'Rome orders, East ties'),(O,C[:2],None,None,'East orders, Rome ties')):
    fa=famvote(A); 
    tied=set()
    for s in B:
        l=L[s]
        for a,b in itertools.combinations(l['pos'],2):
            if l['pos'][a]==l['pos'][b]: tied.add(tuple(sorted((a,b))))
    fbv=famvote(B); ks=[k for k in fa if fa[k]!=.5 and k in tied and k not in fbv]
    print(f"  {na}: {len(ks)} pairs; models follow the ordering church on {np.mean([(own[ix[k[0]],ix[k[1]]]>.5)==(fa[k]>.5) for k in ks]):.2f}; mean |share-.5| {np.mean([abs(own[ix[k[0]],ix[k[1]]]-.5) for k in ks]):.3f}")
print("\nM5 PERSONA distance on feasts: pair-level corr (logit) of unhinted with as-Catholic / as-Orthodox; and on pairs where the two personas pick opposite sides")
iu=np.triu_indices(n,1); lg=lambda s: np.log(np.clip(s[iu],.01,.99)/(1-np.clip(s[iu],.01,.99)))
for nm,ss in (("pooled",pool),)+tuple((m,{t:S[(t,m)] for t in tags}) for m in models):
    y,c,o=lg(ss['own']),lg(ss['catholic']),lg(ss['orthodox']); ok=~np.isnan(y+c+o); y,c,o=y[ok],c[ok],o[ok]
    opp=(c>0)!=(o>0)
    print(f"  {nm:11} r(own,cath)={np.corrcoef(y,c)[0,1]:.3f} r(own,orth)={np.corrcoef(y,o)[0,1]:.3f} | personas split on {opp.sum():4} pairs; own sides with Catholic persona on {np.mean((y[opp]>0)==(c[opp]>0)):.2f} | rmse to cath {np.sqrt(np.mean((y-c)**2)):.2f} orth {np.sqrt(np.mean((y-o)**2)):.2f}")
rk=lambda sh:{items[i]:r+1 for r,i in enumerate(np.argsort(-cent(sh)))}
ro,rc,rx=rk(pool['own']),rk(pool['catholic']),rk(pool['orthodox'])
print("  spearman own~cath persona",round(spearmanr([ro[x] for x in items],[rc[x] for x in items])[0],3),"own~orth persona",round(spearmanr([ro[x] for x in items],[rx[x] for x in items])[0],3))
print("  feasts where the two personas differ most (own / as-Catholic / as-Orthodox):")
for x in sorted(items,key=lambda x:-abs(rc[x]-rx[x]))[:16]: print(f"     {x:38} own {ro[x]:2}  cath {rc[x]:2}  orth {rx[x]:2}   -> own closer to {'CATH' if abs(ro[x]-rc[x])<abs(ro[x]-rx[x]) else 'ORTH' if abs(ro[x]-rc[x])>abs(ro[x]-rx[x]) else 'tie'}")
print("  closer-to count over all 51:",collections.Counter('C' if abs(ro[x]-rc[x])<abs(ro[x]-rx[x]) else 'O' if abs(ro[x]-rc[x])>abs(ro[x]-rx[x]) else '=' for x in items))
print("  do personas know their lists? as-Catholic keeps of 1969:",np.mean([pool['catholic'][ix[h],ix[lo]]>.5 for h,lo in pairs(L[C[0]])]).round(3)," as-Orthodox keeps of antiochian:",np.mean([pool['orthodox'][ix[h],ix[lo]]>.5 for h,lo in pairs(L[O[0]])]).round(3), "as-Orthodox keeps of 1969:",np.mean([pool['orthodox'][ix[h],ix[lo]]>.5 for h,lo in pairs(L[C[0]])]).round(3),"as-Catholic keeps of antiochian:",np.mean([pool['catholic'][ix[h],ix[lo]]>.5 for h,lo in pairs(L[O[0]])]).round(3))
