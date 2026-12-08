import json,glob,os,numpy as np
from scipy import sparse
from scipy.stats import spearmanr
from scipy.sparse.csgraph import connected_components
dt=np.dtype([('a','<u4'),('b','<u4'),('s','<f4'),('r','<u4')])
def scores(n,a,b,s):
    W=sparse.coo_matrix((np.r_[s,1-s],(np.r_[b,a],np.r_[a,b])),shape=(n,n)).tocsr(); T=W+W.T; T.data=1/T.data; W=W.multiply(T).tocsr()
    out=np.asarray(W.sum(1)).ravel(); c=out.max()*1.05; p=np.full(n,1/n); WT=W.T.tocsr()
    for _ in range(200000):
        q=p*(1-out/c)+WT.dot(p)/c
        if np.max(np.abs(q-p)/np.maximum(p,1e-300))<1e-8: p=q; break
        p=q
    return p
print("RUN SIZES")
for r in sorted(glob.glob('runs/*/votes.bin')):
    name=r.split('/')[1]
    if name.startswith('nt-') and not name.startswith('nt-own'): continue
    if name.startswith('feasts-') and not name.startswith('feasts-own'): continue
    V=np.fromfile(r,dtype=dt); m=json.load(open(os.path.dirname(r)+'/meta.json')); n=len(m['items'])
    print(f"  {name:28} n={n:6} votes={len(V):7} rounds={int(V['r'].max())+1} votes/n={len(V)/n:.2f} per-round={np.bincount(V['r'])[:8].tolist()}")
print("\nFEASTS: ranking from first k rounds vs ranking from all 1275 pairs (spearman), scalar vs binarised votes; mean over 6 models")
res={}
for m in ['gemini','openai','jev','microsoft','liquid','perplexity']:
    V=np.fromfile(f'runs/feasts-own-{m}/votes.bin',dtype=dt); n=51
    full=scores(n,V['a'],V['b'],V['s'])
    for k in [1,2,3,4,6,8,12,20,40]:
        U=V[V['r']<k]
        nc=connected_components(sparse.coo_matrix((np.ones(len(U)),(U['a'],U['b'])),shape=(n,n)),directed=False)[0]
        sc=scores(n,U['a'],U['b'],U['s']); bi=scores(n,U['a'],U['b'],np.where(U['s']>.5,.99,.01).astype('f4'))
        res.setdefault(k,[]).append((len(U),nc,spearmanr(sc,full)[0],spearmanr(bi,full)[0]))
for k,v in res.items():
    v=np.array(v).mean(0); print(f"  rounds={k:3} votes={v[0]:6.0f} ({v[0]/51:.1f}n) components={v[1]:.1f} scalar ρ={v[2]:.3f} binary ρ={v[3]:.3f}")
print("\nNT own: components after k rounds, and spearman of k-round ranking vs 6-round ranking; cross-model agreement")
R={}
for m in ['gemini','openai','jev','microsoft','liquid','perplexity']:
    V=np.fromfile(f'runs/nt-own-{m}/votes.bin',dtype=dt); n=7957; V=V[V['r']<6]
    full=scores(n,V['a'],V['b'],V['s']); R[m]=full
    row=[]
    for k in [1,2,3,4,5]:
        U=V[V['r']<k]; nc=connected_components(sparse.coo_matrix((np.ones(len(U)),(U['a'],U['b'])),shape=(n,n)),directed=False)[0]
        row.append(f"k={k} votes={len(U)} comp={nc} ρ={spearmanr(scores(n,U['a'],U['b'],U['s']),full)[0]:.3f}")
    print(" ",m," | ".join(row))
ms=list(R); print("  cross-model spearman of full NT rankings:",np.round([spearmanr(R[a],R[b])[0] for i,a in enumerate(ms) for b in ms[i+1:]],2))
# split-half within a model: odd vs even rounds can't (connectivity). Instead windows used:
V=np.fromfile('runs/nt-own-gemini/votes.bin',dtype=dt); print(json.load(open('runs/nt-own-gemini/meta.json')).keys())
