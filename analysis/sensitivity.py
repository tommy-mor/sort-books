import json,glob,collections,itertools,re,sys
import numpy as np
from scipy.stats import spearmanr
src=open('analysis/feasts.py').read()
head=src.split("# universe = feasts")[0]
exec(head)
pub=json.load(open(sys.argv[1])); own_items=pub['items']; own_order=[own_items[i] for i in pub['rankings']['Models, unhinted (all six pooled)']]
print("binding values:",collections.Counter(l['binding'] for l in L)); print("families:",collections.Counter(l['fam'] for l in L))
def build(minfam=3,rej_bottom=True,lists=None):
    LL=[dict(l) for l in (lists or L)]
    cnt=collections.Counter(); famcnt=collections.defaultdict(set)
    for l in L:
        for t in l['tiers']:
            for x in t: cnt[x]+=1; famcnt[x].add(l['fam'])
    core=[x for x in cnt if len(famcnt[x])>=minfam]
    for l in LL:
        kept={x for t in l['tiers'] for x in t}; rej=[]
        for r in l['rej']:
            if r.upper().startswith('ALL') or 'other' in r.lower(): rej+=[x for x in core if x not in kept]
            elif r in cnt: rej.append(r)
        rej=[x for x in dict.fromkeys(rej) if x not in kept]
        l['pos']={x:i for i,t in enumerate(l['tiers']) for x in t}
        if rej_bottom and rej and l['tiers']:
            for x in rej: l['pos'][x]=len(l['tiers'])
    return LL,sorted(core)
def merged(LL,items,weight,group=lambda l:l['fam'],hi_share=2/3):
    ix={x:i for i,x in enumerate(items)}; n=len(items)
    fams=collections.defaultdict(list)
    for l in LL: fams[group(l)].append(l)
    num=np.zeros((n,n)); den=np.zeros((n,n))
    for fam,ls in fams.items():
        s=np.zeros((n,n)); c=np.zeros((n,n))
        for l in ls:
            for a,b in itertools.combinations([x for x in l['pos'] if x in ix],2):
                if l['pos'][a]!=l['pos'][b]:
                    hi,lo=(a,b) if l['pos'][a]<l['pos'][b] else (b,a); i,j=ix[hi],ix[lo]; s[i,j]+=hi_share; s[j,i]+=1-hi_share; c[i,j]+=1; c[j,i]+=1
        m=c>0; w=weight(fam,ls)
        num[m]+=w*s[m]/c[m]; den[m]+=w
    share=np.where(den>0,num/np.maximum(den,1e-12),np.nan)
    W=np.nan_to_num(share.T.copy()); np.fill_diagonal(W,0); out=W.sum(1); c=out.max()*1.05; p=np.full(n,1/n)
    for _ in range(200000):
        q=p*(1-out/c)+W.T@p/c
        if np.max(np.abs(q-p)/np.maximum(p,1e-300))<1e-10: break
        p=q
    return [items[i] for i in np.argsort(-q)]
BIG={"Catholic":"Catholic","Eastern Orthodox":"Orthodox","Oriental Orthodox":"Orthodox","Church of the East":"Orthodox"}
variants={
 "A one family one vote (published)": dict(),
 "B one list one vote (no dedup)": dict(group=lambda l:l['slug']),
 "C weighted by adherents": dict(weight=lambda f,ls:FAM_N.get(f,1.0)),
 "D three blocs: Catholic/Orthodox/Protestant": dict(group=lambda l:BIG.get(l['fam'],"Protestant")),
 "E silence is not a vote (rejected feasts dropped)": dict(rej_bottom=False),
 "F binding lists only": dict(lists='binding'),
 "G 9:1 votes instead of 2:1": dict(hi_share=0.9),
 "H feasts ranked by ≥2 families": dict(minfam=2),
 "I feasts ranked by ≥5 families": dict(minfam=5),
 "J no Catholic lists": dict(lists='nocath'),
 "K liturgical only (Cath/Orth/Angl/Luth)": dict(lists='lit'),
 "L low-church only (Reformed/Baptist/Restorationist/…)": dict(lists='low'),
}
LIT={"Catholic","Eastern Orthodox","Oriental Orthodox","Church of the East","Anglican","Lutheran"}
base=None
for name,kw in variants.items():
    kw=dict(kw); ls=kw.pop('lists',None)
    sel=None
    if ls=='binding': sel=[l for l in L if l['binding'] in ('binding','law','normative','yes',True)]
    if ls=='nocath': sel=[l for l in L if l['fam']!='Catholic']
    if ls=='lit': sel=[l for l in L if l['fam'] in LIT]
    if ls=='low': sel=[l for l in L if l['fam'] not in LIT]
    LL,items=build(minfam=kw.pop('minfam',3),rej_bottom=kw.pop('rej_bottom',True),lists=sel)
    o=merged(LL,items,kw.pop('weight',lambda f,ls:1.0),**kw)
    if base is None: base=o
    pos=lambda x:(o.index(x)+1) if x in o else None
    common=[x for x in base if x in o]; rho=spearmanr([base.index(x) for x in common],[o.index(x) for x in common])[0]
    cm=[x for x in own_order if x in o]; rm=spearmanr([own_order.index(x) for x in cm],[o.index(x) for x in cm])[0]
    key={k:pos(k) for k in ["Christmas","Assumption / Dormition of Mary","Sunday (ordinary)","Epiphany","Annunciation","Ash Wednesday","All Saints","Thanksgiving Day"] }
    print(f"\n{name}  lists={len(LL)} n={len(items)}  ρ vs published={rho:.2f}  ρ vs models unhinted={rm:.2f}\n   top10: {' · '.join(o[:10])}\n   {key}")
print("\nitems containing Sunday/Assum/Reform:",[x for x in base if re.search('Sunday|Assum|Dormi|Reform',x)])
print("\nMODELS unhinted pooled order:"); print(" · ".join(f"{i+1}.{x}" for i,x in enumerate(own_order)))
for k in pub['rankings']:
    if 'pooled' in k and 'unhinted' not in k: print(k,":"," · ".join(pub['rankings'][k] and [own_items[i] for i in pub['rankings'][k]][:8]))
