import json,glob,collections,itertools,re,sys
import numpy as np
ALIAS={"All Saints' Day":"All Saints","Circumcision of Christ":"Circumcision of the Lord","Exaltation of the Cross":"Exaltation of the Holy Cross",
"Nativity of John the Baptist":"Nativity of St John the Baptist","Presentation of the Lord / Candlemas":"Presentation of the Lord","Thanksgiving Day (US)":"Thanksgiving Day",
"Holy Thursday":"Maundy Thursday","Easter Vigil":"Holy Saturday / Easter Vigil","Octave Day of Christmas (1 January)":"Circumcision of the Lord","St John the Apostle":"St John the Evangelist",
"Pentecost Monday":"Monday of the Holy Spirit","Second day of Christmas (St Stephen's Day)":"St Stephen","Christmas / Epiphany (combined Armenian Theophany)":"Epiphany"}
SKIP=re.compile(r"^(Proper |Indult |III class|Commemorations|Lesser Festivals|Obligatory mem|Optional mem|Various Occ|Denominational|Patronal)")
FAM_N={"Catholic":1390,"Eastern Orthodox":220,"Oriental Orthodox":60,"Church of the East":0.4,"Anglican":85,"Lutheran":75,"Methodist":80,"Reformed":75,"Baptist":100,"Restorationist":50,"Moravian":1,"Adventist":22,"Quaker":0.4,"Local Churches":1}
canon=lambda c: ALIAS.get(c,c)
L=[]
for f in sorted(glob.glob('feasts/[a-z]*.json')):
    d=json.load(open(f)); tiers=[]
    for t in sorted(d['tiers'],key=lambda t:t['rank']):
        fs=[canon(x['canonical']) for x in t['feasts'] if not SKIP.match(x['canonical'])]
        fs=list(dict.fromkeys(fs))
        if not fs: continue
        if t.get('ordered_within'): tiers+= [[x] for x in fs]
        else: tiers.append(fs)
    L.append(dict(slug=d['slug'],fam=d['family'],binding=d['binding'],tiers=tiers,rej=[canon(x) for x in d.get('rejected',[])],den=d['denomination'],auth=d['authority']))
# universe = feasts that some list actually ranks
cnt=collections.Counter(); famcnt=collections.defaultdict(set)
for l in L:
    for t in l['tiers']:
        for x in t: cnt[x]+=1; famcnt[x].add(l['fam'])
core=[x for x in cnt if len(famcnt[x])>=3]
# rejected → bottom tier; "ALL other" expands to the core feasts not kept
for l in L:
    kept={x for t in l['tiers'] for x in t}; rej=[]
    for r in l['rej']:
        if r.upper().startswith('ALL') or 'other' in r.lower(): rej+= [x for x in core if x not in kept]
        elif r in cnt: rej.append(r)
    rej=[x for x in dict.fromkeys(rej) if x not in kept]
    l['pos']={x:i for i,t in enumerate(l['tiers']) for x in t}
    if rej and l['tiers']:
        for x in rej: l['pos'][x]=len(l['tiers'])
    l['nrej']=len(rej)
items=sorted(core); ix={x:i for i,x in enumerate(items)}; n=len(items)
def votes(l):
    out={}
    for a,b in itertools.combinations([x for x in l['pos'] if x in ix],2):
        if l['pos'][a]!=l['pos'][b]:
            hi,lo=(a,b) if l['pos'][a]<l['pos'][b] else (b,a); out[(hi,lo)]=1
    return out
def centrality(share):  # share[i,j] = share of i over j (nan if never compared)
    W=np.nan_to_num(share.T.copy()); np.fill_diagonal(W,0)  # flow loser→winner: W[j,i]=share of i over j
    out=W.sum(1); c=out.max()*1.05; p=np.full(n,1/n)
    for _ in range(200000):
        q=p*(1-out/c)+W.T@p/c
        if np.max(np.abs(q-p)/np.maximum(p,1e-300))<1e-10: break
        p=q
    return q/q.sum()
def merged(weight):
    fams=collections.defaultdict(list)
    for l in L: fams[l['fam']].append(l)
    num=np.zeros((n,n)); den=np.zeros((n,n))
    for fam,ls in fams.items():
        s=np.zeros((n,n)); c=np.zeros((n,n))
        for l in ls:
            for (hi,lo) in votes(l):
                i,j=ix[hi],ix[lo]; s[i,j]+=2/3; s[j,i]+=1/3; c[i,j]+=1; c[j,i]+=1
        m=c>0; w=weight(fam)
        num[m]+=w*s[m]/c[m]; den[m]+=w
    share=np.where(den>0,num/np.maximum(den,1e-12),np.nan)
    return centrality(share),share
def agree(l,rank):  # share of the list's ordered pairs that the ranking orders the same way
    v=votes(l); 
    if not v: return None,0
    return np.mean([rank[ix[hi]]<rank[ix[lo]] for hi,lo in v]),len(v)
print(f"{len(L)} lists; {len(cnt)} distinct feasts; {n} ranked by at least three church families\n")
print("LISTS"); 
for l in L: print(f"  {l['slug']:32} {l['fam']:18} {l['binding']:9} tiers={len(l['tiers'])} feasts={sum(map(len,l['tiers']))} rejected={l['nrej']} pairs={len(votes(l))}  | {l['auth'].get('document','')[:70]} ({l['auth'].get('year')})")
res={}
for name,w in (("one family one vote",lambda f:1.0),("weighted by adherents (millions, rough)",lambda f:FAM_N.get(f,1.0))):
    p,share=merged(w); o=np.argsort(-p); rank=np.empty(n); rank[o]=np.arange(n); res[name]=rank
    print(f"\n=== MERGED RANKING — {name}")
    for k,i in enumerate(o): print(f"  {k+1:3}. {items[i]:42} score {p[i]*n:6.2f}  in {cnt[items[i]]} lists / {len(famcnt[items[i]])} families")
    print("  agreement of each list with this merged ranking (share of its ordered pairs kept):")
    for a,k,l in sorted(((*agree(l,rank),l['slug']) for l in L if agree(l,rank)[0] is not None),reverse=True): print(f"     {l:32} {a:.3f}  ({k} pairs)")
json.dump(dict(items=items,ranks={k:v.tolist() for k,v in res.items()},lists=[dict(slug=l['slug'],fam=l['fam'],pos={x:p for x,p in l['pos'].items() if x in ix}) for l in L]),open('feasts/_merged.json','w'),indent=1)
# family × family agreement
print("\n=== how often two lists order a shared pair the same way (lists with ≥30 pairs)")
big=[l for l in L if len(votes(l))>=30]
print(" "*30+"".join(f"{l['slug'][:9]:>10}" for l in big))
for a in big:
    va=votes(a); row=[]
    for b in big:
        vb=votes(b); same=sum(1 for k in va if k in vb); opp=sum(1 for (h,l_) in va if (l_,h) in vb)
        row.append(f"{same/(same+opp):10.2f}" if same+opp>=10 else f"{'·':>10}")
    print(f"{a['slug']:30}"+"".join(row))
