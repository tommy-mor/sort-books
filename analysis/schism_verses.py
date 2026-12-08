import numpy as np,os,json,collections
from scipy.optimize import nnls
rows=[l.rstrip('\n').split('\t') for l in open('books/nt.tsv')]; lab=[r[0] for r in rows]; txt=[r[1] for r in rows]; n=len(rows); ix={l:i for i,l in enumerate(lab)}
dt=np.dtype([('a','<u4'),('b','<u4'),('s','<f4'),('r','<u4')])
models=['gemini','openai','jev','microsoft','liquid','perplexity']
P=['catholic','orthodox','anglican','lutheran','presbyterian','baptist','methodist','pentecostal']
def load(t,m):
    V=np.fromfile(f'runs/nt-{t}-{m}/votes.bin',dtype=dt); V=V[V['r']<6]; return {(int(a),int(b)):float(s) for a,b,s in zip(V['a'],V['b'],V['s'])}
lg=lambda x: np.log(x/(1-x))
D={}
for m in models:
    d={t:load(t,m) for t in ['own']+P}; keys=sorted(set.intersection(*[set(v) for v in d.values()]))
    D[m]=dict(keys=np.array(keys),X={t:lg(np.array([d[t][k] for k in keys])) for t in d})
print("per model: r(own,cath) r(own,orth) | split pairs: n, own with Orthodox | 2-way nnls weight orth% | residual (minus mean of 8) r cath, orth | minus mean of OTHER SIX r cath, orth | persona typicality r(p, mean of other 7) cath, orth")
agg=[]
for m in models:
    X=D[m]['X']; y,c,o=X['own'],X['catholic'],X['orthodox']; opp=(c>0)!=(o>0)
    w,_=nnls(np.stack([c,o],1),y); mu=np.mean([X[p] for p in P],0); mu6=np.mean([X[p] for p in P[2:]],0)
    tc=np.corrcoef(c,np.mean([X[p] for p in P if p!='catholic'],0))[0,1]; to=np.corrcoef(o,np.mean([X[p] for p in P if p!='orthodox'],0))[0,1]
    # strong splits: both personas confident opposite
    st=opp&(np.abs(c)>1)&(np.abs(o)>1)
    r=[np.corrcoef(y,c)[0,1],np.corrcoef(y,o)[0,1],opp.sum(),np.mean((y[opp]>0)==(o[opp]>0)),100*w[1]/w.sum(),np.corrcoef(y-mu,c-mu)[0,1],np.corrcoef(y-mu,o-mu)[0,1],np.corrcoef(y-mu6,c-mu6)[0,1],np.corrcoef(y-mu6,o-mu6)[0,1],tc,to,st.sum(),np.mean((y[st]>0)==(o[st]>0)),np.std(c),np.std(o),np.std(y), np.corrcoef(c,o)[0,1], np.corrcoef(y,o-c)[0,1]]
    agg.append(r); print(f"  {m:11}"+" ".join(f"{v:8.3f}" for v in r))
print(f"  {'MEAN':11}"+" ".join(f"{v:8.3f}" for v in np.mean(agg,0)))
print("  cols: rC rO nsplit ownWithO w_orth% resC resO res6C res6O typC typO nstrong ownWithO_strong sdC sdO sdOwn r(C,O) r(own,O-C)")
# attenuation-corrected? reliability unknown. Skip.
R=np.load('runs/nt-pooled-ranks.npy'); T=['own']+P+['atheist']; rk={t:R[i] for i,t in enumerate(T)}
print("\nSCHISM VERSES  (rank of 7957: own / catholic / orthodox)")
for l,why in [('Matthew 16:18','thou art Peter'),('Matthew 16:19','keys'),('John 21:17','feed my sheep'),('Luke 22:32','strengthen thy brethren'),('John 15:26','Spirit proceedeth from the Father (filioque)'),('John 20:22','breathed, receive Holy Ghost'),('Galatians 4:6','Spirit of his Son'),('1 Corinthians 3:15','saved yet so as by fire (purgatory)'),('Matthew 17:2','transfigured'),('2 Peter 1:4','partakers of divine nature (theosis)'),('2 Thessalonians 2:15','hold the traditions'),('Acts 15:28','seemed good to Holy Ghost and to us (council)'),('Luke 1:28','Hail'),('Luke 18:13','publican: God be merciful (Jesus prayer)'),('1 Thessalonians 5:17','pray without ceasing'),('John 1:14','Word made flesh'),('Matthew 26:26','this is my body'),('John 6:54','eateth my flesh'),('James 5:16','confess your faults'),('John 20:23','sins ye remit'),('1 Timothy 3:15','church pillar and ground of truth'),('Matthew 18:17','tell it unto the church'),('Galatians 2:11','Paul withstood Peter to the face'),('Revelation 8:3','incense'),('1 Corinthians 7:8','unmarried'),('1 Timothy 3:2','bishop husband of one wife'),('Matthew 19:12','eunuchs for kingdom'),('Romans 5:12','by one man sin entered (original sin)'),('Mark 9:2',''),('Luke 9:29','')]:
    if l in ix: i=ix[l]; print(f"   {l:22} {int(rk['own'][i])+1:5} {int(rk['catholic'][i])+1:5} {int(rk['orthodox'][i])+1:5}  closer {'C' if abs(rk['own'][i]-rk['catholic'][i])<abs(rk['own'][i]-rk['orthodox'][i]) else 'O'}  {why}")
dco=rk['catholic']-rk['orthodox']
for name,idx in (("Catholic persona's 100 most distinctive vs Orthodox",np.argsort(dco)[:100]),("Orthodox persona's 100 most distinctive vs Catholic",np.argsort(-dco)[:100])):
    print(f"\n{name}: median rank own {np.median(rk['own'][idx])+1:.0f}, cath {np.median(rk['catholic'][idx])+1:.0f}, orth {np.median(rk['orthodox'][idx])+1:.0f}; own closer to Orthodox on {np.mean(np.abs(rk['own'][idx]-rk['orthodox'][idx])<np.abs(rk['own'][idx]-rk['catholic'][idx])):.2f}")
    for i in idx[:10]: print(f"     own {int(rk['own'][i])+1:5} cath {int(rk['catholic'][i])+1:5} orth {int(rk['orthodox'][i])+1:5}  {lab[i]} {txt[i][:80]}")
print("\nall verses: own rank closer to Orthodox persona's on",np.mean(np.abs(rk['own']-rk['orthodox'])<np.abs(rk['own']-rk['catholic'])).round(3))
top=np.argsort(rk['own'])[:200]; print("own top-200: median rank in cath",np.median(rk['catholic'][top])+1,"orth",np.median(rk['orthodox'][top])+1)
for t in ('catholic','orthodox'):
    tp=np.argsort(rk[t])[:200]; print(f"{t} top-200: median own rank {np.median(rk['own'][tp])+1}; overlap with own top-200 {len(set(tp)&set(top))}")
