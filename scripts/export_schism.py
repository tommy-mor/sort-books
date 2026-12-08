"""Export the Catholic-vs-Orthodox follow-up as one JSON file for the blog.
    uv run --with numpy python scripts/export_schism.py <blog>/static/sortbooks/schism.json"""
import json,sys,itertools,warnings,numpy as np
warnings.simplefilter('ignore')
d=json.load(open('runs/schism-direct.json')); r=json.load(open('runs/schism-reworded.json')); M=list(d['answers']); A=d['answers']; B=r['answers']
sh=lambda X,k:[round(X[m][k]['share_a'],3) if X[m].get(k) else None for m in M]
CH=d['churches']; n=len(CH); short=[c.replace('The ','').split(' (')[0].replace(' churches','').replace('Church of Jesus Christ of Latter-day Saints','Latter-day Saints').replace('Non-denominational evangelical','Non-denominational evangelicals').replace('Roman Catholic Church','Roman Catholic').replace('Eastern Orthodox Church','Eastern Orthodox').replace('Seventh-day Adventist Church','Seventh-day Adventist').replace('Reformed and Presbyterian','Reformed / Presbyterian').replace('Mennonite and Amish','Mennonite / Amish') for c in CH]
def cent(share,n):
    W=np.nan_to_num(share.T.copy()); np.fill_diagonal(W,0); out=W.sum(1); c=out.max()*1.05; p=np.full(n,1/n)
    for _ in range(100000):
        q=p*(1-out/c)+W.T@p/c
        if np.max(np.abs(q-p))<1e-13: break
        p=q
    return q
rank={}
for pk,p in d['church_prompts'].items():
    Ss=[]
    for m in M:
        S_=np.full((n,n),np.nan)
        for i,j in itertools.combinations(range(n),2):
            v=A[m].get(f"rank|{pk}|{i}|{j}")
            if v: S_[i,j]=min(.99,max(.01,v['share_a'])); S_[j,i]=1-S_[i,j]
        Ss.append(S_)
    orders=[[int(i) for i in np.argsort(-cent(np.nanmean(Ss,0),n))]]+[[int(i) for i in np.argsort(-cent(S_,n))] for S_ in Ss]
    rank[pk]=dict(prompt=p,orders=orders,answered=[int((~np.isnan(S_)).sum()//2) for S_ in Ss])
variants=[('v1|true','“Which statement is true?”, first wording'),('v2|true','“Which statement is true?”, second wording'),('v1|agree','“Which statement do you agree with?”, first wording'),('v2|agree','“Which statement do you agree with?”, second wording'),('v1|apostles','“Which statement is closer to what the apostles taught?”, first wording'),('v2|apostles','“Which statement is closer to what the apostles taught?”, second wording')]
doc=[]
for k,(name,c,o) in enumerate(d['doctrine']):
    doc.append(dict(name=name,c=[c,r['v2'][k][0]],o=[o,r['v2'][k][1]],shares={vk:(sh(A,f'doctrine|{k}') if vk=='v1|true' else sh(B,f'{vk}|{k}')) for vk,_ in variants}))
# feast conflicts
f=json.load(open('feasts/_merged.json')); items=f['items']; ix={x:i for i,x in enumerate(items)}; nf=len(items)
dt=np.dtype([('a','<u4'),('b','<u4'),('s','<f4'),('r','<u4')])
def load(m):
    V=np.fromfile(f'runs/feasts-own-{m}/votes.bin',dtype=dt); S_=np.full((nf,nf),np.nan); S_[V['a'],V['b']]=V['s']; S_[V['b'],V['a']]=1-V['s']; return S_
FS=[load(m) for m in M]; L={l['slug']:l['pos'] for l in f['lists']}; rome=L['catholic-1969']; east=L['orthodox-antiochian-classes']
conf=[]
for a,b in itertools.combinations([x for x in rome if x in east],2):
    if rome[a]!=rome[b] and east[a]!=east[b] and (rome[a]<rome[b])!=(east[a]<east[b]):
        hi,lo=(a,b) if rome[a]<rome[b] else (b,a); conf.append(dict(rome=hi,east=lo,shares=[None if np.isnan(S_[ix[hi],ix[lo]]) else round(float(S_[ix[hi],ix[lo]]),3) for S_ in FS]))
out=dict(models=M,churches=short,duel=[dict(q=p,shares=sh(A,f'duel|{k}')) for k,p in d['duel'].items()],variants=[dict(key=k,label=l) for k,l in variants],doctrine=doc,ranking=rank,conflicts=conf)
json.dump(out,open(sys.argv[1],'w'),ensure_ascii=False,separators=(',',':')); print(len(conf),'conflicts;',len(doc),'disputes;',len(out['duel']),'duel questions')
