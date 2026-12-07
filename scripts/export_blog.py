"""Export the denomination experiment (viewer, runs, feast and verse data) as static files.
    uv run --with numpy python scripts/export_blog.py <blog>/static/sortbooks
"""
import json, sys, os, shutil, glob, itertools, numpy as np
out=sys.argv[1]; os.makedirs(out+'/runs',exist_ok=True)
models=['gemini','openai','jev','microsoft','liquid','perplexity']
tags=['own','catholic','orthodox','anglican','lutheran','presbyterian','baptist','methodist','pentecostal']
# --- viewer
shutil.copytree('web/pkg',out+'/pkg',dirs_exist_ok=True)
for f in ('.gitignore','package.json'):
    if os.path.exists(f'{out}/pkg/{f}'): os.remove(f'{out}/pkg/{f}')
h=open('web/index.html').read()
a="  const meta = await (await fetch(`runs/${name}/meta.json`)).json();\n"
assert a in h and "fetch('api/runs')" in h
h=h.replace(a,a+"  if (meta.items_url) Object.assign(meta, await (await fetch(meta.items_url)).json());\n").replace("fetch('api/runs')","fetch('runs.json')")
open(out+'/viewer.html','w').write(h)
# --- runs
names=[]
nt=json.load(open('runs/nt-own-gemini/meta.json'))
json.dump(dict(items=nt['items'],labels=nt['labels']),open(out+'/nt-items.json','w'),ensure_ascii=False)
for kind,ts in (('feasts',tags),('nt',tags+['atheist'])):
    for t in ts:
        for m in models:
            name=f'{kind}-{t}-{m}'; src=f'runs/{name}'
            if not os.path.exists(src+'/votes.bin'): continue
            os.makedirs(f'{out}/runs/{name}',exist_ok=True); shutil.copy(src+'/votes.bin',f'{out}/runs/{name}/votes.bin')
            meta=json.load(open(src+'/meta.json')); meta['book']='New Testament (KJV)' if kind=='nt' else 'feasts'
            if kind=='nt': meta.pop('items'); meta.pop('labels'); meta.pop('groups',None); meta['items_url']='nt-items.json'
            else: meta['labels']=[]; meta.pop('groups',None)
            json.dump(meta,open(f'{out}/runs/{name}/meta.json','w'),ensure_ascii=False); names.append(name)
json.dump(names,open(out+'/runs.json','w'))
# --- feasts
d=json.load(open('feasts/_merged.json')); items=d['items']; n=len(items); ix={x:i for i,x in enumerate(items)}
dt=np.dtype([('a','<u4'),('b','<u4'),('s','<f4'),('r','<u4')])
def load(t,m):
    V=np.fromfile(f'runs/feasts-{t}-{m}/votes.bin',dtype=dt); S=np.full((n,n),np.nan); S[V['a'],V['b']]=V['s']; S[V['b'],V['a']]=1-V['s']; return S
def order(share):
    W=np.nan_to_num(share.T.copy()); np.fill_diagonal(W,0); o=W.sum(1); c=o.max()*1.05; p=np.full(n,1/n)
    for _ in range(100000):
        q=p*(1-o/c)+W.T@p/c
        if np.max(np.abs(q-p))<1e-13: break
        p=q
    return [int(i) for i in np.argsort(-q)]
S={(t,m):load(t,m) for t in tags for m in models}
import warnings; warnings.simplefilter('ignore')
rank={}
rank['All churches merged (one family, one vote)']=[int(i) for i in np.argsort(d['ranks']['one family one vote'])]
rank['All churches merged (weighted by adherents)']=[int(i) for i in np.argsort(d['ranks']['weighted by adherents (millions, rough)'])]
rank['Models, unhinted (all six pooled)']=order(np.nanmean([S[('own',m)] for m in models],0))
for m in models: rank[f'{m}, unhinted']=order(S[('own',m)])
for t in tags[1:]: rank[f'Models as “{t}” (pooled)']=order(np.nanmean([S[(t,m)] for m in models],0))
lists=[]
for l in d['lists']:
    src=json.load(open(f"feasts/{l['slug']}.json")); a=src['authority']
    if len(l['pos'])<2 or len(set(l['pos'].values()))<2: continue
    lists.append(dict(slug=l['slug'],name=src['denomination'],fam=l['fam'],doc=a.get('document'),year=a.get('year'),url=a.get('url'),binding=src['binding'],pos={str(ix[k]):v for k,v in l['pos'].items()}))
json.dump(dict(items=items,rankings=rank,lists=lists),open(out+'/feasts.json','w'),ensure_ascii=False)
# --- verses
R=np.load('runs/nt-pooled-ranks.npy').astype(int)
json.dump(dict(prompts=['unhinted']+tags[1:]+['atheist'],labels=nt['labels'],text=nt['items'],ranks=R.tolist()),open(out+'/verses.json','w'),ensure_ascii=False,separators=(',',':'))
print(len(names),'runs;',len(lists),'lists;',R.shape)
