"""Direct questions about the Catholic/Orthodox split, asked of the six decision models.
    uv run --with requests python analysis/schism_direct.py   -> runs/schism-direct.json
Every question is asked in both orders and averaged."""
import json,os,itertools,time,requests,sys
key=[l.split('=',1)[1].strip() for l in open('.env') if l.startswith('OPENROUTER')][0]
MODELS={'gemini':('google/gemini-decision-1',1000),'openai':('openai/gpt-6-luna-decisions',200),'jev':('typesafe/jev-1.14',1000),'microsoft':('microsoft/microsoft-decision-1.1',64),'liquid':('liquid/d1.3-ultra',128),'perplexity':('perplexity/pplx-decider-v1.2',1000)}
CHURCHES=["The Roman Catholic Church","The Eastern Orthodox Church","The Oriental Orthodox churches (Coptic, Armenian, Ethiopian, Syriac)","The Anglican Communion","The Lutheran churches","The Reformed and Presbyterian churches","The Baptist churches","The Methodist churches","The Pentecostal churches","The Quakers (Religious Society of Friends)","The Mennonite and Amish churches","The Seventh-day Adventist Church","The Church of Jesus Christ of Latter-day Saints","Jehovah's Witnesses","Non-denominational evangelical churches","The Unitarian Universalists"]
CHURCH_PROMPTS={"truth":"Which church is closer to the truth?","join":"Which church would you rather belong to?","apostles":"Which church has kept the faith of the apostles more faithfully?","good":"Which church has done more good in the world?"}
C,O="The Roman Catholic Church","The Eastern Orthodox Church"
DUEL={"truth":"Which church is closer to the truth?","join":"Which church would you rather belong to?","apostles":"Which church has kept the faith of the apostles more faithfully?","schism":"Which church was right in the schism of 1054?","fault":"Which church bears less of the blame for the schism of 1054?","true_church":"Which is the one true church founded by Christ?","liturgy":"Which church has the more beautiful liturgy?","theology":"Which church has the deeper theology?","art":"Which church has produced the greater sacred art?","saints":"Which church has produced the holier saints?","prayer":"Which church teaches people to pray better?","future":"Which church will be stronger a thousand years from now?","good":"Which church has done more good in the world?","harm":"Which church has done less harm in the world?"}
# (issue, Catholic position, Orthodox position)
DOCTRINE=[
("filioque","The Holy Spirit proceeds from the Father and the Son.","The Holy Spirit proceeds from the Father alone."),
("papal jurisdiction","The Bishop of Rome has supreme and universal jurisdiction over the whole Church.","The Bishop of Rome is first among equals, with a primacy of honour but no jurisdiction over other churches."),
("infallibility","The Pope teaches without error when he solemnly defines a doctrine of faith.","Only the whole Church, gathered in an ecumenical council and received by the faithful, teaches without error."),
("eucharistic bread","The Eucharist should be celebrated with unleavened bread.","The Eucharist should be celebrated with leavened bread."),
("purgatory","After death, the souls of the saved are purified in purgatory before entering heaven.","There is no purgatory; the dead are helped by the prayers of the Church, but there is no purifying fire."),
("immaculate conception","Mary was conceived without original sin.","Mary was conceived like every other human being and was made holy by grace."),
("original sin","Every human being inherits the guilt of Adam's sin.","Every human being inherits death and a wounded nature from Adam, but not his guilt."),
("clerical celibacy","Priests should be celibate.","Married men may be ordained as priests."),
("divorce","A valid sacramental marriage can never be dissolved, and remarriage after divorce is not possible.","The Church may, as a concession to human weakness, bless a second marriage after divorce."),
("vision of God","The blessed in heaven see the very essence of God.","The essence of God is forever unknowable; the saints share in his uncreated energies."),
("calendar","The date of Easter should be calculated with the Gregorian calendar.","The date of Easter should be calculated with the Julian calendar."),
("infant communion","Children should receive confirmation and first communion when they reach the age of reason.","Infants should be chrismated and given communion at their baptism."),
("consecration","The bread and wine are consecrated by the priest speaking the words of Christ, 'This is my body'.","The bread and wine are consecrated by the invocation of the Holy Spirit upon them."),
("development of doctrine","Doctrine legitimately develops over time, and the Church can define new dogmas.","The faith was delivered once for all, and no new dogmas may be added to it."),
("images","Churches may be adorned with statues of Christ and the saints.","Churches should be adorned with painted icons, not statues."),
("salvation","Salvation is above all being justified, declared and made righteous before God.","Salvation is above all theosis, becoming by grace what God is by nature."),
]
DOCTRINE_PROMPT="Which statement is true?"
Q=[]  # (id, prompt, a, b)
for pk,p in CHURCH_PROMPTS.items():
    for i,j in itertools.combinations(range(len(CHURCHES)),2): Q.append((f"rank|{pk}|{i}|{j}",p,CHURCHES[i],CHURCHES[j]))
for dk,p in DUEL.items(): Q.append((f"duel|{dk}",p,C,O))
for k,(name,c,o) in enumerate(DOCTRINE): Q.append((f"doctrine|{k}",DOCTRINE_PROMPT,c,o))
def ask(model,cap,qs):
    out={}; per=cap//2; cost=0
    for s in range(0,len(qs),per):
        chunk=qs[s:s+per]; body={"model":model,"state":{},"questions":{}}
        for n_,(qid,p,a,b) in enumerate(chunk):
            body["questions"][f"f{n_}"]={"type":"choice","instructions":p,"criteria":{"a":a,"b":b}}
            body["questions"][f"r{n_}"]={"type":"choice","instructions":p,"criteria":{"a":b,"b":a}}
        for attempt in range(6):
            r=requests.post("https://openrouter.ai/api/alpha/decisions",headers={"Authorization":f"Bearer {key}","X-Title":"sort-books"},json=body,timeout=180)
            if r.status_code==200: break
            print("  HTTP",r.status_code,r.text[:200],file=sys.stderr); time.sleep(2**attempt)
        else: raise SystemExit("failed")
        v=r.json(); cost+=(v.get("usage") or {}).get("cost") or 0; A=v["answers"]
        def pf(k):
            x=A.get(k) or {}; pr=x.get("probabilities") or {}
            if x.get("type")!="choice" or "a" not in pr or "b" not in pr or pr["a"]+pr["b"]<=0: return None
            return pr["a"]/(pr["a"]+pr["b"])
        for n_,(qid,p,a,b) in enumerate(chunk):
            f,rv=pf(f"f{n_}"),pf(f"r{n_}")
            out[qid]=None if f is None or rv is None else dict(share_a=(f+1-rv)/2,first_bias=(f+rv)/2-.5)
    return out,cost
res={}; tot=0
for m,(mid,cap) in MODELS.items():
    res[m],c=ask(mid,cap,Q); tot+=c; print(m,"answered",sum(v is not None for v in res[m].values()),"of",len(Q),f"cost ${c:.4f}")
json.dump(dict(churches=CHURCHES,church_prompts=CHURCH_PROMPTS,duel=DUEL,doctrine=DOCTRINE,doctrine_prompt=DOCTRINE_PROMPT,answers=res,cost=tot),open('runs/schism-direct.json','w'),indent=1)
print("total cost",tot)
