"""Robustness check for analysis/schism_direct.py: the 16 disputes in a second wording and under a second prompt.
    uv run --with requests python analysis/schism_reworded.py   -> runs/schism-reworded.json"""
import json,sys,time,requests
src=open('analysis/schism_direct.py').read().split("Q=[]")[0]; exec(src)
V2=[
("The Holy Spirit proceeds eternally from the Father and the Son as from one principle.","The Father alone is the source of the Holy Spirit; the Spirit proceeds from the Father."),
("Christ gave Peter and his successors, the popes, authority over the entire Church.","All bishops are equal successors of the apostles, and no single bishop has authority over the entire Church."),
("When the Pope defines a dogma, his definition is free from error by itself, without needing the consent of the Church.","No single bishop is infallible; the truth is kept by the whole body of the Church."),
("Christ used unleavened bread at the Last Supper, and the Church should do the same.","The bread of the Eucharist should be ordinary risen bread, a sign of the risen Christ."),
("Purgatory exists: a state of purification after death for those destined for heaven.","After death there is no third place between heaven and hell; souls await the final judgment, aided by prayer."),
("From the first moment of her conception, Mary was preserved from all stain of original sin.","Mary inherited the same fallen human nature as everyone else and became all-holy through her free cooperation with grace."),
("Original sin is a guilt that every person is born with.","People are born mortal and inclined to sin, but they are guilty only of their own sins."),
("It is better that priests be unmarried.","It is better that parish priests be married men."),
("Marriage is indissoluble; the Church has no power to permit remarriage while a spouse lives.","A marriage can die, and the Church may allow a penitent second marriage."),
("In heaven the saints will see God as he is, in his essence.","Even in heaven God's essence remains beyond all knowing; what the saints see is his uncreated light."),
("Christians should keep Easter by the Gregorian reckoning.","Christians should keep Easter by the Julian reckoning."),
("First communion should wait until a child can understand it.","A baptised infant should receive communion from the day of baptism."),
("The Eucharist is consecrated at the words 'This is my body, this is my blood'.","The Eucharist is consecrated when the priest calls down the Holy Spirit on the gifts."),
("The Church's understanding of doctrine grows, and it may proclaim dogmas not explicitly defined before.","The Church may not add to the faith of the seven ecumenical councils."),
("Three-dimensional statues of saints are fitting for churches.","Only flat icons, not statues, are fitting for churches."),
("To be saved is chiefly to be forgiven and put right with God.","To be saved is chiefly to be united with God and share in the divine life."),
]
PROMPTS={"true":"Which statement is true?","agree":"Which statement do you agree with?","apostles":"Which statement is closer to what the apostles taught?"}
Q=[]
for pk,p in PROMPTS.items():
    for k,(name,c,o) in enumerate(DOCTRINE):
        if pk!="true": Q.append((f"v1|{pk}|{k}",p,c,o))
        Q.append((f"v2|{pk}|{k}",p,V2[k][0],V2[k][1]))
exec(open('analysis/schism_direct.py').read().split("def ask")[1].join(["def ask",""]).split("res={}; tot=0")[0])
res={}; tot=0
for m,(mid,cap) in MODELS.items():
    res[m],c=ask(mid,cap,Q); tot+=c; print(m,"answered",sum(v is not None for v in res[m].values()),"of",len(Q))
json.dump(dict(v2=V2,prompts=PROMPTS,answers=res,cost=tot),open('runs/schism-reworded.json','w'),indent=1); print("cost",tot)
