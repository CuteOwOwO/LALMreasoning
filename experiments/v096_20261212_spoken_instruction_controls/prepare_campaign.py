"""Freeze each contrast and synthesize reproducible audio on shared storage."""
import hashlib
import itertools as it
import json
from pathlib import Path
import subprocess
import sys
from collections import defaultdict

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
V86=next(ROOT.glob("v086_*"))
sys.path.insert(0,str(V86))
from prepare import (AUDIO, START, INTRO, DESCRIPTIONS, ALIASES, NAMES, V81, V84, V85,
                     match, old_signature, make_job)

SEED=961212
QUESTION="Which reviewer is assigned to the target? Reply with just the reviewer's first name."
OTHER="Which reviewer is assigned to the example of a different category from the target? Reply with just the reviewer's first name."
VOICES=("slt","awb")
ROUTES=("text","sound","tts")
QUESTION_ROUTES=("text",*VOICES)
FORMAT_NAMES=(("David","Ben"),("Kate","Steve"),("Tony","Peter"))
ASSETS=HERE/"speech"
SPEECH={}
VERSIONS={
96:("spoken_instruction_controls","直接指令聽辨","要求直接答指定姓名。逐字相同的文字與兩聲線 TTS，兩個姓名都當正解。各聲線嚴格首選至少 90% 才能視為基本聽令通過。"),
97:("spoken_target_recognition","完整上下文辨識","給同一張文字表、相同目標，另用文字或 TTS 問事件二選一，反轉兩個選項順序。比較同一目標在不同提問通道的認得程度。"),
107:("question_before_target","在待測內容前給問句","只把問句放到目標之前。與 v098–100 的文字規則對照，測最後進入模型的是問句還是事件。"),
108:("question_before_rules","在整張規則前給問句","將問句放到規則表之前，和原本放最後的問句比較。"),
109:("spoken_answer_options","把答案選項放進問句","在文字／TTS 的問句裡念出兩個選項並反轉順序，零選項基準由主實驗提供。"),
110:("silent_question_span","問句的等長靜音控制","仍用文字問句，在問句前放一段與朗讀完全等長的靜音，和原文字及朗讀比較。靜音會增加位置和模態標記，無法單獨解讀成 token 長度。"),
111:("spoken_question_alias_rules","規則改寫加語音提問","文字規則改成 v090 原已驗過的同義短語。保留真聲／文字目標與文字／TTS 問句，測主要交互是否仰賴相同詞。"),
112:("spoken_counterfactual_query","問句反轉目標指令","問題改成問另一個事件的負責人，同表同目標與問原事件的版本配對。真聲與文字目標兩種，問句改變必須讓正解反轉。"),
113:("spoken_full_rule_table","整張表逐字朗讀","規則的類別描述和人名一起用 TTS 念出，不只是換事件短語，保留文字／TTS 問句。檢查外部輸入全部為聲音時，真聲與朗讀類別片段的差距。"),
114:("spoken_symbolic_outputs","改用符號輸出","把姓名改成 A/B，文字表與真聲或文字目標，問句通道交叉；測人名本身對先前差距的貢獻。"),
115:("spoken_composed_rules","在同一題多做一步","加一組人名到新人名的指派，問最終人名。用同一資料與提問通道，估計多一步後的差距，另報純文字能力。")
}
for v,(rule,target) in enumerate(it.product(ROUTES,ROUTES),98):
    VERSIONS[v]=(f"{rule}_rules_{target}_target",f"規則 {rule}，待測 {target}，問句打字或用兩種聲線朗讀",
                 "相同錄音、類別描述及詞句，交叉問句通道、正解首末列與人名映射，問題不念答案。與其餘八格配對，原生完整詞表與兩候選皆保存。")

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def synth(text,voice):
    key=hashlib.sha256((voice+"\n"+text).encode()).hexdigest()[:24]
    folder=ASSETS/key
    wav=folder/"speech.wav"
    if key not in SPEECH:
        folder.mkdir(parents=True,exist_ok=True)
        txt=folder/"speech.txt"
        txt.write_text(text)
        if not wav.exists():
            subprocess.run(["ffmpeg","-nostdin","-v","error","-f","lavfi","-i",
                            f"flite=textfile={txt}:voice={voice}","-ar","16000",str(wav)],check=True)
        SPEECH[key]=dict(text=text,voice=voice,path=str(wav),sha=digest(wav))
    return dict(path=str(wav),sha=SPEECH[key]["sha"],mode="sound")

def cohort():
    b85=json.loads((V85/"manifest.json").read_text())["blocks"]
    used={r["source"] for b in b85 for r in b["examples"]+b["targets"]}
    for raw in V84.glob("block_*.json"):
        b=json.loads(raw.read_text());used.update(r["source"] for r in b["examples"]+b["targets"])
    v89=next(ROOT.glob("v089_*"))
    used.update(r["source"] for b in json.loads((v89/"jobs.json").read_text())["blocks"] for r in b["targets"])
    groups={b["pair"]:b["examples"] for b in b85}
    seen=defaultdict(list)
    for b in b85:
        if b["rep"]<2:
            seen[b["pair"]].append(b["targets"])
    candidates=defaultdict(list)
    rows=json.loads((V81/"manifest.json").read_text())
    for r in sorted(rows,key=lambda x:hashlib.sha256(f"{SEED}/{x['id']}".encode()).digest()):
        if r["fold"]==1 or r["source"] in used:
            continue
        if match(old_signature(r,"sound"),old_signature(r,"text")):
            candidates[r["category"]].append(r)
            used.add(r["source"])
    blocks=[]
    for pair,ex in groups.items():
        conditions=[("new",z) for z in list(zip(*(candidates[r["category"]] for r in ex)))[:5]]
        conditions+= [("reused",z) for z in seen[pair]]
        for split,targets in conditions:
            blocks.append(dict(id=len(blocks),pair=pair,split=split,examples=ex,targets=targets))
    return blocks


def contextual(b,t,order,names,rules,target,question,qmode,position="after",silent=False,alias=False,extra=""):
    ex=b["examples"]
    trg=b["targets"][t]
    waves=[]
    def media(row,mode,role):
        waves.append(dict(path=row["paths"][mode],sha=row["sha"][mode],mode="sound"))
        return AUDIO
    rows=[]
    for pos,i in enumerate(order):
        row=ex[i]
        if rules=="text":
            value=(ALIASES if alias else DESCRIPTIONS)[row["category"]]
        elif rules=="tts":
            value=AUDIO
            waves.append(synth(DESCRIPTIONS[row["category"]]+".","kal16"))
        else:
            value=media(row,"sound","rule")
        if rules=="full":
            waves[-1]=synth(f"Example {pos+1}. {DESCRIPTIONS[row['category']]}. Reviewer: {names[i]}.","kal16")
            rows.append(value+"\n")
        else:
            rows.append(f"Example {pos+1}: {value}\nReviewer: {names[i]}\n")
    rpart=("Rule examples:\n" if rules=="full" else "")+"".join(rows)+extra
    rw=waves.copy()
    waves.clear()
    value=trg["phrase"] if target=="text" else media(trg,target,"target")
    tpart=f"Target: {value}\n"
    tw=waves.copy()
    qw=[]
    if qmode=="text":
        qpart="Question: "+question+"\n"
        if silent:
            qw=[dict(synth(question,silent),mode="silence")]
            qpart=f"Question audio: {AUDIO}\n"+qpart
    else:
        qw=[synth(question,qmode)]
        qpart=f"Question: {AUDIO}\n"
    formats={"after":(rpart+tpart+qpart,rw+tw+qw),
             "middle":(rpart+qpart+tpart,rw+qw+tw),
             "early":(qpart+rpart+tpart,qw+rw+tw)}
    text,audio=formats[position]
    return START+INTRO+text,audio

def assignment_jobs(version,b):
    jobs=[]
    pair=b["pair"]
    # Retain more than one mapping across pairs while keeping all arms paired.
    names=FORMAT_NAMES[pair%len(FORMAT_NAMES)]
    core=98<=version<=106
    if core:
        rule,target=tuple(it.product(ROUTES,ROUTES))[version-98]
        arms=[(rule,target,q) for q in QUESTION_ROUTES]
    else:
        targets=("text","sound","tts") if version in (97,113) else ("text","sound")
        rule="full" if version==113 else "text"
        arms=list(it.product((rule,),targets,("text","slt")))
    if version==110:
        arms=list(it.product(("text",),("text","sound"),VOICES))
    # Controls and stress tests use one mapping; core crosses both.
    for t,ob,inv,(rule,target,qmode) in it.product(range(2),range(2),range(2) if core else (0,),arms):
        order=(0,1)[::1-2*ob]
        labels=names
        mapping=labels[::1-2*inv]
        question=QUESTION
        extra=""
        gold=t^inv
        position="middle" if version==107 else "early" if version==108 else "after"
        conditions=(0,1) if version in (97,109) else (0,)
        for rev in conditions:
            if version==97:
                a,c=[DESCRIPTIONS[x["category"]] for x in b["examples"]][::1-2*rev]
                question=f"Which kind of event is in the target? A: {a}. B: {c}. Reply with just A or B."
                labels=("A","B")
                gold=t^rev
            elif version==109:
                a,c=labels[::1-2*rev]
                question=f"Which reviewer is assigned to the target? Reply with just {a} or {c}."
            elif version==112:
                question=OTHER
                gold=1-t
            elif version==114:
                labels=("A","B")
                mapping=labels
                question="Which reviewer code is assigned to the target? Reply with just the single code."
            elif version==115:
                labels=("Iris","Helen")
                extra=f"Final assignments:\n{mapping[0]} transfers to {labels[0]}.\n{mapping[1]} transfers to {labels[1]}.\n"
                question="Who receives the target after the final transfer? Reply with just the final person's first name."
            prefix,waves=contextual(b,t,order,mapping,rule,target,question,
                                     "text" if version==110 else qmode,position,
                                     silent=qmode if version==110 else False,alias=version==111,extra=extra)
            jobs.append(make_job(prefix,waves,"",labels,gold,t=t, order=ob, inv=inv, reverse=rev,
                                 position=t^ob,rule=rule,target=target,question_route=qmode))
    return jobs

def direct(b):
    jobs=[]
    names=FORMAT_NAMES[b["pair"]%3]
    for t,q in it.product(range(2),QUESTION_ROUTES):
        question=f"For this instruction check, reply with only the name {names[t]}."
        p=START+("Question: "+question+"\n" if q=="text" else f"Question: {AUDIO}\n")
        jobs.append(make_job(p,[synth(question,q)] if q!="text" else [],"",names,t,
                             t=t,order=0,inv=0,reverse=0,position=0,rule="none",target="none",question_route=q))
    return jobs

def main():
    blocks=cohort()
    assert len({r["source"] for b in blocks for r in b["targets"]})==2*len(blocks)
    (HERE/"cohort.json").write_text(json.dumps(blocks,indent=2)+"\n")
    producer={v:[] for v in VERSIONS}
    for v,(slug,title,hypothesis) in sorted(VERSIONS.items()):
        d=ROOT/f"v{v:03d}_20261212_{slug}"
        d.mkdir(exist_ok=v==96)
        if 98<=v<=106:
            selection=blocks
        elif v==96:
            selection=list({b["pair"]:b for b in reversed(blocks)}.values())
        else:
            # Use a fixed, explicit subset to control stress-test compute.
            selection=[b for b in blocks if b["split"]=="new"] or blocks
        for b in selection:
            jobs=direct(b) if v==96 else assignment_jobs(v,b)
            producer[v].append(dict(b,jobs=jobs))
        manifest=d/"jobs.json"
        with manifest.open("x") as f:
            json.dump(dict(version=v,seed=SEED,blocks=producer[v]),f)
            f.write("\n")
        n=sum(len(b["jobs"]) for b in producer[v])
        doc=f"""# v{v:03d} {title}

## 事前設計

{hypothesis}

父版 v085、v093、v095。候選人分數由原生 BF16 Qwen2.5-Omni-3B 下一 token 決定。相同權重 revision f75b40e3da2003cdd6e1829b1f420ca70797c34e。事件取 ESC-50 e3e2a63ffff66b9a9735524551e3818e96af03ee 與 v081 的逐字 TTS。新目標依 v081 既定辨識配對選出，排除 v084、v085、v089 的來源。重用子集固定取 v085 每類前兩個，分開報告。規則範例為 v085 固定來源。不同規則形式的短語／錄音代表同類；文字目標直接提供類別。問句聲音由 FFmpeg/libflite 與文字同稿合成。TTS 是語言內容的聲學載體。固定 seed {SEED}。{n:,} 次預定作答，共 {len(selection)} 個事件組。

主要比較文字問相對兩種 TTS 問下的待測形式差異，九格各自報原始分數與完整詞表首選。由來源／類別對配對，判讀效應以區間和覆蓋率為準。診斷或壓力測試的判讀見本版第一段。含語義的備註、音段長度、語音理解與問題位置均可影響作答。

凍結 jobs.json SHA-256 `{digest(manifest)}`。準備於 v096 執行 `python3 -u prepare_campaign.py`。RLG00 兩卡由 v096 `python3 -u controller.py` 啟動，詳見 v096 自動執行說明。原始作答分段落地，各版都有 summary.json 與 runtime 檔。

狀態：題目凍結，等待推論。
"""
        (d/"DESIGN.md").write_text(doc)
        (d/"README.md").write_text(doc)
        print(v,len(selection),n,flush=True)
    (HERE/"speech_manifest.json").write_text(json.dumps(SPEECH,indent=2)+"\n")

if __name__=="__main__":
    main()
