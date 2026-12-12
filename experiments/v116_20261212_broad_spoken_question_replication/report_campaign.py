"""Write a reproducible version index with the primary and replication estimates."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import json

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
V96=next(ROOT.glob("v096_*"))
SUMMARY=ROOT.parent/"MD"/"spoken_question_campaign_20261212.md"


def line(result):
    x=result["mean"]*100
    lo,hi=[a*100 for a in result["ci95"]]
    return f"{x:+.2f} [{lo:+.2f}, {hi:+.2f}]"


def main():
    data=json.loads((V96/"recovered_campaign_summary.json").read_text())
    focus=json.loads((HERE/"summary.json").read_text())["strata"]
    v118=next(ROOT.glob("v118_*"))
    sensitive=json.loads((v118/"summary.json").read_text())
    control=json.loads((V96/"summary.json").read_text())
    source={"instruction":control,"options":sensitive,"broad":focus}
    assert all(source.values())
    text=["# 2026-12-12 語音提問實驗","",
          f"固定 Qwen2.5-Omni-3B。共完成 {len(data['versions'])} 版、{data['count']:,} 筆前向作答。v115 最終姓名分詞失敗，v117 更換為單 token 姓名。每版保留凍結題目、逐筆原始分數、執行紀錄。","",
          "## 主實驗","",
          "五個數值依序為打字問下的文字目標優勢、說話問下的文字目標優勢、優勢的縮小量、文字目標分數變動、真聲／朗讀目標分數變動。數值為百分點與按類別對重抽的 95% 區間。三對類別的新來源估計只限觀察到的類別。","",
          "| 規則／比較的音訊／聲線／來源 | 打字問優勢 | 說話問優勢 | 優勢縮小量 | 文字目標改變 | 音訊目標改變 |",
          "|---|---:|---:|---:|---:|---:|"]
    for key,x in data["comparisons"].items():
        x=x["acc"]
        text.append("| "+key+" | "+" | ".join(line(x[k]) for k in ("text_question_gap","spoken_question_gap","shrinkage",
                                                                  "written_target_change","other_target_change"))+" |")
    text+=["","## 220 段新來源","",
           "| 辨識子集／聲線 | 段數 | 類別對 | 打字問優勢 | 說話問優勢 | 優勢縮小量 | 真聲分數改變 |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for label,group in focus.items():
        for voice,effect in group["effects"].items():
            x=effect["acc"]
            text.append(f"| {label}/{voice} | {group['targets']} | {group['pairs']} | "+
                        " | ".join(line(x[k]) for k in ("text_question_gap","spoken_question_gap","shrinkage","other_target_change"))+" |")
    text+=["","## 原本有位置效應的含選項題","",
           "| 問句版本 | 首列正確率 | 末列正確率 | 末列優勢 |",
           "|---|---:|---:|---:|"]
    for mode,x in sensitive["effects"].items():
        x=x["acc"]
        text.append(f"| {mode} | {line(x['first'])} | {line(x['second'])} | {line(x['position_effect'])} |")
    text+=["","[配對結果圖](../experiments/"+HERE.name+"/spoken_question_effects.png)","","## 逐版紀錄",""]
    for v,n in data["versions"].items():
        d=next(ROOT.glob(f"v{int(v):03}_*"))
        text.append(f"- [v{v} {d.name.split('_',2)[-1]}](../experiments/{d.name}/README.md)，{n:,} 筆。")
    SUMMARY.write_text("\n".join(text)+"\n")
    index=ROOT/"INDEX.md"
    lines=index.read_text().splitlines(keepends=True)
    for i,line0 in enumerate(lines):
        if line0.startswith("| v") and line0[3:6].isdigit():
            v=str(int(line0[3:6]))
            if v not in data["versions"] and v!="115":
                continue
            fields=line0.strip().split(" | ")
            fields[3]="完成" if v!="115" else "分詞失敗"
            fields[4]=(f"{data['versions'][v]:,} 次作答已核對。" if v!="115" else "Iris、Helen 為多 token，改 v117。")+" |"
            lines[i]=" | ".join(fields)+"\n"
    index.write_text("".join(lines))
    stamp=datetime.now(ZoneInfo("Asia/Taipei")).isoformat(timespec="seconds")
    for v,n in data["versions"].items():
        d=next(ROOT.glob(f"v{int(v):03}_*"))
        r=d/"README.md"
        note="## 自動執行結果"
        if note not in r.read_text():
            with r.open("a") as f:
                f.write(f"\n{note}\n\n{stamp} 完成 {n:,} 次作答。完整逐條件數字見 summary.json，原始資料及設定已用 v116 finalize_campaign.py 驗證。\n")
                summary=json.loads((d/"summary.json").read_text())
                cells=summary.get("cells",summary.get("sound_cells",{}))
                if cells:
                    f.write("\n| 條件 | 作答數 | 候選正確率 | 全詞表首選正確率 |\n|---|---:|---:|---:|\n")
                    for key,cell in sorted(cells.items()):
                        f.write(f"| {key} | {cell['n']} | {cell['acc']:.2%} | {cell['global_acc']:.2%} |\n")

if __name__=="__main__":
    main()
