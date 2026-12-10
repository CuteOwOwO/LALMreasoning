"""Render common-cell accuracies by animal, prompt order and calibration."""
import json
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np

HERE = Path(__file__).resolve().parent
animals = ["dog", "cow", "cat", "sheep", "crow", "hen", "frog", "pig"]
labels = ["狗", "牛", "貓", "羊", "烏鴉", "母雞", "蛙", "豬"]
font = FontProperties(fname=subprocess.check_output(
    ["fc-match", "-f", "%{file}", "Noto Sans CJK TC"], text=True).strip())


def main():
    report = json.loads((HERE/"summary.json").read_text())
    rows = []
    for name, mode in (("old", 1), ("old", 0), ("silence", 0)):
        values = report[name]["by_animal_original_reversed"]
        for position in range(2):
            rows.append([100*values[a][(j%2)^position][mode] for j, a in enumerate(animals)])
    matrix = np.array(rows)
    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    fig.subplots_adjust(left=.25, bottom=.19, top=.79, right=.98)
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=100, aspect="auto")
    for (i,j),v in np.ndenumerate(matrix):
        ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=11,
                color="white" if v>=60 else "#15232c")
    ax.set_xticks(range(8), labels=labels, fontproperties=font, fontsize=12)
    names = [f"{source}　{pos}" for source in ("文字", "真聲／文字空白", "真聲／等長靜音") for pos in ("列在前", "列在後")]
    ax.set_yticks(range(6), labels=names, fontproperties=font, fontsize=11)
    for cut in (1.5,3.5):
        ax.axhline(cut,color="white",linewidth=3)
    for cut in (1.5,3.5,5.5):
        ax.axvline(cut,color="white",linewidth=2)
    ax.tick_params(length=0,pad=6)
    for edge in ax.spines.values():
        edge.set_visible(False)
    fig.text(.035,.92,"相同動物輸入，只交換題目中兩個物種的列序",fontproperties=font,fontsize=19)
    fig.text(.035,.845,"每格為校正後答對率（%），深色較高。相鄰兩欄為同一組二選一。",fontproperties=font,fontsize=11)
    fig.text(.035,.055,"81 對概念讀取匹配　｜　兩種列序共用 629 個樣本與題型組合　｜　Qwen2-Audio-7B-Instruct",fontproperties=font,fontsize=10)
    fig.savefig(HERE/"order_and_calibration.png",dpi=180)
    plt.close(fig)


if __name__=="__main__":
    main()
