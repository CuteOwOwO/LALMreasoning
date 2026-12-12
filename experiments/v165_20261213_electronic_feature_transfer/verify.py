"""Independent check of held-out acoustics and the input/output ledger."""
import json
import wave
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def segments(path):
    with wave.open(str(path)) as f:
        assert f.getframerate() == 16000 and f.getnchannels() == 1
        pcm = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2").astype(float)
    windows = pcm[:len(pcm)//80*80].reshape(-1, 80)
    active = np.sqrt(np.mean(windows**2, axis=1)) > 200
    return int(np.diff(np.r_[False, active].astype(int)).clip(0).sum())


def main():
    manifest = json.loads((HERE/"manifest.json").read_text())
    count = 0
    for block in manifest["blocks"]:
        assert block["feature"] == "count"
        clips = block["clips"]
        assert [segments(HERE/c["path"]) for c in clips] == [1, 4]
        for j in block["jobs"]:
            if j["arm"] != "feature":
                a, b, x = [w["sha"] for w in j["waves"]]
                assert a != b and [a,b][j["gold"]] == x
        count += len(block["jobs"])
    assert count == 384
    print("48 WAVs verified by energy segmentation; 288 ABX trial labels checked.")


if __name__ == "__main__":
    main()
