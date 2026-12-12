"""Package the exact model-tested waveforms into an offline page."""
import base64
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PARENT = next(HERE.parent.glob("v162_*"))
sys.path.insert(0, str(next(HERE.parent.glob("v153_*"))))
from stimuli import digest


def main():
    manifest = PARENT/"manifest.json"
    blocks = json.loads(manifest.read_text())["blocks"]
    pairs = []
    for block in blocks:
        if block["jobs"][0]["kind"] != "electronic":
            continue
        assert block["id"] == len(pairs)
        audio = []
        for ref in block["clips"]:
            source = PARENT/ref["path"]
            assert digest(source) == ref["sha"], source
            audio.append(base64.b64encode(source.read_bytes()).decode("ascii"))
        pairs.append(dict(audio=audio))
    assert len(pairs) == 18
    payload = dict(id="v163", sha=digest(manifest), pairs=pairs)
    template = (HERE/"template.html").read_text()
    assert template.count("__PAYLOAD__") == 1
    (HERE/"listen.html").write_text(template.replace("__PAYLOAD__", json.dumps(payload)))


if __name__ == "__main__":
    main()
