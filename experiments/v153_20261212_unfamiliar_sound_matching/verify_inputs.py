"""Confirm the original audio processors preserve which clips are exact copies."""
import json

from transformers import AutoProcessor

from score import AUDIO_MODEL, HERE, MODEL, waveform
from stimuli import SUFFIX


def main():
    data = json.loads((HERE / "manifest.json").read_text())
    for name, model in (("omni", MODEL), ("audio", AUDIO_MODEL)):
        processor = AutoProcessor.from_pretrained(model, local_files_only=True)
        for index in (0, 20, 40, 64):
            job = data["blocks"][index]["jobs"][0]
            assert job["arm"] == "exact" and job["gold"] == 0
            waves = [waveform(str(HERE / r["path"]), r["sha"], 1.0) for r in job["waves"]]
            inputs = processor(text=job["prompt"] + SUFFIX, audio=waves,
                               sampling_rate=16000, return_tensors="pt")
            features = inputs.input_features
            assert features.shape[0] == 3 and features[0].equal(features[2])
            assert not features[0].equal(features[1])
            print(name, index, tuple(features.shape), (features[0] - features[1]).abs().mean().item())


if __name__ == "__main__":
    main()
