"""Build disjoint speech episodes before collecting captions or copy decisions."""
import io
import hashlib
import itertools
import json
from pathlib import Path
import sys
import tarfile
import wave
from collections import defaultdict

import numpy as np

HERE = Path(__file__).resolve().parent
PARENT = next(HERE.parent.glob("v153_*"))
COPY = next(HERE.parent.glob("v158_*"))
sys.path.insert(0, str(PARENT))
from stimuli import AUDIO, LABELS, RATE, START, digest, save, write_manifest

SEED = 1591212
URL = "https://storage.googleapis.com/download.tensorflow.org/data/speech_commands_v0.02.tar.gz"
WORDS = ("up", "down", "left", "right")
QUESTIONS = (
    "Describe this sound in one short sentence. Include any clear words or recognizable source and a distinctive audible detail.",
    "In one short sentence, what did you hear? Mention any spoken word and what the voice or sound was like.",
)


def speech_bank(archive):
    raw = defaultdict(lambda: defaultdict(list))
    with tarfile.open(archive, mode="r|gz") as dataset:
        for member in dataset:
            parts = member.name.removeprefix("./").split("/")
            if len(parts) != 2 or parts[0] not in WORDS or not parts[1].endswith(".wav"):
                continue
            speaker, take = parts[1].split("_nohash_", 1)
            audio = dataset.extractfile(member).read()
            with wave.open(io.BytesIO(audio), "rb") as source:
                assert (source.getnchannels(), source.getsampwidth(), source.getframerate()) == (1, 2, RATE)
                if source.getnframes() < RATE * .7:
                    continue
                samples = np.frombuffer(source.readframes(RATE), dtype="<i2").astype(np.float64)
            samples -= samples.mean()
            energy = np.array([np.mean(x*x)**.5 for x in np.array_split(samples, 50)])
            active = np.flatnonzero(energy > energy.max() * .08)
            if not len(active):
                continue
            start = max(0, int((active[0]-2)*len(samples)/50))
            end = min(len(samples), int((active[-1]+3)*len(samples)/50))
            if end-start < RATE*.16:
                continue
            segment = samples[start:end]
            normalized = segment * (.08 / np.sqrt((segment**2).mean()))
            pcm = np.zeros(RATE)
            pcm[800:800+min(len(normalized), RATE-800)] = normalized[:RATE-800]
            raw[speaker][parts[0]].append((member.name, hashlib.sha256(audio).hexdigest(), pcm))
    return raw


def add_utterance(block, name, item, speaker, word):
    source, original_sha, samples = item
    ref = save(HERE, name, samples)
    # save() writes PCM frames from the array and derives the WAV header count.
    block["clips"][name] = dict(ref, dataset_member=source, original_sha=original_sha,
                                speaker=speaker, word=word)
    return name


def add_jobs(block):
    jobs = []
    for clip, ref in block["clips"].items():
        for prompt_id, question in enumerate(QUESTIONS):
            jobs.append(dict(arm="free", clip=clip, description_prompt=prompt_id, waves=[ref],
                             prompt=f"{START}{AUDIO}\n{question}\n"))
    for pair_id, (kind, names) in enumerate(block["pairs"]):
        for order, target in itertools.product((0, 1), repeat=2):
            refs = [block["clips"][names[i]] for i in (order, 1-order, target)]
            gold = order ^ target
            keys = dict(kind=kind, pair_id=pair_id, order=order, target=target, labels=LABELS)
            three = (
                f"{START}Reference A: {AUDIO}\nReference B: {AUDIO}\nTarget: {AUDIO}\n"
                "Which reference is an exact copy of the target? Reply with just A or B.\n"
            )
            jobs.append(dict(keys, gold=gold, arm="three", waves=refs, prompt=three))
            jobs.append(dict(keys, gold=gold, arm="gain",
                             waves=[*refs[:2], dict(refs[2], gain=.65)], prompt=three.replace(
                                 "an exact copy of", "the same recording as", 1)))
            for flip in (0, 1):
                mapping = ("No", "Yes") if flip else ("Yes", "No")
                two = (
                    f"{START}First recording: {AUDIO}\nSecond recording: {AUDIO}\n"
                    f"Are these recordings exact copies? A: {mapping[0]}. B: {mapping[1]}. Reply with just A or B.\n"
                )
                jobs.append(dict(keys, gold=gold ^ flip, arm=f"two_{flip}", waves=[refs[0], refs[2]], prompt=two))
    block["jobs"] = jobs


def main(archive):
    archive = Path(archive)
    assert not (HERE / "manifest.json").exists()
    rng = np.random.default_rng(SEED)
    raw = speech_bank(archive)
    blocks = []
    pool = set(raw)
    for index in range(20):
        words = tuple(rng.choice(WORDS, size=2, replace=False))
        eligible = sorted(s for s in pool if all(len(raw[s][w]) >= 2 for w in words))
        speakers = rng.choice(eligible, size=2, replace=False).tolist()
        pool.difference_update(speakers)
        block = dict(id=index, clips={}, pairs=[])
        for role, speaker in enumerate(speakers):
            word = words[0]
            takes = sorted(raw[speaker][word], key=lambda record: record[0])
            choice = rng.choice(len(takes), size=2, replace=False)
            for i, selected in enumerate(choice):
                add_utterance(block, f"{index}_{role}_{word}_{i}", takes[selected], speaker, word)
        alt = sorted(raw[speakers[0]][words[1]], key=lambda record: record[0])
        prefix = f"{index}_0_{words[0]}"
        anchor = prefix + "_0"
        alternative = add_utterance(block, f"{index}_0_{words[1]}_0",
                                     alt[rng.integers(len(alt))], speakers[0], words[1])
        block["pairs"] = [
            ["same_speaker_different_word", [anchor, alternative]],
            ["different_speaker_same_word", [anchor, f"{index}_1_{words[0]}_0"]],
            ["same_speaker_same_word", [anchor, prefix+"_1"]],
        ]
        # The second take of speaker B is kept for the cross-take identity follow-up.
        add_jobs(block)
        blocks.append(block)
    original = json.loads((PARENT / "manifest.json").read_text())
    previous = json.loads((COPY / "manifest.json").read_text())
    counts = defaultdict(int)
    limits = {"contour": 6, "timbre": 6, "natural_within": 12}
    for old in previous["blocks"]:
        kind = old["jobs"][0]["kind"]
        if counts[kind] >= limits.get(kind, 0):
            continue
        counts[kind] += 1
        source = original["blocks"][old["parent_block"]]
        job = next(j for j in source["jobs"] if j["arm"] == "exact" and j["order"] == 0)
        clips = {f"r{i}": dict(r, path=str(PARENT / r["path"])) for i, r in enumerate(job["waves"][:2])}
        block = dict(id=len(blocks), clips=clips, pairs=[[kind, ["r0", "r1"]]],
                     v153_block=source["id"])
        add_jobs(block)
        blocks.append(block)
    assert counts["contour"] == counts["timbre"] == 6 and counts["natural_within"] == 12
    write_manifest(HERE, SEED, blocks, source=URL, archive_sha=digest(archive),
                   source_parent=digest(COPY / "manifest.json"))


if __name__ == "__main__":
    main(sys.argv[1])
