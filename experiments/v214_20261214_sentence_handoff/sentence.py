"""Include the neutral audio required for the legacy alignment validation."""
import importlib.util
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location("pitch_sentence_runner", Path(__file__).with_name("measure.py"))
measure = importlib.util.module_from_spec(spec)
spec.loader.exec_module(measure)

prepare = measure.audio.prepare


def with_alignment_reference(study, root, sources, levels):
    return prepare(study, root, sources, [0, *levels])


if __name__ == "__main__":
    measure.audio.prepare = with_alignment_reference
    measure.main(Path(sys.argv[1]).resolve(), "sentence")
