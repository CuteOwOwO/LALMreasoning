"""Describe the reserved validation fold without fitting or choosing arms on it."""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('version', type=int, choices=(67,69))
    version = parser.parse_args().version
    directory = next(HERE.parent.glob(f'v{version:03}_*'))
    spec = importlib.util.spec_from_file_location('experiment', directory/'analyze.py')
    analysis = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(analysis)
    meta = json.loads((analysis.V64/'manifest.json').read_text())
    result = {}
    for corrected in (False, True):
        evaluator = analysis.evaluator(corrected)
        gates, _ = analysis.control_report(corrected)
        acc = {}
        sources = set()
        count = 0
        for i, row in enumerate(meta):
            if row['fold'] != 3:
                continue
            sources.add((row['animal'],row['source']))
            count += 1
            arms = json.loads((directory/f'shard{i%3}'/(row['id']+'.json')).read_text())
            for arm, data in arms.items():
                for family, programs in gates.items():
                    dev = [p for p in programs if p<4]
                    if dev:
                        acc.setdefault((family,arm),[]).append(evaluator.values(data,row['animal'],family,dev).mean())
        result['two_query' if corrected else 'native'] = {
            family: {arm:float(np.mean(scores)) for (f,arm),scores in acc.items() if f==family}
            for family in gates}
    result.update(items=count, sources=len(sources),fold=3)
    analysis.write(directory/'validation.json',result)


if __name__=='__main__':
    main()
