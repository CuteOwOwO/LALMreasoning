"""Analyze paired answer cells and physical-position controls in v121."""
from collections import Counter, defaultdict
import hashlib
import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
MODES = ('text', 'tts', 'sound')
OUTCOMES = ('correct', 'event_only', 'shift_only', 'both_wrong', 'outside')
POSITIONS = range(2)
SEED = 1211212


def candidate_probs(logits):
    values = np.exp(np.asarray(logits) - max(logits))
    return values / values.sum()


def decode(job, result, method):
    if method == 'top1':
        top = result['top'].strip().casefold()
        return next((i for i, word in enumerate(job['labels']) if top == word.casefold()), None)
    logits = result['logits']
    top = max(logits)
    return logits.index(top) if logits.count(top) == 1 else None


def outcome(cell, event, shift):
    if cell is None:
        return 'outside'
    return {
        (True, True): 'correct',
        (True, False): 'event_only',
        (False, True): 'shift_only',
        (False, False): 'both_wrong',
    }[cell // 2 == event, cell % 2 == shift]


def event_log_odds(logits):
    return np.logaddexp(*logits[2:]) - np.logaddexp(*logits[:2])


def bootstrap_pair_mean(values):
    values = np.asarray(values)
    rng = np.random.default_rng(SEED)
    draw = rng.integers(len(values), size=(5000, len(values)))
    low, high = np.quantile(values[draw].mean(axis=1), [.025, .975])
    return [float(values.mean()), float(low), float(high)]


def summarize(blocks, method, subset):
    counts, interventions = defaultdict(Counter), defaultdict(Counter)
    positions, by_gold_row = defaultdict(Counter), defaultdict(Counter)
    margins = defaultdict(list)
    event_evidence = defaultdict(list)
    position_effects = defaultdict(list)
    examples = []
    first_row_examples = []
    for block, results, passed in blocks:
        pair = str(block['pair'])
        table = {}
        log_odds = {}
        prompts = {}
        names = next(j['labels'] for j in block['jobs'] if j['task'] == 'shift')
        for job, result in zip(block['jobs'], results, strict=True):
            if job['task'] != 'shift':
                continue
            mode, e, r, c, s = (job[k] for k in ('mode', 'event', 'row_order', 'col_order', 'shift'))
            cell = decode(job, result, method)
            table[mode, e, r, c, s] = cell
            log_odds[mode, e, r, c, s] = event_log_odds(result['logits'])
            prompts[mode, e, r, c, s] = job['prefix']
            if cell is not None and (mode == 'silence' or e in passed[subset]):
                positions[mode][f'row_{(cell // 2) ^ r}'] += 1
                positions[mode][f'col_{(cell % 2) ^ c}'] += 1
            if mode == 'silence':
                counts[pair, mode]['outside' if cell is None else f'row_{(cell // 2) ^ r}'] += 1
            elif e in passed[subset]:
                kind = outcome(cell, e, s)
                counts[pair, mode][kind] += 1
                by_gold_row[mode + f'/gold_row_{e ^ r}'][kind] += 1
                if mode == 'sound' and kind in ('event_only', 'shift_only') and method == 'top1' and subset == 'matched':
                    examples.append(dict(block=block['id'], source=block['targets'][e]['source'],
                                         kind=kind, event=e, row_order=r, col_order=c, shift=s,
                                         answer=result['top'], gold=job['labels'][job['gold']], prompt=job['prefix']))
                gold = job['gold']
                margins[pair, mode].append(result['logits'][gold] -
                                          max(v for n, v in enumerate(result['logits']) if n != gold))
        for mode in (*MODES, 'silence'):
            for r, c, s in itertools.product(POSITIONS, repeat=3):
                if mode != 'silence' and passed[subset] == {0, 1}:
                    a, b = (table[mode, e, r, c, s] for e in POSITIONS)
                    z = interventions[pair, mode, 'switch_event']
                    z['total'] += 1
                    change = log_odds[mode, 1, r, c, s] - log_odds[mode, 0, r, c, s]
                    event_evidence[pair, mode].append(float(change))
                    if a is not None and b is not None:
                        z['mapped'] += 1
                        z['both_event_rows_correct'] += (a // 2 == 0 and b // 2 == 1)
                        z['same_row'] += a // 2 == b // 2
            for e, c, s in itertools.product(POSITIONS, repeat=3):
                if (mode == 'silence' and e != 0) or (mode != 'silence' and e not in passed[subset]):
                    continue
                a, b = (table[mode, e, r, c, s] for r in POSITIONS)
                z = interventions[pair, mode, 'swap_row_order']
                z['total'] += 1
                if a is not None and b is not None:
                    z['mapped'] += 1
                    z['same_event_row'] += a // 2 == b // 2
                    z['same_physical_row'] += a // 2 != b // 2
                    if mode != 'silence':
                        z['both_event_rows_correct'] += a // 2 == e and b // 2 == e
                    z['both_last_row'] += a // 2 == 1 and b // 2 == 0
                    z['both_first_row'] += a // 2 == 0 and b // 2 == 1
                    if mode != 'silence' and (a != 2 * e + s or b != 2 * e + s):
                        z['mapped_with_error'] += 1
                        z['same_event_row_given_error'] += a // 2 == b // 2
                        z['both_event_rows_correct_given_error'] += a // 2 == e and b // 2 == e
                        z['both_last_row_given_error'] += a // 2 == 1 and b // 2 == 0
                        z['both_first_row_given_error'] += a // 2 == 0 and b // 2 == 1
                        if (mode == 'sound' and subset == 'matched' and method == 'top1' and
                                a == s and b == 2 + s and len(first_row_examples) < 12):
                            first_row_examples.append(dict(
                                block=block['id'], source=block['targets'][e]['source'],
                                gold=names[2 * e + s], answers=[names[a], names[b]],
                                prompts=[prompts[mode, e, r, c, s] for r in POSITIONS],
                                text_answers=[names[cell] if cell is not None else None for cell in
                                              (table['text', e, r, c, s] for r in POSITIONS)],
                            ))
                if mode != 'silence':
                    quiet_first = table['silence', 0, 0, c, s]
                    quiet_second = table['silence', 0, 1, c, s]
                    if None not in (a, b, quiet_first, quiet_second):
                        first_twice = (a // 2 == 0 and b // 2 == 1)
                        quiet_first_twice = (quiet_first // 2 == 0 and quiet_second // 2 == 1)
                        position_effects[pair, mode].append(int(first_twice) - int(quiet_first_twice))
            if mode == 'silence':
                continue
            for e, r, c in itertools.product(POSITIONS, repeat=3):
                if e not in passed[subset]:
                    continue
                a, b = (table[mode, e, r, c, s] for s in POSITIONS)
                z = interventions[pair, mode, 'switch_shift']
                z['total'] += 1
                if a is not None and b is not None:
                    z['mapped'] += 1
                    z['both_correct'] += a == 2 * e and b == 2 * e + 1
                    z['both_shift_columns_correct'] += a % 2 == 0 and b % 2 == 1
                    z['same_shift_column'] += a % 2 == b % 2
            for e, r, s in itertools.product(POSITIONS, repeat=3):
                if e not in passed[subset]:
                    continue
                a, b = (table[mode, e, r, c, s] for c in POSITIONS)
                z = interventions[pair, mode, 'swap_column_order']
                z['total'] += 1
                if a is not None and b is not None:
                    z['mapped'] += 1
                    z['same_semantic_column'] += a % 2 == b % 2
                    z['both_shift_columns_correct'] += a % 2 == s and b % 2 == s
    pooled = defaultdict(Counter)
    for (_, mode), value in counts.items():
        pooled[mode].update(value)
    cells = {mode: dict(values) for mode, values in pooled.items()}
    paired = defaultdict(Counter)
    for (_, mode, change), value in interventions.items():
        paired[mode + '/' + change].update(value)

    pair_ids = sorted({pair for pair, mode in counts if mode == 'sound'})
    differences = {}
    if pair_ids:
        rate_keys = {k: (k,) for k in OUTCOMES}
        rate_keys['event_row_correct'] = ('correct', 'event_only')
        rate_keys['shift_col_correct'] = ('correct', 'shift_only')
        for ref in ('text', 'tts'):
            for metric, keys in rate_keys.items():
                def rate(pair, mode):
                    row = counts[pair, mode]
                    return sum(row[k] for k in keys) / row.total()
                diff = [rate(pair, 'sound') - rate(pair, ref) for pair in pair_ids]
                differences['sound_minus_' + ref + '/' + metric] = bootstrap_pair_mean(diff)
    audio_evidence = {}
    for mode in MODES:
        effects = [np.mean(v) for (_, m), v in sorted(event_evidence.items()) if m == mode]
        if effects:
            audio_evidence[mode] = dict(n_pairs=len(effects), estimate_and_ci=bootstrap_pair_mean(effects))
        position = [np.mean(v) for (_, m), v in sorted(position_effects.items()) if m == mode]
        if position:
            differences[mode + '_minus_silence/first_row_twice'] = bootstrap_pair_mean(position)
    return dict(cells=cells, paired=dict(paired), positions=dict(positions), by_gold_row=dict(by_gold_row),
                differences=differences,
                pair_counts={f'{p}/{m}': dict(v) for (p, m), v in sorted(counts.items())},
                pair_margin={f'{p}/{m}': float(np.mean(v)) for (p, m), v in sorted(margins.items())},
                switch_event_log_odds=audio_evidence,
                examples=examples[:20], first_row_examples=first_row_examples)


def save_figure(summary):
    colors = ['#00748A', '#E69F00', '#94538D', '#545F70', '#CFD5DB']
    labels = ['Correct person', 'Right event, wrong shift', 'Wrong event, right shift', 'Wrong event and shift', 'Other response']
    display = ['Written caption', 'Spoken caption', 'Environmental sound']
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.8, 4.65), gridspec_kw={'width_ratios': [1.38, 1]})
    top = summary['top1']['recognized']
    fallback = sum(top['cells'].get('sound', {}).values()) == 0
    top = summary['top1']['all'] if fallback else top
    for i, mode in enumerate(MODES):
        counts = top['cells'][mode]
        total = sum(counts.values())
        left = 0
        for key, color, label in zip(OUTCOMES, colors, labels, strict=True):
            width = counts.get(key, 0) / total * 100
            ax.barh(i, width, left=left, color=color, height=.58, label=label if i == 0 else None)
            if width >= 8:
                ax.text(left + width/2, i, f'{width:.0f}%', ha='center', va='center',
                        color='#161C25' if key in ('event_only','outside') else 'white', fontsize=9)
            left += width
    ax.set(yticks=range(3), yticklabels=display, xlim=(0,100), xlabel='All responses (%)')
    ax.invert_yaxis()
    scope = 'all recordings' if fallback else 'high recognition in all routes'
    n = sum(top['cells']['sound'].values()) // 8
    ax.set_title(f'A  Which cell did the model answer?\n{n} recordings, {scope}', loc='left', fontsize=11)
    ax.legend(loc='upper left', bbox_to_anchor=(-.03,-.22), frameon=False, ncols=2, fontsize=8)
    x = np.arange(4)
    for offset, field, label, color in [(-.25,'same_event_row','Same event row','#00748A'),
                                         (0,'both_first_row','First row twice','#E69F00'),
                                         (.25,'both_last_row','Last row twice','#94538D')]:
        values = []
        for mode in (*MODES, 'silence'):
            pair = top['paired'][mode + '/swap_row_order']
            values.append(100 * pair.get(field, 0) / pair['mapped'] if pair['mapped'] else 0)
        bars = bx.bar(x+offset,values,.24,label=label,color=color)
        bx.bar_label(bars, fmt='%.0f%%', fontsize=7, padding=2)
    bx.set(xticks=x, xticklabels=['Written\ncaption','Spoken\ncaption','Real\nsound','Silence'],
           ylim=(0,112), ylabel='Pairs with two mappable answers (%)')
    bx.set_title('B  What stays fixed when the rows swap?', loc='left', fontsize=11)
    bx.legend(loc='upper left', bbox_to_anchor=(0,-.22), frameon=False, fontsize=8)
    bx.text(.01, -.16, 'Silence uses all 110 tables.', transform=bx.transAxes, fontsize=8)
    for panel in (ax,bx):
        panel.spines[['top','right']].set_visible(False)
        panel.tick_params(length=0)
    fig.subplots_adjust(left=.15,right=.97,bottom=.26,top=.84,wspace=.36)
    for ext in ('png','pdf'):
        fig.savefig(HERE / f'answer_cells.{ext}', dpi=185)
    plt.close(fig)


def main():
    raw = (HERE / 'manifest.json').read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    manifest = json.loads(raw)
    blocks = []
    recognition_counts = defaultdict(Counter)
    for b in manifest['blocks']:
        output = json.loads((HERE / f"block_{b['id']:03d}.json").read_text())
        assert output['manifest'] == digest
        rows = output['rows']
        assert len(rows) == len(b['jobs'])
        recognized, matched = set(), set()
        for event in POSITIONS:
            scores = {}
            for j, p in zip(b['jobs'], rows, strict=True):
                if j['task'] == 'recognition' and j['event'] == event:
                    probability = candidate_probs(p['logits'])[j['gold']]
                    scores[j['mode'],j['reverse']] = probability
                    counts = recognition_counts[j['mode']]
                    counts['total'] += 1
                    counts['candidate_correct'] += int(probability > .50)
                    counts['full_vocab_correct'] += decode(j, p, 'top1') == j['gold']
            assert len(scores) == 6
            if min(scores.values()) >= .90:
                recognized.add(event)
                if max(abs(scores['sound',r]-scores['text',r]) for r in POSITIONS) <= .05:
                    matched.add(event)
        blocks.append((b, rows, dict(all={0,1},recognized=recognized,matched=matched)))
    assert len(blocks) == 110
    assert len({b['pair'] for b, _, _ in blocks}) == 11
    summary = {
        'manifest':digest, 'responses':sum(len(rows) for _,rows,_ in blocks),
        'cohorts':{k:sum(len(s[k]) for _,_,s in blocks) for k in ('all','recognized','matched')},
        'recognition':dict(recognition_counts),
    }
    for method in ('top1','candidate'):
        summary[method] = {subset:summarize(blocks, method, subset) for subset in summary['cohorts']}
    (HERE / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    save_figure(summary)
    print(summary['cohorts'], summary['responses'])


if __name__ == '__main__':
    main()
