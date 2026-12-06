"""Export the sealed CPU results without calling the evaluator."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

DRIVES = ('dusk_clear_0', 'night_rain_0', 'night_rain_1', 'night_rain_2')
LABELS = ('Dusk clear', 'Night rain 0', 'Night rain 1', 'Night rain 2', 'Equal-drive mean')
COLORS = {'Frozen': '#687487', 'A3': '#205B91', 'A4': '#137D62', 'A3−A4': '#8D4C8A'}


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + '\n')


def ci(values):
    valid = values[np.isfinite(values)]
    return {'interval': np.percentile(valid, [2.5, 97.5]).tolist() if len(valid) else None,
            'valid': len(valid), 'fraction': len(valid) / len(values)}


def elapsed(text):
    return sum(float(term) * 60**i for i, term in enumerate(reversed(text.split(':'))))


def gather(raw, m3, repo):
    base = read(m3 / 'baseline/point-estimates.json')
    baseline_ci = read(m3 / 'uncertainty/confidence-intervals.json')
    p = read(raw / 'points.json')
    intervals = read(raw / 'intervals.json')
    reps = read(raw / 'replicate-values.json')
    omissions = read(raw / 'leave-one-unit.json')
    train = read(repo / 'runs/local-m4-production-20261206-v1/summary.json')['fits']
    infer = read(repo / 'runs/local-m4-heldout-20261206-v1/summary.json')['models']
    s5 = base['readings']['S5']['ap_points']
    z = np.array([base['readings'][d]['ap_points'] for d in DRIVES])
    costs = {}
    for method, params in [('A3', 73728), ('A4', 3072)]:
        keys = [method + '-' + d for d in DRIVES]
        training = [train[k] for k in keys]
        costs[method] = dict(parameters=params, fits=len(training),
                             training_exposures=sum(x['exposures'] for x in training),
                             training_updates=sum(x['updates'] for x in training),
                             training_peak_rss_kib=max(x['training_process']['peak_rss_kib'] for x in training),
                             training_peak_pytorch_allocated_bytes=max(x['peak_pytorch_allocated'] for x in training),
                             inference_peak_rss_kib=max(infer[k]['resources']['peak_rss_kib'] for k in keys),
                             inference_peak_pytorch_allocated_bytes=max(infer[k]['progress']['peak_allocated'] for k in keys),
                             training_forward_seconds=sum(x['forward_s'] for x in training),
                             training_backward_seconds=sum(x['backward_s'] for x in training),
                             optimizer_and_integrity_seconds=sum(x['optimizer_and_integrity_s'] for x in training),
                             training_process_seconds=sum(x['training_process']['seconds'] for x in training),
                             restore_process_seconds=sum(x['restore_process']['seconds'] for x in training),
                             inference_process_seconds=sum(elapsed(infer[k]['resources']['wall_time']) for k in keys),
                             inference_elapsed_per_frame_seconds=sum(elapsed(infer[k]['resources']['wall_time']) for k in keys)/8996)
    mean_drop = float(np.mean(s5 - z))
    mean_ratios = {}
    with np.load(str(m3 / 'uncertainty/replicates-1000.npz'), allow_pickle=False) as sealed:
        col = sealed['names'].tolist().index('equal_drive_mean/total_loss')
        for w, rows in reps.items():
            assert len(rows) == 1000
            denom = sealed['width_' + w][:, col]
            permitted = mean_drop > 0 and baseline_ci[w]['equal_drive_mean/total_loss']['ci95'][0] > 0
            for method in ('A3', 'A4'):
                reco = np.array([x[method + '/equal_drive_mean_recovery'] for x in rows], dtype=float)
                ratio = np.divide(100 * reco, denom, out=np.full(len(rows), np.nan),
                                  where=permitted & np.isfinite(denom) & (denom != 0))
                result = ci(ratio)
                result['replicates'] = [float(x) if np.isfinite(x) else None for x in ratio]
                result['point'] = 100 * p['contrasts'][method + '/equal_drive_mean_recovery'] / mean_drop if permitted else None
                mean_ratios.setdefault(w, {})[method] = result
    results = []
    for i, drive in enumerate(DRIVES + ('equal_drive_mean',)):
        mean = i == 4
        baseline_key = 'equal_drive_mean/total_loss' if mean else drive + '/total_loss'
        row = dict(drive=drive, S5=s5, Frozen=float(z.mean()) if mean else float(z[i]),
                   degradation=baseline_ci['100'][baseline_key]['estimate'],
                   degradation_ci=baseline_ci['100'][baseline_key]['ci95'])
        for method in ('A3', 'A4'):
            for metric in ('ap', 'recovery', 'gap'):
                name = method + '/' + ('equal_drive_mean_' if mean else '') + metric
                point = p['contrasts'][name]
                interval = intervals['100'][name]
                row[method + '_' + metric] = point if mean else point[i]
                row[method + '_' + metric + '_ci'] = interval if mean else interval[i]
            name = method + '/percent_recovered'
            row[method + '_ratio'] = mean_ratios['100'][method]['point'] if mean else p['contrasts'][name][i]
            row[method + '_ratio_ci'] = ({k:v for k,v in mean_ratios['100'][method].items()
                                         if k in ('interval', 'valid', 'fraction')}
                                        if mean else intervals['100'][name][i])
        paired = 'equal_drive_mean_A3_minus_A4' if mean else 'A3_minus_A4'
        row['difference'] = p['contrasts'][paired] if mean else p['contrasts'][paired][i]
        row['difference_ci'] = intervals['100'][paired] if mean else intervals['100'][paired][i]
        if not mean:
            row['proposal_and_detection'] = {m: q for m,q in (
                ('Frozen', base['readings'][drive]), ('A3', p['estimates']['A3'][drive]),
                ('A4', p['estimates']['A4'][drive]))}
            assert len({x['proposal_matched_gt'] for x in row['proposal_and_detection'].values()}) == 1
            assert len({x['gt'] for x in row['proposal_and_detection'].values()}) == 1
        results.append(row)
    leave_summary = {}
    keys = ['A3/equal_drive_mean_recovery', 'A4/equal_drive_mean_recovery', 'equal_drive_mean_A3_minus_A4',
            'A3/equal_drive_mean_gap', 'A4/equal_drive_mean_gap']
    for name, rows in [('source', omissions['source'])] + list(omissions['target'].items()):
        leave_summary[name] = {'count': len(rows), 'ranges': {}}
        for key in keys:
            values = [x['metrics'][key] for x in rows if x['metrics'][key] is not None]
            leave_summary[name]['ranges'][key] = [min(values), max(values)] if values else None
    return dict(primary=results, costs=costs, source=base['readings'],
                baseline_intervals=baseline_ci['100'], sensitivity=intervals,
                equal_drive_ratios=mean_ratios, leave_one=leave_summary)


def fmt(x):
    return 'Unestimable' if x is None else '{:.3f}'.format(x)


def write_tables(data, output):
    columns = ('drive', 'S5', 'Frozen', 'A3_ap', 'A4_ap', 'A3_recovery', 'A4_recovery', 'difference',
               'degradation', 'A3_gap', 'A4_gap', 'A3_ratio', 'A4_ratio')
    with (output / 'primary.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(data['primary'])
    lines = ['# Paired recovery results', '',
             'Vehicle 3D AP at IoU 0.50. Differences are in AP points.', '',
             '| Drive | S5 AP | Frozen AP | A3 AP | A4 AP | A3 recovery | A4 recovery | A3−A4 |',
             '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for row in data['primary']:
        lines.append('| ' + ' | '.join([row['drive']] + [fmt(row[k]) for k in columns[1:8]]) + ' |')
    lines += ['', 'Primary paired percentile intervals use 1,000 draws and 100-frame target blocks.', '',
              '| Drive | Frozen loss | A3 recovery [95% CI] | A4 recovery [95% CI] | A3−A4 [95% CI] | A3 gap | A4 gap | A3 recovered % [95% CI] | A4 recovered % [95% CI] |',
              '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    def cell(row, key):
        value = row[key]
        record = row[key + '_ci']
        if value is None or record['interval'] is None:
            return 'Unestimable ({} valid)'.format(record['valid'])
        return '{} [{}, {}] ({} valid)'.format(fmt(value), *map(fmt, record['interval']), record['valid'])
    for row in data['primary']:
        lines.append('| ' + ' | '.join([row['drive'], fmt(row['degradation']), cell(row, 'A3_recovery'),
            cell(row, 'A4_recovery'), cell(row, 'difference'), cell(row, 'A3_gap'), cell(row, 'A4_gap'),
            cell(row, 'A3_ratio'), cell(row, 'A4_ratio')]) + ' |')
    lines += ['', 'Ratios use the jointly resampled denominator. The equal-drive ratio divides '
              'mean recovery by mean degradation. Reporting a ratio requires positive original '
              'degradation and a wholly positive degradation interval.', '',
              '| Drive | Eligible GT | Frozen detections | A3 detections | A4 detections | Top-100 proposal recall (all methods) |',
              '| --- | ---: | ---: | ---: | ---: | ---: |']
    for row in data['primary'][:-1]:
        counts = row['proposal_and_detection']
        frozen = counts['Frozen']
        lines.append('| {} | {} | {} | {} | {} | {:.3%} ({}/{}) |'.format(
            row['drive'], frozen['gt'], *(counts[m]['predictions'] for m in ('Frozen', 'A3', 'A4')),
            frozen['proposal_recall'], frozen['proposal_matched_gt'], frozen['gt']))
    lines += ['', '| Source or transfer contrast | AP or AP points | Paired 95% interval |',
              '| --- | ---: | ---: |']
    for key in ('S5', 'SE', 'SER', 'event_loss', 'additional_radar_loss', 'combined_modality_loss',
                'equal_drive_mean/matched_modality_loss', 'equal_drive_mean/residual_loss', 'equal_drive_mean/total_loss'):
        row = data['baseline_intervals'][key]
        lines.append('| {} | {} | [{}, {}] |'.format(key, fmt(row['estimate']), *map(fmt, row['ci95'])))
    lines += ['', '| Target block width | Mean A3 recovery 95% CI | Mean A4 recovery 95% CI | Mean A3−A4 95% CI |',
              '| --- | ---: | ---: | ---: |']
    for width in ('50','100','200'):
        intervals = data['sensitivity'][width]
        cells = []
        for key in ('A3/equal_drive_mean_recovery', 'A4/equal_drive_mean_recovery', 'equal_drive_mean_A3_minus_A4'):
            record = intervals[key]
            bounds = ', '.join(map(fmt, record['interval'])) if record['interval'] is not None else 'Unestimable'
            cells.append('{} ({} valid)'.format(bounds, record['valid']))
        lines.append('| {} | {} | {} | {} |'.format(width, *cells))
    lines += ['', '| Omitted unit | Number tested | Mean A3 recovery range | Mean A4 recovery range | Mean A3−A4 range |',
              '| --- | ---: | ---: | ---: | ---: |']
    for unit in ('source','50','100','200'):
        record = data['leave_one'][unit]
        ranges = [record['ranges'][key] for key in ('A3/equal_drive_mean_recovery',
                  'A4/equal_drive_mean_recovery','equal_drive_mean_A3_minus_A4')]
        lines.append('| {} | {} | {} | {} | {} |'.format(unit, record['count'], *(
            '–'.join(map(fmt, values)) if values is not None else 'Unestimable' for values in ranges)))
    lines += ['', '| Method | Trainable parameters | Training process min | Fresh restore min | Held-out inference min |',
              '| --- | ---: | ---: | ---: | ---: |']
    for method, c in data['costs'].items():
        lines.append('| {} | {:,} | {:.2f} | {:.2f} | {:.2f} |'.format(
            method, c['parameters'], c['training_process_seconds']/60,
            c['restore_process_seconds']/60, c['inference_process_seconds']/60))
    (output / 'tables.md').write_text('\n'.join(lines) + '\n')


def figures(data, output):
    folder = output / 'figures'
    folder.mkdir()
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.spines.top': False,
                         'axes.spines.right': False, 'axes.axisbelow': True, 'svg.fonttype': 'none',
                         'axes.titleweight': 'bold', 'pdf.fonttype': 42})
    rows = data['primary']
    ids = np.arange(len(rows))

    def panel(title, xlabel):
        fig, ax = plt.subplots(figsize=(7.4, 4.1), constrained_layout=True)
        ax.set_title(title, loc='left', pad=12)
        ax.set_xlabel(xlabel)
        ax.grid(axis='x', color='#e3e8ed', linewidth=0.7)
        return fig, ax

    def save(fig, name):
        for ext in ('png', 'svg'):
            fig.savefig(str(folder / (name + '.' + ext)), dpi=320, facecolor='white')
        plt.close(fig)

    def whisker(ax, y, point, bounds, color, marker):
        if bounds is not None:
            ax.hlines(y, *bounds, color=color, lw=1.8)
            ax.plot(bounds, [y, y], '|', color=color, ms=7)
        if point is not None:
            ax.plot(point, y, marker, color=color, ms=6)

    fig, ax = panel('Source modality ablation', 'Vehicle 3D AP')
    for i, m in enumerate(('S5', 'SE', 'SER')):
        record = data['baseline_intervals'][m]
        whisker(ax, i, record['estimate'], record['ci95'], COLORS['A3'], 'o')
    ax.set_yticks(range(3)); ax.set_yticklabels(['S5 · all modalities', 'SE · events off', 'SER · events and radar off'])
    ax.invert_yaxis()
    save(fig, '01-source-ablation')

    fig, ax = panel('Frozen and adapted performance', 'Vehicle 3D AP')
    for offset, (m, key) in enumerate((('Frozen', 'Frozen'), ('A3', 'A3_ap'), ('A4', 'A4_ap'))):
        ax.barh(ids + (offset-1)*0.23, [x[key] for x in rows], height=.20, color=COLORS[m], label=m)
    ax.set_yticks(ids); ax.set_yticklabels(LABELS); ax.invert_yaxis()
    ax.set_xlim(0, 100); ax.legend(frameon=False, ncol=3)
    save(fig, '02-frozen-and-adapted-ap')

    for name, title, xlabel, fields in (
        ('03-recovery', 'Absolute recovery', 'Adapted AP − frozen AP (points)', ('A3_recovery', 'A4_recovery')),
        ('04-percent-recovered', 'Original degradation recovered', 'Recovery / original degradation (%)', ('A3_ratio', 'A4_ratio')),
        ('05-remaining-gap', 'Remaining gap to source baseline', 'S5 AP − adapted AP (points)', ('A3_gap', 'A4_gap')),
        ('06-paired-difference', 'Paired difference between adaptation methods', 'A3 AP − A4 AP (points)', ('difference',))
    ):
        fig, ax = panel(title, xlabel)
        ax.axvline(0, color='#77818a', lw=1)
        if name == '04-percent-recovered':
            ax.axvline(100, color='#77818a', lw=1, linestyle=':')
        for j, field in enumerate(fields):
            method = 'A3−A4' if len(fields)==1 else field[:2]
            ax.plot([], [], 'o' if j==0 else 's', color=COLORS[method], label=method)
            for i, row in enumerate(rows):
                y = i + (j - .5)*.25 if len(fields)>1 else i
                whisker(ax, y, row[field], row[field+'_ci']['interval'], COLORS[method], 'o' if j==0 else 's')
        ax.set_yticks(ids); ax.set_yticklabels(LABELS); ax.invert_yaxis()
        ax.legend(frameon=False, ncol=2)
        save(fig, name)

    fig, ax = panel('Top-100 proposal recall', 'Matched eligible GT (%)')
    for offset, method in enumerate(('Frozen', 'A3', 'A4')):
        ax.barh(ids[:-1] + (offset-1)*.23,
                [100*r['proposal_and_detection'][method]['proposal_recall'] for r in rows[:-1]],
                height=.20, color=COLORS[method], label=method)
    ax.set_yticks(ids[:-1]); ax.set_yticklabels(LABELS[:-1]); ax.invert_yaxis()
    ax.set_xlim(0, 100); ax.legend(frameon=False, ncol=3)
    save(fig, '07-proposal-recall')

    fig, ax = panel('Trainable parameter count', 'Trainable parameters per fit')
    for i, method in enumerate(('A3','A4')):
        n = data['costs'][method]['parameters']
        ax.barh(i, n, height=.5, color=COLORS[method])
        ax.text(n+900, i, '{:,}'.format(n), va='center')
    ax.set_yticks([0,1]); ax.set_yticklabels(['A3 selective fine-tuning','A4 LoRA']); ax.invert_yaxis()
    ax.set_xlim(0, 85000)
    save(fig, '08-trainable-parameters')

    fig, ax = panel('Measured computational cost', 'Process wall time (minutes, summed over four drives)')
    for j, method in enumerate(('A3','A4')):
        costs = data['costs'][method]
        ax.barh(np.arange(3)+(j-.5)*.3,
                [costs[key]/60 for key in ('training_process_seconds','restore_process_seconds','inference_process_seconds')],
                height=.25, color=COLORS[method], label=method)
    ax.set_yticks(range(3)); ax.set_yticklabels(['Training','Fresh restoration','Held-out inference']); ax.invert_yaxis()
    ax.legend(frameon=False)
    save(fig, '09-computational-cost')

    fig, ax = panel('Block-size sensitivity of mean recovery', 'Equal-drive recovery (AP points)')
    ax.axvline(0, color='#77818a', lw=1)
    for j, method in enumerate(('A3','A4')):
        ax.plot([], [], 'o' if j==0 else 's', color=COLORS[method], label=method)
        for i, width in enumerate(('50','100','200')):
            record = data['sensitivity'][width][method+'/equal_drive_mean_recovery']
            whisker(ax, i+(j-.5)*.25, rows[-1][method+'_recovery'], record['interval'],
                    COLORS[method], 'o' if j==0 else 's')
    ax.set_yticks(range(3)); ax.set_yticklabels(['50 frames','100 frames · primary','200 frames'])
    ax.invert_yaxis(); ax.legend(frameon=False)
    save(fig, '10-block-size-sensitivity')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('raw', 'm3', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[2]
    data = gather(args.raw, args.m3, repo)
    args.output.mkdir()
    write(args.output / 'results.json', data)
    write_tables(data, args.output)
    figures(data, args.output)


if __name__ == '__main__':
    main()
