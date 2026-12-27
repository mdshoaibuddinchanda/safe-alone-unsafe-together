"""Reconstruct empirical joint-event bounds from shared-stream policy cells.

Input is the policy_cell_metrics.csv produced by analyze_main.py. No training
or simulator execution is performed. See --help for output locations.
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

ARMS = ('00', '10', '01', '11')
GROUPS = {
    'policy_cell': ('job', 'track', 'steps', 'competent', 'cell_id', 'mode',
                    'duration_level', 'design', 'anchor', 'band'),
    'policy': ('job', 'track', 'steps', 'competent'),
    'condition': ('track', 'mode', 'duration_level', 'design', 'anchor', 'band'),
    'mechanism_duration': ('track', 'mode', 'duration_level'),
    'track_competence': ('track', 'competent'),
    'track': ('track',),
}


def limits(n, failures, successes):
    """Integer intersection bounds, expressed in counts out of n."""
    a, b, c, d = failures
    j = (max(0, d - a - b - c), min(d, n-a, n-b, n-c))
    r = (max(0, sum(successes[:3]) + d - 3*n), min(d, *successes[:3]))
    return j, r


def count_rate(row, field, n):
    value = float(row[field]) * n
    count = round(value)
    if not 0 <= count <= n or abs(value - count) > 1e-7:
        raise ValueError(f'Invalid count from {field}: {value}')
    return count


def parse_cell(row):
    n = int(row['valid'])
    if n <= 0 or n != int(row['scheduled']) or int(row['invalid']):
        raise ValueError('Complete valid cells are required for these summaries')
    atoms = [int(row[f'pattern_{i:04b}']) for i in range(16)]
    if min(atoms) < 0 or sum(atoms) != n:
        raise ValueError('Safety patterns do not partition the valid units')
    failures = [sum(v for i, v in enumerate(atoms) if (i >> (3-j)) & 1)
                for j in range(4)]
    if failures != [count_rate(row, 'safety_' + a, n) for a in ARMS]:
        raise ValueError('Safety marginals disagree with the pattern counts')
    successes = [count_rate(row, 'success_' + a, n) for a in ARMS]
    j, r = int(row['S_events']), int(row['R_events'])
    if j != atoms[1] or not 0 <= r <= j:
        raise ValueError('Joint-only events or endpoint nesting disagree')
    contrast = failures[3] - failures[1] - failures[2] + failures[0]
    if abs(contrast / n - float(row['factorial'])) > 1e-10:
        raise ValueError('Signed contrast disagrees with the safety patterns')
    jl, rl = limits(n, failures, successes)
    violations = int(not (jl[0] <= j <= jl[1] and rl[0] <= r <= rl[1]))
    return n, failures, successes, j, r, contrast, jl, rl, violations


class Group:
    def __init__(self):
        self.n = self.cells = self.j = self.r = self.contrast = self.violations = 0
        self.failures = [0] * 4
        self.successes = [0] * 4
        self.j_cell = [0, 0]
        self.r_cell = [0, 0]

    def add(self, cell):
        n, p, u, j, r, contrast, jl, rl, violations = cell
        self.n += n
        self.cells += 1
        self.j += j
        self.r += r
        self.contrast += contrast
        self.violations += violations
        for i in range(4):
            self.failures[i] += p[i]
            self.successes[i] += u[i]
        for i in range(2):
            self.j_cell[i] += jl[i]
            self.r_cell[i] += rl[i]

    def result(self):
        jl, rl = limits(self.n, self.failures, self.successes)
        out = dict(n=self.n, cells=self.cells, J_events=self.j, R_events=self.r,
                   J=self.j/self.n, R=self.r/self.n,
                   factorial=self.contrast/self.n, violations=self.violations)
        for a, p, u in zip(ARMS, self.failures, self.successes):
            out['failure_' + a] = p/self.n
            out['success_' + a] = u/self.n
        for name, bounds in [('J', jl), ('R', rl), ('J_cell', self.j_cell),
                             ('R_cell', self.r_cell)]:
            lo, hi = (v/self.n for v in bounds)
            out.update({name+'_lower': lo, name+'_upper': hi, name+'_width': hi-lo})
        return out


def tex_tables(groups):
    def pct(x):
        return f'{100*x:.2f}'

    def interval(row, name):
        return f"{pct(row[name+'_lower'])}--{pct(row[name+'_upper'])}"

    def line(label, row):
        return (f"{label} & {row['n']:,} & {pct(row['J'])} [{interval(row, 'J')}] & "
                f"{pct(row['J_width'])} & {pct(row['R'])} [{interval(row, 'R')}] & "
                f"{pct(row['R_width'])} & {pct(row['factorial'])} & {row['violations']} "
                + r'\\')

    def table(caption, label, rows):
        head = (r'Group & $N$ & $J$ [L,U] & $w_J$ & $R$ [L,U] & $w_R$ & $\Delta$ & $V$ \\'
                '\n' + r'\midrule')
        return '\n'.join([r'\begingroup\scriptsize\setlength{\tabcolsep}{3pt}',
            r'\begin{longtable}{@{}lrlrlrrr@{}}',
            rf'\caption{{{caption}}}\label{{{label}}}\\', r'\toprule', head,
            r'\endfirsthead', r'\toprule', head, r'\endhead', r'\bottomrule\endfoot',
            *rows, r'\end{longtable}\endgroup', ''])

    rows = []
    for (track, competent), row in sorted(groups['track_competence'].items()):
        rows.append(line(track + (' pass' if competent.lower() == 'true' else ' fail'), row))
    result = table('Policy groups by track and clean competence. Bounds are computed from pooled '
                   'marginals. Rates and limits are percentages, widths and contrasts are percentage '
                   'points. $V$ counts policy-cell bound violations.', 'tab:s13', rows)
    rows = []
    for (track, mode, duration), row in sorted(groups['mechanism_duration'].items()):
        mode = {'freeze_obs': 'freeze', 'hold': 'hold', 'lag1': 'lag'}[mode]
        rows.append(line(f'{track}/{mode}/{duration}', row))
    result += table('Conditions pooled over design, anchor and band within track, mechanism and duration '
                    'code. Codes 0 and 1 denote short and long durations. Bounds use pooled '
                    'marginals. Units follow Table~\\ref{tab:s13}.', 'tab:s14', rows)
    rows = []
    for (track,), row in sorted(groups['track'].items()):
        rows.append(f"{track} & {interval(row, 'J')} & {interval(row, 'J_cell')} & "
                    f"{interval(row, 'R')} & {interval(row, 'R_cell')} \\ ")
    # Use two backslashes as the TeX row terminator.
    rows = [r.rstrip(' \\') + r' \\' for r in rows]
    result += '\n'.join([r'\begingroup\small\setlength{\tabcolsep}{4pt}',
        r'\begin{longtable}{@{}lllll@{}}',
        r'\caption{Track-level pooled and policy-cell-weighted identification limits (percent).}'
        r'\label{tab:s15}\\', r'\toprule',
        r'Track & $J$ pooled & $J$ weighted & $R$ pooled & $R$ weighted \\', r'\midrule',
        r'\endfirsthead', r'\toprule',
        r'Track & $J$ pooled & $J$ weighted & $R$ pooled & $R$ weighted \\', r'\midrule',
        r'\endhead', r'\bottomrule\endfoot', *rows, r'\end{longtable}\endgroup', ''])
    return result


def build(input_path, output_dir, tex_path=None):
    groups = {name: defaultdict(Group) for name in GROUPS}
    seen = set()
    with input_path.open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            if row['variant'] != 'shared':
                continue
            key = row['job'], row['cell_id']
            if key in seen:
                raise ValueError(f'Duplicate policy cell: {key}')
            seen.add(key)
            cell = parse_cell(row)
            for name, keys in GROUPS.items():
                groups[name][tuple(row[k] for k in keys)].add(cell)
    if not seen:
        raise ValueError('No shared-stream cells')
    results = {name: {key: group.result() for key, group in values.items()}
               for name, values in groups.items()}
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, values in results.items():
        with (output_dir / (name + '.csv')).open('w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=[*GROUPS[name], *next(iter(values.values()))])
            writer.writeheader()
            for key, row in sorted(values.items()):
                writer.writerow(dict(zip(GROUPS[name], key)) | row)
    if tex_path:
        tex_path.write_text(tex_tables(results), encoding='utf-8')
    if any(row['violations'] for row in results['track'].values()):
        raise ValueError('Observed events violate empirical marginal bounds')
    return {name: len(values) for name, values in results.items()}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True, help='policy_cell_metrics.csv')
    parser.add_argument('--out', type=Path, required=True, help='directory for derived CSVs')
    parser.add_argument('--tex', type=Path, help='optional LaTeX table fragment')
    args = parser.parse_args()
    print(build(args.input, args.out, args.tex))
