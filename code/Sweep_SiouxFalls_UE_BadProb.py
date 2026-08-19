# SPDX-License-Identifier: MIT
import argparse
import csv
from pathlib import Path
import subprocess
import sys


def parse_float_list(text: str) -> list[float]:
    return [float(x.strip()) for x in text.split(',') if x.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            'Sweep SiouxFalls UE by bad-state probability with fixed '
            'expected capacity loss: prob_bad * (1 - bad_capacity_multiplier) = target.'
        )
    )
    parser.add_argument('--network-dir', default=None)
    parser.add_argument('--p-c', type=float, default=0.2)
    parser.add_argument('--lambdas', default='0,1,2,3,4,5,6,7,8,9,10,11,12,13,14')
    parser.add_argument('--bad-probs', default='0.1,0.12,0.14,0.16,0.18')
    parser.add_argument('--target-bad-capacity-share', type=float, default=0.05)
    parser.add_argument('--max-iter', type=int, default=500)
    parser.add_argument('--tolerance', type=float, default=1e-8)
    parser.add_argument('--output', default='Results/siouxfalls_ue_badprob_sweep.csv')
    args = parser.parse_args()

    if not 0.0 <= args.p_c <= 1.0:
        raise ValueError('--p-c must be in [0, 1]')

    bad_probs = parse_float_list(args.bad_probs)
    if not bad_probs:
        raise ValueError('--bad-probs must contain at least one value')
    lambda_values = parse_float_list(args.lambdas)
    if not lambda_values:
        raise ValueError('--lambdas must contain at least one value')
    lambda_str = ','.join(str(v) for v in lambda_values)

    workspace = Path(__file__).resolve().parents[1]
    code_dir = Path(__file__).resolve().parent
    solver_script = code_dir / 'SiouxFalls.py'
    output_path = workspace / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, float | int | str | bool]] = []

    for bad_prob in bad_probs:
        if not 0.0 < bad_prob < 1.0:
            raise ValueError(f'Each bad probability must be in (0, 1), got {bad_prob}')

        prob_good = 1.0 - bad_prob
        # Keep expected capacity loss constant: bad_prob*(1 - multiplier) = target
        bad_capacity_multiplier = 1.0 - args.target_bad_capacity_share / bad_prob
        if bad_capacity_multiplier < 0.0:
            raise ValueError(
                f'bad_prob={bad_prob} is too small for target loss share '
                f'{args.target_bad_capacity_share}: multiplier would be {bad_capacity_multiplier:.4f} < 0'
            )

        tmp_output = workspace / 'Results' / f'siouxfalls_ue_badprob_{bad_prob:.3f}.csv'

        cmd = [
            sys.executable,
            str(solver_script),
            '--lambdas', lambda_str,
            '--p-c', str(args.p_c),
            '--prob-good', str(prob_good),
            '--bad-capacity-multiplier', str(bad_capacity_multiplier),
            '--max-iter', str(args.max_iter),
            '--tolerance', str(args.tolerance),
            '--output', str(tmp_output),
        ]
        if args.network_dir:
            cmd += ['--network-dir', str(args.network_dir)]

        print(
            f'Running bad_prob={bad_prob:g}, prob_good={prob_good:g}, '
            f'bad_capacity_multiplier={bad_capacity_multiplier:g} ...'
        )
        res = subprocess.run(cmd, cwd=str(workspace), capture_output=True, text=True)
        print('  returncode=', res.returncode)
        if res.returncode != 0:
            print(res.stdout)
            print(res.stderr)
            raise SystemExit(f'SiouxFalls.py failed for bad_prob={bad_prob:g}')

        with tmp_output.open() as f_in:
            reader = csv.DictReader(f_in)
            for result_row in reader:
                lambda_value = float(result_row['lambda'])
                total_mbar = float(result_row['total_mbar'])
                rows.append(
                    {
                        'p_c': args.p_c,
                        'lambda': lambda_value,
                        'prob_bad': bad_prob,
                        'prob_good': prob_good,
                        'bad_capacity_multiplier': bad_capacity_multiplier,
                        'expected_capacity_loss_share': bad_prob * (1.0 - bad_capacity_multiplier),
                        'objective': float(result_row['objective']),
                        'TETT': float(result_row['TETT']),
                        'total_mbar': total_mbar,
                        'total_attentional_cost': lambda_value * total_mbar,
                        'relative_gap': float(result_row['relative_gap']),
                        'iterations': int(float(result_row['iterations'])),
                    }
                )

    rows.sort(key=lambda r: (float(r['prob_bad']), float(r['lambda'])))

    with output_path.open('w', newline='') as f_out:
        fieldnames = [
            'p_c',
            'lambda',
            'prob_bad',
            'prob_good',
            'bad_capacity_multiplier',
            'expected_capacity_loss_share',
            'objective',
            'TETT',
            'total_mbar',
            'total_attentional_cost',
            'relative_gap',
            'iterations',
        ]
        writer = csv.DictWriter(f_out, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    print(f'Saved UE sweep results to {output_path}')


if __name__ == '__main__':
    main()
