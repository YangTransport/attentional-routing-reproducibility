# SPDX-License-Identifier: MIT
import argparse
import csv
from pathlib import Path
import subprocess
import sys

import pandas as pd


def parse_float_list(text: str) -> list[float]:
    return [float(x.strip()) for x in text.split(',') if x.strip()]


def validate_p_c_values(p_c_values: list[float]) -> None:
    invalid = [v for v in p_c_values if not 0.0 <= v <= 1.0]
    if invalid:
        raise ValueError(
            "Each p_c value must be in [0, 1]. "
            f"Invalid values: {invalid}. "
            "If you intended percentages, divide by 100 first (e.g., 20% -> 0.2)."
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Run SiouxFalls and export TETT(lambda, p_c) table.'
    )
    parser.add_argument('--lambdas', default='0,1,2,3,4,5,6,7,8,9,10,11,12,13')
    parser.add_argument('--p-c', default='0,0.2,0.4,0.8,1.0')
    parser.add_argument('--max-iter', default='500')
    parser.add_argument('--tolerance', default='1e-8')
    parser.add_argument('--prob-good', type=float, default=0.9)
    parser.add_argument('--bad-capacity-multiplier', type=float, default=0.5)
    args = parser.parse_args()

    workspace = Path(__file__).resolve().parents[1]
    code_dir = Path(__file__).resolve().parent
    tmp_csv = workspace / 'Results' / 'tett_siouxfalls_raw.csv'
    latex_csv = workspace / 'Results' / 'tett_lambda_pc_data_siouxfalls.csv'
    sorted_csv = workspace / 'Results' / 'tett_lambda_pc_data_sorted_siouxfalls.csv'

    lambda_values = parse_float_list(args.lambdas)
    p_c_values = parse_float_list(args.p_c)
    validate_p_c_values(p_c_values)
    lambda_str = ','.join(str(v) for v in lambda_values)
    pc_str = ','.join(str(v) for v in p_c_values)

    cmd = [
        sys.executable,
        str(code_dir / 'SiouxFalls.py'),
        '--lambdas', lambda_str,
        '--p-c', pc_str,
        '--max-iter', str(args.max_iter),
        '--tolerance', str(args.tolerance),
        '--prob-good', str(args.prob_good),
        '--bad-capacity-multiplier', str(args.bad_capacity_multiplier),
        '--output', str(tmp_csv),
    ]

    print('Running BFW solver for SiouxFalls ...')
    res = subprocess.run(cmd, cwd=str(workspace), capture_output=True, text=True)
    print('returncode=', res.returncode)
    print(res.stdout)
    print(res.stderr)

    if res.returncode != 0:
        raise SystemExit('SiouxFalls.py failed')

    latex_csv.parent.mkdir(parents=True, exist_ok=True)

    with tmp_csv.open() as f_in, latex_csv.open('w', newline='') as f_out:
        reader = csv.DictReader(f_in)
        writer = csv.writer(f_out)
        writer.writerow(['lambda', 'p_c', 'TETT', 'total_mbar'])

        for row in reader:
            lam = float(row['lambda'])
            pc = float(row['p_c'])
            tett = float(row['TETT'])
            total_mbar = float(row['total_mbar'])
            writer.writerow([lam, pc, tett, total_mbar])

    print(f'Saved LaTeX plot data to {latex_csv}')

    try:
        df = pd.read_csv(latex_csv)
        df = df.sort_values(['p_c', 'lambda'])
        df.to_csv(sorted_csv, index=False)
        print(f'Saved sorted plot data to {sorted_csv}')
    except Exception as e:
        print(f'Warning: Failed to sort and save - {e}')


if __name__ == '__main__':
    main()
