# SPDX-License-Identifier: MIT
import argparse
import csv
from pathlib import Path
import subprocess
import sys

import pandas as pd

from braess_common import build_state_links, read_tntp_net


def parse_float_list(text: str) -> list[float]:
    return [float(x.strip()) for x in text.split(',') if x.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Run Braess Case 1/2 and export TETT(lambda, p_c) table.'
    )
    parser.add_argument('--case', choices=['1', '2'], default='1')
    parser.add_argument('--lambdas', default='0,1,2,3,4,5,6,7,8,9,10,11,12,13')
    parser.add_argument('--p-c', default='0,0.2,0.4,0.8,1.0')
    parser.add_argument('--max-iter', default='5000')
    parser.add_argument('--tolerance', default='1e-10')
    parser.add_argument('--prob-34-state0', type=float, default=0.8)
    parser.add_argument('--state1-34-fftt', type=float, default=1000.0)
    parser.add_argument('--state1-34-b', type=float, default=1.0)
    parser.add_argument('--state1-34-power', type=float, default=1.0)
    args = parser.parse_args()

    workspace = Path(__file__).resolve().parents[1]
    code_dir = Path(__file__).resolve().parent
    case_name = f'case{args.case}'
    solver_script = code_dir / f'BraessCase{args.case}.py'
    tmp_csv = workspace / 'Results' / f'tett_pc_raw_{case_name}.csv'
    latex_csv = workspace / 'Results' / f'tett_lambda_pc_data_{case_name}.csv'
    sorted_csv = workspace / 'Results' / f'tett_lambda_pc_data_sorted_{case_name}.csv'

    lambda_values = parse_float_list(args.lambdas)
    p_c_values = parse_float_list(args.p_c)
    lambda_str = ','.join(str(v) for v in lambda_values)
    pc_str = ','.join(str(v) for v in p_c_values)

    cmd = [
        sys.executable,
        str(solver_script),
        '--lambdas', lambda_str,
        '--p-c', pc_str,
        '--max-iter', str(args.max_iter),
        '--tolerance', str(args.tolerance),
        '--prob-34-state0', str(args.prob_34_state0),
        '--state1-34-fftt', str(args.state1_34_fftt),
        '--state1-34-b', str(args.state1_34_b),
        '--state1-34-power', str(args.state1_34_power),
        '--output', str(tmp_csv),
    ]

    print(f'Running BFW solver for Case {args.case} ...')
    res = subprocess.run(cmd, cwd=str(workspace), capture_output=True, text=True)
    print('returncode=', res.returncode)
    print(res.stdout)
    print(res.stderr)

    if res.returncode != 0:
        raise SystemExit(f'BraessCase{args.case}.py failed')

    raw_links, _ = read_tntp_net(
        workspace
        / 'Input'
        / 'TransportationNetworks-master'
        / 'Braess-Example'
        / 'Braess_net.tntp'
    )

    deterministic_overrides = None
    if args.case == '2':
        from BraessCase2 import CASE2_OVERRIDES  # Keep Case 2 TETT aligned with solver.

        deterministic_overrides = CASE2_OVERRIDES

    state_links = build_state_links(
        raw_links,
        prob_34_good=args.prob_34_state0,
        bad_fftt=args.state1_34_fftt,
        bad_b=args.state1_34_b,
        bad_power=args.state1_34_power,
        deterministic_overrides=deterministic_overrides,
    )

    latex_csv.parent.mkdir(parents=True, exist_ok=True)

    with tmp_csv.open() as f_in, latex_csv.open('w', newline='') as f_out:
        reader = csv.DictReader(f_in)
        writer = csv.writer(f_out)
        writer.writerow(['lambda', 'p_c', 'TETT'])

        for row in reader:
            lam = float(row['lambda'])
            pc = float(row['p_c'])

            tett = 0.0
            for link in state_links:
                x = float(row[f'x_{link.key}'])
                tett += x * link.time(x)

            writer.writerow([lam, pc, tett])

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
