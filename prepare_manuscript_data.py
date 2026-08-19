# SPDX-License-Identifier: MIT
"""Convert raw solver outputs into the CSV layout used by the manuscript."""

from __future__ import annotations

import csv
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "Results"
OUTPUT = RESULTS / "manuscript_data"


def copy_if_present(source_name: str, target_name: str | None = None) -> None:
    source = RESULTS / source_name
    if not source.exists():
        print(f"skip (missing): {source.relative_to(ROOT)}")
        return
    target = OUTPUT / (target_name or source.name)
    shutil.copyfile(source, target)
    print(f"wrote: {target.relative_to(ROOT)}")


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def write_rows(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote: {path.relative_to(ROOT)}")


def prepare_minimal_toll() -> None:
    source = RESULTS / "siouxfalls_min_rev_toll_lambda_pc_grid.csv"
    if not source.exists():
        print(f"skip (missing): {source.relative_to(ROOT)}")
        return

    rows = read_rows(source)
    selected_lambdas = {0.0, 2.0, 4.0, 6.0, 8.0, 10.0}
    selected_pc = {0.0, 0.2, 0.4, 0.6, 0.8, 1.0}
    rows = [
        row
        for row in rows
        if float(row["lambda"]) in selected_lambdas
        and float(row["p_c"]) in selected_pc
    ]
    rows.sort(key=lambda row: (float(row["lambda"]), float(row["p_c"])))
    shutil.copyfile(source, OUTPUT / source.name)
    print(f"wrote: {(OUTPUT / source.name).relative_to(ROOT)}")

    pc_columns = [(0.0, "p0"), (0.2, "p02"), (0.4, "p04"), (0.6, "p06"), (0.8, "p08"), (1.0, "p1")]
    by_key = {(float(row["lambda"]), float(row["p_c"])): row for row in rows}
    wide_rows: list[dict[str, object]] = []
    for lambda_value in sorted(selected_lambdas):
        wide_row: dict[str, object] = {"lambda": lambda_value}
        for pc, column in pc_columns:
            wide_row[column] = float(by_key[(lambda_value, pc)]["toll_revenue"]) / 1e9
        wide_rows.append(wide_row)
    write_rows(
        OUTPUT / "siouxfalls_min_rev_toll_lambda_pc_grid_wide.csv",
        ["lambda", *[column for _, column in pc_columns]],
        wide_rows,
    )

    attention_rows = [
        {
            "lambda": float(row["lambda"]),
            "p_c": float(row["p_c"]),
            "info_amount": float(row["info_amount"]),
        }
        for row in rows
    ]
    attention_rows.sort(key=lambda row: (float(row["p_c"]), float(row["lambda"])))
    write_rows(
        OUTPUT / "siouxfalls_min_rev_attention_by_p.csv",
        ["lambda", "p_c", "info_amount"],
        attention_rows,
    )


def prepare_relaxed_toll(pc_tag: str) -> None:
    paths = {
        lambda_value: RESULTS / f"siouxfalls_relaxed_p{pc_tag}_lambda{lambda_value}.csv"
        for lambda_value in ("1", "6")
    }
    if any(not path.exists() for path in paths.values()):
        for path in paths.values():
            if not path.exists():
                print(f"skip (missing): {path.relative_to(ROOT)}")
        return

    data = {lambda_value: read_rows(path) for lambda_value, path in paths.items()}
    indexed = {
        lambda_value: {float(row["vstar_relaxation"]): row for row in rows}
        for lambda_value, rows in data.items()
    }
    relaxations = sorted(set(indexed["1"]) & set(indexed["6"]))
    rows: list[dict[str, object]] = []
    for relaxation in relaxations:
        lambda_one = indexed["1"][relaxation]
        lambda_six = indexed["6"][relaxation]
        rows.append(
            {
                "vstar_relaxation": relaxation,
                "rev_lam1": float(lambda_one["toll_revenue"]) / 1e9,
                "rev_lam6": float(lambda_six["toll_revenue"]) / 1e9,
                "tett_lam1": float(lambda_one["ue_TETT"]),
                "tett_lam6": float(lambda_six["ue_TETT"]),
            }
        )
    write_rows(
        OUTPUT / f"siouxfalls_approx_v_toll_revenue_ue_p{pc_tag}_wide.csv",
        ["vstar_relaxation", "rev_lam1", "rev_lam6", "tett_lam1", "tett_lam6"],
        rows,
    )


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    copy_if_present("tett_lambda_pc_data_sorted_case1.csv", "tett_lambda_pc_data.csv")
    copy_if_present("tett_lambda_pc_data_sorted_case2.csv")
    copy_if_present("tett_lambda_pc_data_sorted_siouxfalls.csv")
    copy_if_present("siouxfalls_ue_badprob_sweep.csv")
    copy_if_present("siouxfalls_ue_badprob_sweep_fine.csv")
    prepare_minimal_toll()
    prepare_relaxed_toll("02")
    prepare_relaxed_toll("08")


if __name__ == "__main__":
    main()
