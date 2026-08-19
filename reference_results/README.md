# Archived manuscript results

These files are immutable reference outputs from the manuscript version dated
August 19, 2026. New runs belong in `../Results/`.

| File | Contents |
| --- | --- |
| `tett_lambda_pc_data.csv` | Braess Case 1 equilibrium total expected travel time |
| `tett_lambda_pc_data_sorted_case2.csv` | Braess Case 2 equilibrium total expected travel time |
| `tett_lambda_pc_data_sorted_siouxfalls.csv` | Sioux Falls equilibrium travel time and information amount |
| `siouxfalls_ue_badprob_sweep.csv` | Sioux Falls coarse disruption-probability grid (`0.1` to `0.5`) |
| `siouxfalls_ue_badprob_sweep_fine.csv` | Sioux Falls fine disruption-probability grid (`0.10` to `0.18`) |
| `siouxfalls_min_rev_toll_lambda_pc_grid.csv` | Full minimal-revenue anonymous-toll output, including link-state tolls |
| `siouxfalls_min_rev_toll_lambda_pc_grid_wide.csv` | Plot-ready toll revenue by attentional cost and AV penetration |
| `siouxfalls_min_rev_attention_by_p.csv` | Plot-ready information amount under minimal-revenue tolls |
| `siouxfalls_approx_v_toll_revenue_ue_p02_wide.csv` | Relaxed-SO revenue and equilibrium travel time for `p=0.2` |
| `siouxfalls_approx_v_toll_revenue_ue_p08_wide.csv` | Relaxed-SO revenue and equilibrium travel time for `p=0.8` |
| `siouxfalls_so_bfw_tol1e-7.csv` | Validated SO link-flow cache used by the toll experiments |

The manuscript source uses the name `siouxfalls_ue_badprob_sweep 2.csv` for the
fine probability grid. It is renamed here to remove the embedded space; the
numerical contents are unchanged.
