# All experiments

All results in `results/`, `tables/` and `figures/` come from these steps. Running a step again overwrites the stored results.

## Setup
Python 3.12 with numpy, scipy (HiGHS), pandas and matplotlib. Tested on one Windows laptop with 16 threads and 32 GB of memory. No GPU is used, no data are downloaded.

## Checks (run in `src`)
    python test_core.py 0 30
    python test_cont.py 0 100
    python test_generic.py 0 100
    python test_vertices.py
    python test_jump.py
    python test_hard.py 0 12
    python test_sample.py 1 6 .6
    python test_joint.py 0 60
    python test_two.py
    python test_protocol.py know
    python test_protocol.py chain
    python test_protocol.py bounded 0
    python test_protocol.py tight

## Experiments (create `results/` and `figures/` next to `src/`)
1. `python exp_t3.py main 0 4 3,4,5 15`, and the same with 1, 2, 3 in place of 0 (four parts)
2. `python find_jump.py KIND OBJ A B > results/jump_KIND_OBJ_A.jsonl` with KIND in 1, 2, 3, 5, 9, 20, 50, 200, real, OBJ in min, sum, and seeds A to B
3. `python curves.py chicken` and the same with cycle, twins, small
4. `python exp_more.py NAME 0 1` with NAME in unknown, unequal, together, three, large (needs the output of step 1; up to an hour each)
5. `python exp_round2.py joint 0 1` (losses that occur together, with upper bounds), `python exp_round2.py mixed 0 1` and `python exp_round2.py mixedint 0 1` (three players against the best Nash equilibrium, pure or mixed; the second is a stronger search for integer payoffs), `python exp_round2.py gap 0 1` (the runs of step 1 that stopped at 400 nodes, again with 4,000). The last two numbers are part and number of parts, for parallel runs; `gap_tail.py` works through the same list from the end. About 30 core hours in total
6. `python exp_enum.py 2 2 5 min 0 7` with objective min or sum and part 0 to 6 of 7; the same with `2 2 2`, `2 2 3`, `2 2 4` and `2 3 2`; then `python table_enum.py` (complete enumeration of small games, `enum`; about 20 minutes with 7 processes)
7. `python exp_channel.py theory` (20,000 random checks of the closed formulas) and `python exp_channel.py grid`, then `python table_channel.py` (`channel`); `python exp_nsend.py` (the closed formulas for 2 to 6 senders)
8. `python exp_three_exact.py run 0 4` and `python exp_three_exact.py nash 0 4`, both with parts 0 to 3, then `python exp_three_exact.py sum` and `python table_three_exact.py` (three players with two actions, with a certified gap; `three_exact`)
9. `python recheck_lp.py run 0 7` with parts 0 to 6, then `python recheck_lp.py sum` (all runs of step 1 again, with other solver settings whenever a linear program stops for numerical reasons)
10. `python informed.py run 0 6` with parts 0 to 5, then `python informed.py sum` and `python table_informed.py` (a mediator who knows which messages will be lost, on the games of step 1; `known`)
11. `python analyse.py` (tables, numbers, `figures/fig2_results`), `python analyse_more.py`, then `python analyse_round2.py`, `python fig1.py` and `python fig_flow.py` (`figures/fig3_flow`; its icons are not included)

`style_tables.py` adds the row colours and marks the best values of the finished tables; it changes no number.
