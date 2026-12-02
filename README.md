# Nonogram Solver

[![make.fun bounty](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![make.fun rank](https://make.fun/badge/nonogram-solver-01-run-20261202/sundalamoonron-ux/nonogram-solver/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard)
[![make.fun reward](https://make.fun/badge/nonogram-solver-01-run-20261202/sundalamoonron-ux/nonogram-solver/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard)

An entry for make.fun's [Build the best nonogram solver](https://make.fun/bounty/nonogram-solver-01-run-20261202) bounty ($150).

## What it does

`main.ts` (Node 22, no dependencies) answers all 10 nonograms of a set in
one run: it reads `/input/<id>/puzzle.txt` and writes
`/output/<id>/solution.txt` (`#` filled, `.` empty). Deterministic: two runs
write identical bytes, and all work is bounded by node/trial budgets, never
by the clock.

## Method

- **Exact line solving** by forward/backward dynamic programming: every
  placement of a line's blocks consistent with the known cells is
  considered, so a cell filled in all of them is filled and one empty in
  all of them is emptied. Propagated over rows and columns to a fixed
  point (matches the kit's reference line solver cell-for-cell).
- **Single-cell probing**: every unknown cell is tried filled and empty;
  a value that contradicts is ruled out (the other trial's whole grid is
  kept) and cells both trials agree on are fixed. Runs near the search
  root, where it pays.
- **Depth-first search**: branches on the line with the fewest unknown
  cells — on its placements when there are few of them, otherwise on one
  of its cells — with deterministic work budgets per puzzle (sized by
  puzzle, so the whole set finishes in ~11 s locally, far inside the
  60 s wall).

## Local results (practice set)

| | |
|---|---|
| Practice score | **600,000 / 1,000,000** (6 of 10 puzzles solved: i001–i006) |
| House baseline (line-guess) | 200,000 (i001, i003 only) |
| Full-set wall time | ~11 s locally (limit 60 s) |
| Determinism | two runs byte-identical |
| Fresh random sets (kit generator) | 6/10 on each of two sets |

The four 60–70 puzzles stay unsolved: after propagation their lines still
have 100,000+ consistent placements each, so placement branching is
infeasible and single-cell probing fixes ~1 cell per pass. The entry
answers them with a valid-format partial grid instead of blowing the wall.

## Run

```sh
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```
