// Nonogram solver for make.fun "Build the best nonogram solver"
// (nonogram-solver-01-run-20261202). One program answers all 10 puzzles of a
// set in a single run, within one 60 s wall budget, deterministically.
//
// Method: exact line solving by forward/backward dynamic programming
// (every placement of a line's blocks consistent with the known cells is
// considered; a cell filled in all of them is filled, empty in all of them
// is emptied), propagated over rows and columns to a fixed point, then
// depth-first search that branches on the line with the fewest consistent
// placements, trying each placement in turn. No clock, no randomness, no
// I/O outside /input and /output: two runs write identical bytes.
//
// Usage (as graded): node /bot/main.ts reads /input/<id>/puzzle.txt and
// writes /output/<id>/solution.txt. Locally the same with env overrides:
//   MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = -1;
const EMPTY = 0;
const FILLED = 1;

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Work budgets, counted in search nodes and probing trials (never in
// seconds, so the run is deterministic). A puzzle that exhausts its
// budget is answered with its best partial grid instead of blowing the
// 60 s wall for the whole set. Budgets are sized by puzzle: the 60-70
// puzzles are orders of magnitude harder per unit of work (their lines
// have hundreds of thousands of placements), so they get a small
// lottery budget while the small and medium ones get enough to finish.
function budgetsFor(p: Puzzle): { nodes: number; trials: number } {
  const cells = p.width * p.height;
  if (cells <= 2500) return { nodes: 1000, trials: 20000 };
  return { nodes: 100, trials: 8000 };
}
// Probing runs only at shallow search depths: deeper nodes have few
// unknowns left and probing there costs more than it saves.
const PROBE_MAX_DEPTH = 2;
// Probing passes per settle call.
const PROBE_MAX_PASSES = 3;
// Only branch on a line's placements while there are this few of them;
// above it, branch on one cell of the most constrained line instead.
const ENUM_LIMIT = 64;
const COUNT_CAP = ENUM_LIMIT + 1;

type Puzzle = {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
  grid: Int8Array; // UNKNOWN / EMPTY / FILLED, row-major
};

function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n');
  while (lines.length > 0 && lines[lines.length - 1]!.trim() === '') lines.pop();
  const [width, height] = lines[0]!.trim().split(/\s+/).map(Number);
  const clue = (s: string): number[] => {
    const t = s.trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let r = 0; r < height!; r++) rows.push(clue(lines[1 + r]!));
  for (let c = 0; c < width!; c++) cols.push(clue(lines[1 + height! + c]!));
  return {
    width: width!,
    height: height!,
    rows,
    cols,
    grid: new Int8Array(width! * height!).fill(UNKNOWN),
  };
}

// Exact line solver: forward/backward DP over a line's block placements.
// Scratch buffers are allocated once per puzzle and reused for every line.
class LineSolver {
  pref: Uint8Array;
  suff: Uint8Array;
  cnt: Int32Array;
  eP: Int32Array;
  fP: Int32Array;
  canFill: Uint8Array;
  canEmpty: Uint8Array;
  lineChanged = false;

  constructor(maxK: number, maxN: number) {
    const w = maxN + 1;
    this.pref = new Uint8Array((maxK + 1) * w);
    this.suff = new Uint8Array((maxK + 1) * w);
    this.cnt = new Int32Array((maxK + 1) * w);
    this.eP = new Int32Array(maxN + 1);
    this.fP = new Int32Array(maxN + 1);
    this.canFill = new Uint8Array(maxN);
    this.canEmpty = new Uint8Array(maxN);
  }

  // Prefix sums of EMPTY / FILLED over `cells` (length n).
  prepare(cells: Int8Array, n: number): void {
    const eP = this.eP;
    const fP = this.fP;
    eP[0] = 0;
    fP[0] = 0;
    for (let i = 0; i < n; i++) {
      eP[i + 1] = eP[i]! + (cells[i] === EMPTY ? 1 : 0);
      fP[i + 1] = fP[i]! + (cells[i] === FILLED ? 1 : 0);
    }
  }

  noEmpty(s: number, e: number): boolean {
    return this.eP[e]! - this.eP[s]! === 0;
  }

  noFilled(s: number, e: number): boolean {
    return this.fP[e]! - this.fP[s]! === 0;
  }

  // Solve one line in place. Returns 0 ok, 1 contradiction.
  // Sets lineChanged when a cell was decided.
  solve(clue: number[], cells: Int8Array, n: number): number {
    const k = clue.length;
    const w = n + 1;
    const pref = this.pref;
    const suff = this.suff;
    this.prepare(cells, n);
    // pref[j][i]: first j blocks fit in cells [0..i), trailing cells empty-able.
    for (let i = 0; i <= n; i++) pref[i] = this.noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const bj = clue[j - 1]!;
      const row = j * w;
      const prev = (j - 1) * w;
      pref[row] = 0;
      for (let i = 1; i <= n; i++) {
        let v = 0;
        if (cells[i - 1] !== FILLED && pref[row + i - 1]) v = 1;
        else {
          const s = i - bj;
          if (s >= 0 && this.noEmpty(s, i)) {
            if (s === 0) {
              if (j === 1) v = 1;
            } else if (cells[s - 1] !== FILLED && pref[prev + s - 1]) v = 1;
          }
        }
        pref[row + i] = v;
      }
    }
    if (!pref[k * w + n]) return 1;
    // suff[j][i]: blocks j..k-1 fit in cells [i..n), leading cells empty-able.
    for (let i = 0; i <= n; i++) suff[k * w + i] = this.noFilled(i, n) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const bj = clue[j]!;
      const row = j * w;
      const next = (j + 1) * w;
      suff[row + n] = 0;
      for (let i = n - 1; i >= 0; i--) {
        let v = 0;
        if (cells[i] !== FILLED && suff[row + i + 1]) v = 1;
        else {
          const e = i + bj;
          if (e <= n && this.noEmpty(i, e)) {
            if (e === n) {
              if (j === k - 1) v = 1;
            } else if (cells[e] !== FILLED && suff[next + e + 1]) v = 1;
          }
        }
        suff[row + i] = v;
      }
    }
    // A cell can be filled iff some block can cover it in a feasible placement.
    const canFill = this.canFill;
    const canEmpty = this.canEmpty;
    canFill.fill(0, 0, n);
    canEmpty.fill(0, 0, n);
    for (let j = 0; j < k; j++) {
      const bj = clue[j]!;
      const prow = j * w;
      const nrow = (j + 1) * w;
      for (let s = 0; s + bj <= n; s++) {
        const e = s + bj;
        if (!this.noEmpty(s, e)) continue;
        let beforeOK: boolean;
        if (s === 0) beforeOK = j === 0;
        else beforeOK = cells[s - 1] !== FILLED && pref[prow + s - 1] === 1;
        if (!beforeOK) continue;
        let afterOK: boolean;
        if (e === n) afterOK = j === k - 1;
        else afterOK = cells[e] !== FILLED && suff[nrow + e + 1] === 1;
        if (!afterOK) continue;
        for (let t = s; t < e; t++) canFill[t] = 1;
      }
    }
    // A cell can be empty iff the blocks split around it feasibly.
    for (let j = 0; j <= k; j++) {
      const prow = j * w;
      for (let i = 0; i < n; i++) {
        if (cells[i] !== FILLED && pref[prow + i] === 1 && suff[prow + i + 1] === 1) {
          canEmpty[i] = 1;
        }
      }
    }
    this.lineChanged = false;
    for (let i = 0; i < n; i++) {
      const c = cells[i]!;
      if (c === UNKNOWN) {
        const f = canFill[i]!;
        const e = canEmpty[i]!;
        if (f && !e) {
          cells[i] = FILLED;
          this.lineChanged = true;
        } else if (e && !f) {
          cells[i] = EMPTY;
          this.lineChanged = true;
        } else if (!f && !e) {
          return 1;
        }
      } else if (c === FILLED) {
        if (!canFill[i]) return 1;
      } else if (!canEmpty[i]) {
        return 1;
      }
    }
    return 0;
  }

  // Number of placements of `clue` consistent with `cells`, capped at `cap`.
  count(clue: number[], cells: Int8Array, n: number, cap: number): number {
    const k = clue.length;
    const w = n + 1;
    const cnt = this.cnt;
    this.prepare(cells, n);
    for (let i = 0; i <= n; i++) cnt[i] = this.noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const bj = clue[j - 1]!;
      const row = j * w;
      const prev = (j - 1) * w;
      cnt[row] = 0;
      for (let i = 1; i <= n; i++) {
        let v = 0;
        if (cells[i - 1] !== FILLED) v += cnt[row + i - 1]!;
        const s = i - bj;
        if (s >= 0 && this.noEmpty(s, i)) {
          if (s === 0) {
            if (j === 1) v += 1;
          } else if (cells[s - 1] !== FILLED) {
            v += cnt[prev + s - 1]!;
          }
        }
        cnt[row + i] = v > cap ? cap : v;
      }
    }
    return cnt[k * w + n]!;
  }

  // Every placement of `clue` consistent with `cells`, as block start lists.
  // Call only when count() says there are few of them.
  enumerate(clue: number[], cells: Int8Array, n: number): number[][] {
    const k = clue.length;
    const out: number[][] = [];
    const starts = new Array<number>(k);
    const sufLen = new Array<number>(k + 1).fill(0);
    for (let j = k - 1; j >= 0; j--) sufLen[j] = sufLen[j + 1]! + clue[j]!;
    this.prepare(cells, n);
    const rec = (j: number, prevEnd: number): void => {
      if (j === k) {
        out.push(starts.slice());
        return;
      }
      const lo = j === 0 ? 0 : prevEnd + 1;
      const maxStart = n - (sufLen[j]! + (k - 1 - j));
      for (let s = lo; s <= maxStart; s++) {
        const e = s + clue[j]!;
        if (!this.noEmpty(s, e)) continue;
        if (!this.noFilled(prevEnd, s)) continue;
        if (j === k - 1 && !this.noFilled(e, n)) continue;
        starts[j] = s;
        rec(j + 1, e);
      }
    };
    rec(0, 0);
    return out;
  }
}

// Propagation + search over one puzzle. Lines are indexed 0..H-1 for rows
// and H..H+W-1 for columns. A work queue holds dirty lines; known-cell
// counts per line let solved lines skip the DP entirely.
class Solver {
  p: Puzzle;
  ls: LineSolver;
  buf: Int8Array;
  queue: number[];
  qHead: number;
  inQueue: Uint8Array;
  rowKnown: Int32Array;
  colKnown: Int32Array;
  nodesLeft: number;
  trialsLeft: number;

  constructor(p: Puzzle, nodes: number, trials: number) {
    this.p = p;
    let maxK = 0;
    for (const c of p.rows) maxK = Math.max(maxK, c.length);
    for (const c of p.cols) maxK = Math.max(maxK, c.length);
    this.ls = new LineSolver(maxK, Math.max(p.width, p.height));
    this.buf = new Int8Array(Math.max(p.width, p.height));
    this.queue = [];
    this.qHead = 0;
    this.inQueue = new Uint8Array(p.height + p.width);
    this.rowKnown = new Int32Array(p.height);
    this.colKnown = new Int32Array(p.width);
    this.nodesLeft = nodes;
    this.trialsLeft = trials;
    this.seedAll();
  }

  lineKnown(li: number): boolean {
    return li < this.p.height
      ? this.rowKnown[li] === this.p.width
      : this.colKnown[li - this.p.height] === this.p.height;
  }

  markDirty(li: number): void {
    if (!this.inQueue[li]) {
      this.inQueue[li] = 1;
      this.queue.push(li);
    }
  }

  seedAll(): void {
    this.queue.length = 0;
    this.qHead = 0;
    this.inQueue.fill(0);
    const total = this.p.height + this.p.width;
    for (let li = 0; li < total; li++) {
      if (!this.lineKnown(li)) this.markDirty(li);
    }
  }

  // The grid was restored to a state propagate() had already brought to a
  // fixed point, so no line needs re-solving: drop the whole queue.
  clearQueue(): void {
    this.queue.length = 0;
    this.qHead = 0;
    this.inQueue.fill(0);
  }

  readLine(li: number): { clue: number[]; n: number } {
    const p = this.p;
    const buf = this.buf;
    if (li < p.height) {
      const base = li * p.width;
      for (let c = 0; c < p.width; c++) buf[c] = p.grid[base + c]!;
      return { clue: p.rows[li]!, n: p.width };
    }
    const c = li - p.height;
    for (let r = 0; r < p.height; r++) buf[r] = p.grid[r * p.width + c]!;
    return { clue: p.cols[c]!, n: p.height };
  }

  // Write the solved line buffer back; returns the grid indexes that changed.
  writeLine(li: number, n: number): number[] {
    const p = this.p;
    const buf = this.buf;
    const changed: number[] = [];
    if (li < p.height) {
      const base = li * p.width;
      for (let c = 0; c < n; c++) {
        if (buf[c] !== p.grid[base + c]) {
          p.grid[base + c] = buf[c]!;
          changed.push(base + c);
          if (buf[c] !== UNKNOWN) {
            this.rowKnown[li]!++;
            this.colKnown[c]!++;
          }
        }
      }
    } else {
      const c = li - p.height;
      for (let r = 0; r < n; r++) {
        const idx = r * p.width + c;
        if (buf[r] !== p.grid[idx]) {
          p.grid[idx] = buf[r]!;
          changed.push(idx);
          if (buf[r] !== UNKNOWN) {
            this.colKnown[c]!++;
            this.rowKnown[r]!++;
          }
        }
      }
    }
    return changed;
  }

  // Propagate to a fixed point. Returns 0 solved, 1 stuck, 2 contradiction.
  propagate(): number {
    const p = this.p;
    const H = p.height;
    const W = p.width;
    while (this.qHead < this.queue.length) {
      const li = this.queue[this.qHead++]!;
      this.inQueue[li] = 0;
      if (this.lineKnown(li)) continue;
      const { clue, n } = this.readLine(li);
      const r = this.ls.solve(clue, this.buf, n);
      if (r === 1) return 2;
      if (!this.ls.lineChanged) continue;
      const changed = this.writeLine(li, n);
      for (const idx of changed) {
        const rr = Math.floor(idx / W);
        const cc = idx % W;
        if (li < H) this.markDirty(H + cc);
        else this.markDirty(rr);
      }
    }
    this.queue.length = 0;
    this.qHead = 0;
    for (let i = 0; i < p.grid.length; i++) {
      if (p.grid[i] === UNKNOWN) return 1;
    }
    return 0;
  }

  // Set one cell directly (queue must be cleared first): updates the
  // known counts and marks its row and column dirty.
  setCell(idx: number, value: number): void {
    const p = this.p;
    p.grid[idx] = value;
    this.rowKnown[Math.floor(idx / p.width)]!++;
    this.colKnown[idx % p.width]!++;
    this.markDirty(Math.floor(idx / p.width));
    this.markDirty(p.height + (idx % p.width));
  }

  // One probing trial: set a cell and propagate from its row and column.
  // The caller snapshots the grid first. Returns 0 solved, 1 stuck,
  // 2 contradiction. Counts against the deterministic trial budget.
  trialCell(idx: number, value: number): number {
    if (this.trialsLeft-- <= 0) return 1;
    this.clearQueue();
    this.setCell(idx, value);
    return this.propagate();
  }

  // Full single-cell probing to a fixed point, starting from a propagated
  // grid: every unknown cell is tried filled and empty; a value that
  // contradicts is ruled out (the other trial's whole grid is kept), and
  // cells both trials agree on are fixed. Returns 0 stuck, 1 solved,
  // 2 contradiction. Runs at most PROBE_MAX_PASSES passes; a pass that
  // moves nothing ends it.
  probe(): number {
    const p = this.p;
    const W = p.width;
    for (let pass = 0; pass < PROBE_MAX_PASSES; pass++) {
      if (this.trialsLeft <= 0) return 0;
      let progress = false;
      const cells: number[] = [];
      for (let i = 0; i < p.grid.length; i++) {
        if (p.grid[i] === UNKNOWN) cells.push(i);
      }
      for (const cell of cells) {
        if (p.grid[cell] !== UNKNOWN) continue;
        if (this.trialsLeft <= 0) break;
        const savedGrid = p.grid.slice();
        const savedRow = this.rowKnown.slice();
        const savedCol = this.colKnown.slice();
        const stA = this.trialCell(cell, FILLED);
        if (stA === 0) return 1;
        const gridA = p.grid.slice();
        const rowA = this.rowKnown.slice();
        const colA = this.colKnown.slice();
        p.grid.set(savedGrid);
        this.rowKnown.set(savedRow);
        this.colKnown.set(savedCol);
        const stB = this.trialCell(cell, EMPTY);
        if (stB === 0) return 1;
        if (stA === 2 && stB === 2) return 2;
        if (stA === 2) {
          // Filled contradicts: the cell is empty; trial B's grid stands.
          progress = true;
          continue;
        }
        if (stB === 2) {
          // Empty contradicts: the cell is filled; adopt trial A's grid.
          p.grid.set(gridA);
          this.rowKnown.set(rowA);
          this.colKnown.set(colA);
          this.clearQueue();
          progress = true;
          continue;
        }
        // Both trials stuck: keep the cells they agree on.
        const gridB = p.grid.slice();
        p.grid.set(savedGrid);
        this.rowKnown.set(savedRow);
        this.colKnown.set(savedCol);
        this.clearQueue();
        let fixed = 0;
        for (let i = 0; i < p.grid.length; i++) {
          if (p.grid[i] === UNKNOWN && gridA[i] !== UNKNOWN && gridA[i] === gridB[i]) {
            p.grid[i] = gridA[i]!;
            const r = Math.floor(i / W);
            const c = i % W;
            this.rowKnown[r]!++;
            this.colKnown[c]!++;
            this.markDirty(r);
            this.markDirty(p.height + c);
            fixed++;
          }
        }
        if (fixed > 0) {
          progress = true;
          const st = this.propagate();
          if (st === 0) return 1;
          if (st === 2) return 2;
        }
      }
      if (!progress) return 0;
      if (this.trialsLeft <= 0) return 0;
    }
    return 0;
  }

  // Apply one placement (block starts) to line `li`.
  applyPlacement(li: number, starts: number[]): void {
    const p = this.p;
    const clue = li < p.height ? p.rows[li]! : p.cols[li - p.height]!;
    const n = li < p.height ? p.width : p.height;
    const buf = this.buf;
    buf.fill(EMPTY, 0, n);
    for (let j = 0; j < clue.length; j++) {
      const s = starts[j]!;
      for (let t = s; t < s + clue[j]!; t++) buf[t] = FILLED;
    }
    const before = this.writeLine(li, n);
    void before;
    // Every crossing line may have changed: mark them dirty.
    if (li < p.height) {
      for (let c = 0; c < p.width; c++) this.markDirty(p.height + c);
    } else {
      for (let r = 0; r < p.height; r++) this.markDirty(r);
    }
  }

  firstUnknownCell(li: number): number {
    const p = this.p;
    if (li < p.height) {
      const base = li * p.width;
      for (let c = 0; c < p.width; c++) {
        if (p.grid[base + c] === UNKNOWN) return base + c;
      }
    } else {
      const c = li - p.height;
      for (let r = 0; r < p.height; r++) {
        if (p.grid[r * p.width + c] === UNKNOWN) return r * p.width + c;
      }
    }
    return -1;
  }

  // Depth-first search. The grid ends solved on success. Probing runs
  // only near the root, where it pays; deeper nodes just propagate.
  search(depth = 0): boolean {
    const st = this.propagate();
    if (st === 0) return true;
    if (st === 2) return false;
    if (depth <= PROBE_MAX_DEPTH) {
      const pr = this.probe();
      if (pr === 1) return true;
      if (pr === 2) return false;
    }
    if (this.nodesLeft-- <= 0) return false;
    const p = this.p;
    const total = p.height + p.width;
    // Branch on the unsolved line with the fewest unknown cells (known
    // counts are maintained, so this is a cheap scan, no DP per line).
    let best = -1;
    let bestUnknown = Infinity;
    for (let li = 0; li < total; li++) {
      if (this.lineKnown(li)) continue;
      const n = li < p.height ? p.width : p.height;
      const known = li < p.height ? this.rowKnown[li]! : this.colKnown[li - p.height]!;
      const u = n - known;
      if (u < bestUnknown) {
        bestUnknown = u;
        best = li;
        if (u === 1) break;
      }
    }
    if (best === -1) return false;
    const savedGrid = p.grid.slice();
    const savedRow = this.rowKnown.slice();
    const savedCol = this.colKnown.slice();
    // If that line has few consistent placements, branch on them (much
    // stronger than one cell); otherwise branch on one of its cells.
    const { clue, n } = this.readLine(best);
    const bestCount = this.ls.count(clue, this.buf, n, COUNT_CAP);
    if (bestCount === 0) return false;
    if (bestCount <= ENUM_LIMIT) {
      const placements = this.ls.enumerate(clue, this.buf, n);
      for (const starts of placements) {
        p.grid.set(savedGrid);
        this.rowKnown.set(savedRow);
        this.colKnown.set(savedCol);
        this.clearQueue();
        this.applyPlacement(best, starts);
        if (this.search(depth + 1)) return true;
      }
    } else {
      const idx = this.firstUnknownCell(best);
      p.grid.set(savedGrid);
      this.rowKnown.set(savedRow);
      this.colKnown.set(savedCol);
      this.clearQueue();
      p.grid[idx] = FILLED;
      this.rowKnown[Math.floor(idx / p.width)]!++;
      this.colKnown[idx % p.width]!++;
      this.markDirty(Math.floor(idx / p.width));
      this.markDirty(p.height + (idx % p.width));
      if (this.search(depth + 1)) return true;
      p.grid.set(savedGrid);
      this.rowKnown.set(savedRow);
      this.colKnown.set(savedCol);
      this.clearQueue();
      p.grid[idx] = EMPTY;
      this.rowKnown[Math.floor(idx / p.width)]!++;
      this.colKnown[idx % p.width]!++;
      this.markDirty(Math.floor(idx / p.width));
      this.markDirty(p.height + (idx % p.width));
      if (this.search(depth + 1)) return true;
    }
    p.grid.set(savedGrid);
    this.rowKnown.set(savedRow);
    this.colKnown.set(savedCol);
    this.clearQueue();
    return false;
  }
}

function solvePuzzle(p: Puzzle): boolean {
  const b = budgetsFor(p);
  const solver = new Solver(p, b.nodes, b.trials);
  return solver.search();
}

function gridText(p: Puzzle): string {
  const lines: string[] = [];
  for (let r = 0; r < p.height; r++) {
    let s = '';
    for (let c = 0; c < p.width; c++) {
      s += p.grid[r * p.width + c] === FILLED ? '#' : '.';
    }
    lines.push(s);
  }
  return lines.join('\n') + '\n';
}

function main(): void {
  for (const id of readdirSync(INPUT_DIR).sort()) {
    const puzzle = parsePuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
    solvePuzzle(puzzle);
    mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
    writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridText(puzzle));
  }
}

main();
