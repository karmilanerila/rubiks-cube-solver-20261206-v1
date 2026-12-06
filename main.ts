// Rubik's Cube solver — two-phase search (Kociemba), written fresh for
// rubiks-cube-solver-01-run-20261206.
//
// Design (from first principles, no copied solver code):
//   * Cubie model: 8 corners (perm + orientation) and 12 edges (perm +
//     orientation). The six face turns are the cube definition given by the
//     competition kit (faces U, R, F, D, L, B; half-turn metric).
//   * Phase 1 drives the cube into the subgroup G1 = <U, D, R2, L2, F2, B2>
//     using three coordinates: corner twist (2187), edge flip (2048) and the
//     positions of the four middle-slice edges (495), each with an exact
//     distance table built by breadth-first search at startup.
//   * Phase 2 finishes inside G1 using corner permutation (40320), the
//     permutation of the eight U/D edges (40320) and the permutation of the
//     four slice edges (24), again with exact distance tables.
//   * Search is iterative deepening on total length with a fixed NODE budget
//     per cube, never a clock: two runs on the same set write byte-identical
//     output. A first solution is secured quickly, then the remaining budget
//     hunts for shorter ones.
//   * No clock reads, no environment reads for variation, no network, no
//     dependencies beyond Node's standard library.

import { chmodSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------------------
// The cube definition: the six face turns as cubie permutations.
// Faces: 0 = U, 1 = R, 2 = F, 3 = D, 4 = L, 5 = B.
// A move number is face * 3 + power (0 = quarter turn, 1 = half turn,
// 2 = counter-clockwise quarter turn). Applying a face turn `f` to a cube
// sends the cubie at position `f.cp[to]` to position `to` and adds
// `f.co[to]` to its orientation (edges likewise with `ep` / `eo`).
// Corners: 0 URF, 1 UFL, 2 ULB, 3 UBR, 4 DFR, 5 DLF, 6 DBL, 7 DRB.
// Edges:   0 UR, 1 UF, 2 UL, 3 UB, 4 DR, 5 DF, 6 DL, 7 DB,
//          8 FR, 9 FL, 10 BL, 11 BR.

const FACE_CP: number[][] = [
  [3, 0, 1, 2, 4, 5, 6, 7],
  [4, 1, 2, 0, 7, 5, 6, 3],
  [1, 5, 2, 3, 0, 4, 6, 7],
  [0, 1, 2, 3, 5, 6, 7, 4],
  [0, 2, 6, 3, 4, 1, 5, 7],
  [0, 1, 3, 7, 4, 5, 2, 6],
];
const FACE_CO: number[][] = [
  [0, 0, 0, 0, 0, 0, 0, 0],
  [2, 0, 0, 1, 1, 0, 0, 2],
  [1, 2, 0, 0, 2, 1, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0],
  [0, 1, 2, 0, 0, 2, 1, 0],
  [0, 0, 1, 2, 0, 0, 2, 1],
];
const FACE_EP: number[][] = [
  [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11],
  [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0],
  [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11],
  [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11],
  [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11],
  [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7],
];
const FACE_EO: number[][] = [
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1],
];

const FACE_LETTER = 'URFDLB';
const MOVE_NAME = (m: number): string =>
  FACE_LETTER[(m / 3) | 0] + ['', '2', "'"][m % 3];

// The ten moves of the phase-2 subgroup G1, as move numbers.
const G1_MOVES = [0, 1, 2, 9, 10, 11, 4, 13, 7, 16];
//                 U  U2 U'  D  D2 D'  R2 L2 F2 B2

// ---------------------------------------------------------------------------
// Cubie state helpers. A state is four flat arrays; moves are applied in
// place and undone by applying the inverse, which keeps the search fast.

type Cubie = { cp: number[]; co: number[]; ep: number[]; eo: number[] };

function solvedCubie(): Cubie {
  return {
    cp: [0, 1, 2, 3, 4, 5, 6, 7],
    co: [0, 0, 0, 0, 0, 0, 0, 0],
    ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  };
}

function applyFace(c: Cubie, face: number): void {
  // In place, using one shared scratch pad: table building and the
  // phase-2 replay call this millions of times, and allocating four
  // arrays per face turn would dominate the run.
  const cp = FACE_CP[face];
  const co = FACE_CO[face];
  const ep = FACE_EP[face];
  const eo = FACE_EO[face];
  const ocp = c.cp;
  const oco = c.co;
  const oep = c.ep;
  const oeo = c.eo;
  for (let i = 0; i < 8; i++) {
    SCRATCH.cp[i] = ocp[i];
    SCRATCH.co[i] = oco[i];
  }
  for (let i = 0; i < 12; i++) {
    SCRATCH.ep[i] = oep[i];
    SCRATCH.eo[i] = oeo[i];
  }
  for (let to = 0; to < 8; to++) {
    const from = cp[to];
    ocp[to] = SCRATCH.cp[from];
    oco[to] = (SCRATCH.co[from] + co[to]) % 3;
  }
  for (let to = 0; to < 12; to++) {
    const from = ep[to];
    oep[to] = SCRATCH.ep[from];
    oeo[to] = (SCRATCH.eo[from] + eo[to]) % 2;
  }
}

const SCRATCH: Cubie = {
  cp: new Array<number>(8),
  co: new Array<number>(8),
  ep: new Array<number>(12),
  eo: new Array<number>(12),
};

function applyMove(c: Cubie, m: number): void {
  const face = (m / 3) | 0;
  const reps = (m % 3) + 1; // quarter turn once, half twice, ccw three times
  for (let k = 0; k < reps; k++) applyFace(c, face);
}

function isSolved(c: Cubie): boolean {
  for (let i = 0; i < 8; i++) if (c.cp[i] !== i || c.co[i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (c.ep[i] !== i || c.eo[i] !== 0) return false;
  return true;
}

// ---------------------------------------------------------------------------
// Facelet parsing. The 54-letter string is Kociemba order, faces U, R, F,
// D, L, B, nine facelets each, row by row as seen from outside.
// Corner facelet slots and edge facelet slots, per position (from the kit's
// net diagram): corner i's three facelets, edge i's two facelets.

function faceletIndex(face: string, n: number): number {
  return 9 * FACE_LETTER.indexOf(face) + n - 1;
}

const CORNER_FACELET: number[][] = [
  [faceletIndex('U', 9), faceletIndex('R', 1), faceletIndex('F', 3)],
  [faceletIndex('U', 7), faceletIndex('F', 1), faceletIndex('L', 3)],
  [faceletIndex('U', 1), faceletIndex('L', 1), faceletIndex('B', 3)],
  [faceletIndex('U', 3), faceletIndex('B', 1), faceletIndex('R', 3)],
  [faceletIndex('D', 3), faceletIndex('F', 9), faceletIndex('R', 7)],
  [faceletIndex('D', 1), faceletIndex('L', 9), faceletIndex('F', 7)],
  [faceletIndex('D', 7), faceletIndex('B', 9), faceletIndex('L', 7)],
  [faceletIndex('D', 9), faceletIndex('R', 9), faceletIndex('B', 7)],
];
const EDGE_FACELET: number[][] = [
  [faceletIndex('U', 6), faceletIndex('R', 2)],
  [faceletIndex('U', 8), faceletIndex('F', 2)],
  [faceletIndex('U', 4), faceletIndex('L', 2)],
  [faceletIndex('U', 2), faceletIndex('B', 2)],
  [faceletIndex('D', 6), faceletIndex('R', 8)],
  [faceletIndex('D', 2), faceletIndex('F', 8)],
  [faceletIndex('D', 4), faceletIndex('L', 8)],
  [faceletIndex('D', 8), faceletIndex('B', 8)],
  [faceletIndex('F', 6), faceletIndex('R', 4)],
  [faceletIndex('F', 4), faceletIndex('L', 6)],
  [faceletIndex('B', 6), faceletIndex('L', 4)],
  [faceletIndex('B', 4), faceletIndex('R', 6)],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

function cubeFromFacelets(s: string): Cubie | null {
  if (!/^[URFDLB]{54}$/.test(s)) return null;
  for (let i = 0; i < 6; i++) if (s[9 * i + 4] !== FACE_LETTER[i]) return null;
  const c = solvedCubie();
  const seenC = new Set<number>();
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    while (
      ori < 3 &&
      s[CORNER_FACELET[i][ori]] !== 'U' &&
      s[CORNER_FACELET[i][ori]] !== 'D'
    )
      ori++;
    if (ori === 3) return null;
    const a = s[CORNER_FACELET[i][ori]];
    const b = s[CORNER_FACELET[i][(ori + 1) % 3]];
    const d = s[CORNER_FACELET[i][(ori + 2) % 3]];
    const j = CORNER_COLOR.findIndex(
      (cc) => cc[0] === a && cc[1] === b && cc[2] === d,
    );
    if (j < 0 || seenC.has(j)) return null;
    seenC.add(j);
    c.cp[i] = j;
    c.co[i] = ori;
  }
  const seenE = new Set<number>();
  for (let i = 0; i < 12; i++) {
    const a = s[EDGE_FACELET[i][0]];
    const b = s[EDGE_FACELET[i][1]];
    let j = EDGE_COLOR.findIndex((ec) => ec[0] === a && ec[1] === b);
    let o = 0;
    if (j < 0) {
      j = EDGE_COLOR.findIndex((ec) => ec[0] === b && ec[1] === a);
      o = 1;
    }
    if (j < 0 || seenE.has(j)) return null;
    seenE.add(j);
    c.ep[i] = j;
    c.eo[i] = o;
  }
  return c;
}

// ---------------------------------------------------------------------------
// Coordinates. Twist (corner orientation, 3^7), flip (edge orientation,
// 2^11), slice (positions of the four middle edges, C(12,4) = 495),
// corner permutation (8!), U/D-edge permutation (8!) and slice-edge
// permutation (4!). Factorials and binomials for the encodings.

const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
const BINOM: number[][] = [];
for (let n = 0; n <= 12; n++) {
  BINOM[n] = [];
  for (let k = 0; k <= 12; k++) {
    if (k === 0 || k === n) BINOM[n][k] = 1;
    else if (k > n) BINOM[n][k] = 0;
    else BINOM[n][k] = BINOM[n - 1][k - 1] + BINOM[n - 1][k];
  }
}

function twistOf(co: number[]): number {
  let t = 0;
  for (let i = 6; i >= 0; i--) t = t * 3 + co[i];
  return t;
}
function coOf(twist: number, co: number[]): void {
  let t = twist;
  let sum = 0;
  for (let i = 0; i < 7; i++) {
    co[i] = t % 3;
    sum += co[i];
    t = (t / 3) | 0;
  }
  co[7] = (3 - (sum % 3)) % 3;
}
function flipOf(eo: number[]): number {
  let f = 0;
  for (let i = 10; i >= 0; i--) f = f * 2 + eo[i];
  return f;
}
function eoOf(flip: number, eo: number[]): void {
  let f = flip;
  let sum = 0;
  for (let i = 0; i < 11; i++) {
    eo[i] = f % 2;
    sum += eo[i];
    f = (f / 2) | 0;
  }
  eo[11] = sum % 2;
}
// Slice coordinate: the combination index of the four slots holding a
// middle edge (edges 8..11), counted so the SOLVED cube is 0: positions
// sorted ascending p0<p1<p2<p3 give C(p0,1)+C(p1,2)+C(p2,3)+C(p3,4), which
// is 494 for the solved cube (8,9,10,11), so the coordinate is 494 minus
// that. (Pruning tables are distances from 0, so 0 must be the goal.)
function sliceOf(ep: number[]): number {
  const pos: number[] = [];
  for (let i = 0; i < 12; i++) if (ep[i] >= 8) pos.push(i);
  return (
    494 -
    (BINOM[pos[0]][1] + BINOM[pos[1]][2] + BINOM[pos[2]][3] + BINOM[pos[3]][4])
  );
}
function slicePositions(slice: number, pos: number[]): void {
  let s = 494 - slice;
  for (let k = 4; k >= 1; k--) {
    let p = k - 1;
    while (BINOM[p + 1][k] <= s) p++;
    pos[k - 1] = p;
    s -= BINOM[p][k];
  }
}
function permIndex(p: number[]): number {
  // Lehmer code of a permutation of 0..n-1.
  let idx = 0;
  const n = p.length;
  for (let i = 0; i < n; i++) {
    let smaller = 0;
    for (let j = i + 1; j < n; j++) if (p[j] < p[i]) smaller++;
    idx += smaller * FACT[n - 1 - i];
  }
  return idx;
}
function permOf(idx: number, n: number, p: number[]): void {
  const avail: number[] = [];
  for (let i = 0; i < n; i++) avail.push(i);
  let rest = idx;
  for (let i = 0; i < n; i++) {
    const f = FACT[n - 1 - i];
    const q = (rest / f) | 0;
    rest -= q * f;
    p[i] = avail[q];
    avail.splice(q, 1);
  }
}

// ---------------------------------------------------------------------------
// Move tables, built once at startup by decoding each coordinate, applying
// the face turns, and re-encoding. Tables are Int32Array rows:
//   twistMove[twist * 18 + m], flipMove[flip * 18 + m],
//   sliceMove[slice * 18 + m],
//   cpMove[cp * 10 + g], epMove[ep * 10 + g], slicePMove[sp * 10 + g]
// where g indexes G1_MOVES.

const N_TWIST = 2187;
const N_FLIP = 2048;
const N_SLICE = 495;
const N_CP = 40320;
const N_EP = 40320;
const N_SP = 24;

const twistMove = new Int32Array(N_TWIST * 18);
const flipMove = new Int32Array(N_FLIP * 18);
const sliceMove = new Int32Array(N_SLICE * 18);
const cpMove = new Int32Array(N_CP * 10);
const epMove = new Int32Array(N_EP * 10);
const slicePMove = new Int32Array(N_SP * 10);

function buildMoveTables(): void {
  const co = new Array<number>(8);
  const eo = new Array<number>(12);
  const ep = new Array<number>(12);
  const pos = new Array<number>(4);
  const perm = new Array<number>(8);
  const perm4 = new Array<number>(4);
  const work = solvedCubie();
  for (let t = 0; t < N_TWIST; t++) {
    coOf(t, co);
    for (let m = 0; m < 18; m++) {
      work.cp = [0, 1, 2, 3, 4, 5, 6, 7];
      work.co = co.slice();
      work.ep = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
      work.eo = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
      applyMove(work, m);
      twistMove[t * 18 + m] = twistOf(work.co);
    }
  }
  for (let f = 0; f < N_FLIP; f++) {
    eoOf(f, eo);
    for (let m = 0; m < 18; m++) {
      work.cp = [0, 1, 2, 3, 4, 5, 6, 7];
      work.co = [0, 0, 0, 0, 0, 0, 0, 0];
      work.ep = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
      work.eo = eo.slice();
      applyMove(work, m);
      flipMove[f * 18 + m] = flipOf(work.eo);
    }
  }
  for (let s = 0; s < N_SLICE; s++) {
    slicePositions(s, pos);
    // Place the four slice edges exactly on `pos`, the other edges elsewhere.
    for (let i = 0; i < 12; i++) ep[i] = -1;
    const rest: number[] = [];
    for (let i = 0; i < 8; i++) rest.push(i);
    for (let i = 0; i < 12; i++) if (!pos.includes(i)) ep[i] = rest.shift()!;
    for (let k = 0; k < 4; k++) ep[pos[k]] = 8 + k;
    for (let m = 0; m < 18; m++) {
      work.cp = [0, 1, 2, 3, 4, 5, 6, 7];
      work.co = [0, 0, 0, 0, 0, 0, 0, 0];
      work.ep = ep.slice();
      work.eo = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
      applyMove(work, m);
      sliceMove[s * 18 + m] = sliceOf(work.ep);
    }
  }
  for (let c = 0; c < N_CP; c++) {
    permOf(c, 8, perm);
    for (let g = 0; g < 10; g++) {
      work.cp = perm.slice();
      work.co = [0, 0, 0, 0, 0, 0, 0, 0];
      work.ep = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
      work.eo = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
      applyMove(work, G1_MOVES[g]);
      cpMove[c * 10 + g] = permIndex(work.cp);
    }
  }
  for (let e = 0; e < N_EP; e++) {
    permOf(e, 8, perm);
    for (let g = 0; g < 10; g++) {
      for (let i = 0; i < 8; i++) ep[i] = perm[i];
      for (let i = 8; i < 12; i++) ep[i] = i;
      work.cp = [0, 1, 2, 3, 4, 5, 6, 7];
      work.co = [0, 0, 0, 0, 0, 0, 0, 0];
      work.ep = ep.slice();
      work.eo = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
      applyMove(work, G1_MOVES[g]);
      epMove[e * 10 + g] = permIndex(work.ep.slice(0, 8));
    }
  }
  for (let s = 0; s < N_SP; s++) {
    permOf(s, 4, perm4);
    for (let g = 0; g < 10; g++) {
      for (let i = 0; i < 8; i++) ep[i] = i;
      for (let i = 0; i < 4; i++) ep[8 + i] = 8 + perm4[i];
      work.cp = [0, 1, 2, 3, 4, 5, 6, 7];
      work.co = [0, 0, 0, 0, 0, 0, 0, 0];
      work.ep = ep.slice();
      work.eo = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
      applyMove(work, G1_MOVES[g]);
      slicePMove[s * 10 + g] = permIndex(work.ep.slice(8, 12).map((v) => v - 8));
    }
  }
}

// ---------------------------------------------------------------------------
// Pruning tables: exact distances from the solved coordinate, by
// breadth-first search. -1 means unreached (never happens for these
// coordinates: every value is reachable).

buildMoveTables();

// Combined phase-1 pruning tables: the exact distance of a PAIR of
// coordinates in their product space. max() of the single coordinates is
// a loose bound (root ~6-7 vs a true phase-1 distance of 10-12), and the
// phase-1 tree explodes with it; the pairwise distances (~9-10 at the
// root) prune orders of magnitude harder. Transitions are computed on the
// fly from the single-coordinate move tables, so no 4.5M x 18 table is
// ever stored — only the 1-byte distances.
function bfsPrunePair(
  sizeA: number,
  sizeB: number,
  moveA: Int32Array,
  moveB: Int32Array,
  movesPerState: number,
): Int8Array {
  const size = sizeA * sizeB;
  const dist = new Int8Array(size);
  dist.fill(-1);
  const queue = new Int32Array(size);
  let head = 0;
  let tail = 0;
  dist[0] = 0;
  queue[tail++] = 0;
  while (head < tail) {
    const s = queue[head++];
    const a = (s / sizeB) | 0;
    const b = s - a * sizeB;
    const d = dist[s] + 1;
    const baseA = a * movesPerState;
    const baseB = b * movesPerState;
    for (let m = 0; m < movesPerState; m++) {
      const t = moveA[baseA + m] * sizeB + moveB[baseB + m];
      if (dist[t] < 0) {
        dist[t] = d;
        queue[tail++] = t;
      }
    }
  }
  return dist;
}

const tfPrune = bfsPrunePair(N_TWIST, N_FLIP, twistMove, flipMove, 18);
const tsPrune = bfsPrunePair(N_TWIST, N_SLICE, twistMove, sliceMove, 18);
const fsPrune = bfsPrunePair(N_FLIP, N_SLICE, flipMove, sliceMove, 18);

// Phase-2 pairs: the same idea inside G1. max(cp, ep, sp) is loose (the
// corner table alone reaches 13); the pair distances prune phase-2 much
// harder, and phase-2 is attempted thousands of times per cube.
const cpSpPrune = bfsPrunePair(N_CP, N_SP, cpMove, slicePMove, 10);
const epSpPrune = bfsPrunePair(N_EP, N_SP, epMove, slicePMove, 10);

// ---------------------------------------------------------------------------
// Search. A single node budget per cube, counted in DFS node entries, keeps
// the work — and therefore the output — independent of the clock.
//
// phase1DFS walks the phase-1 coordinates (twist, flip, slice) to depth
// d1max (12 is the most any cube needs to reach G1). Every time it lands
// in G1 it replays the move prefix on the start cube, reads the phase-2
// coordinates, and runs phase2DFS with whatever depth the total budget
// leaves. phase2DFS walks the ten G1 moves. Both prune with the exact
// distance tables. The first solution found at a given total bound is
// returned; the driver then tries shorter totals with the leftover budget.

const PATH = new Int32Array(64);
let nodesUsed = 0;
let nodeCap = 0;
let aborted = false;
let foundLen = -1;
let startCp: number[] = [0, 1, 2, 3, 4, 5, 6, 7];
let startEp: number[] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];

function opposite(face: number): number {
  return face < 3 ? face + 3 : face - 3;
}

function phase2DFS(
  cp: number,
  ep: number,
  sp: number,
  depth: number,
  maxDepth: number,
  lastFace: number,
  base: number,
): boolean {
  nodesUsed++;
  if (nodesUsed > nodeCap) {
    aborted = true;
    return false;
  }
  const h = Math.max(cpSpPrune[cp * N_SP + sp], epSpPrune[ep * N_SP + sp]);
  if (depth + h > maxDepth) return false;
  if (h === 0) {
    foundLen = base + depth;
    return true;
  }
  if (depth === maxDepth) return false;
  for (let g = 0; g < 10; g++) {
    const m = G1_MOVES[g];
    const face = (m / 3) | 0;
    if (face === lastFace) continue;
    if (lastFace >= 0 && face === opposite(lastFace) && face < lastFace)
      continue;
    PATH[base + depth] = m;
    if (
      phase2DFS(
        cpMove[cp * 10 + g],
        epMove[ep * 10 + g],
        slicePMove[sp * 10 + g],
        depth + 1,
        maxDepth,
        face,
        base,
      )
    )
      return true;
    if (aborted) return false;
  }
  return false;
}

function tryPhase2(
  depth: number,
  maxTotal: number,
  lastFace: number,
): boolean {
  // Replay the phase-1 prefix on the start cube and read phase-2 coords.
  const cp = startCp.slice();
  const ep = startEp.slice();
  const work: Cubie = {
    cp,
    co: [0, 0, 0, 0, 0, 0, 0, 0],
    ep,
    eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  };
  for (let i = 0; i < depth; i++) applyMove(work, PATH[i]);
  const cpIdx = permIndex(work.cp);
  const epIdx = permIndex(work.ep.slice(0, 8));
  const spIdx = permIndex(work.ep.slice(8, 12).map((v) => v - 8));
  const h2 = Math.max(cpSpPrune[cpIdx * N_SP + spIdx], epSpPrune[epIdx * N_SP + spIdx]);
  if (depth + h2 > maxTotal) return false;
  return phase2DFS(cpIdx, epIdx, spIdx, 0, maxTotal - depth, lastFace, depth);
}

function phase1DFS(
  twist: number,
  flip: number,
  slice: number,
  depth: number,
  d1max: number,
  maxTotal: number,
  lastFace: number,
): boolean {
  nodesUsed++;
  if (nodesUsed > nodeCap) {
    aborted = true;
    return false;
  }
  if (twist === 0 && flip === 0 && slice === 0) {
    if (tryPhase2(depth, maxTotal, lastFace)) return true;
    if (aborted) return false;
  }
  const h1 = Math.max(
    tfPrune[twist * N_FLIP + flip],
    tsPrune[twist * N_SLICE + slice],
    fsPrune[flip * N_SLICE + slice],
  );
  if (depth + h1 > d1max) return false;
  if (depth === d1max) return false;
  for (let m = 0; m < 18; m++) {
    const face = (m / 3) | 0;
    if (face === lastFace) continue;
    if (lastFace >= 0 && face === opposite(lastFace) && face < lastFace)
      continue;
    PATH[depth] = m;
    if (
      phase1DFS(
        twistMove[twist * 18 + m],
        flipMove[flip * 18 + m],
        sliceMove[slice * 18 + m],
        depth + 1,
        d1max,
        maxTotal,
        face,
      )
    )
      return true;
    if (aborted) return false;
  }
  return false;
}

// Search for a solution of at most maxTotal moves, spending at most
// `cap` nodes for this cube in total. Returns the move list, or null when
// the budget ran out (aborted) or no such solution exists.
function searchTotal(maxTotal: number, cap: number): number[] | null {
  nodeCap = cap;
  aborted = false;
  foundLen = -1;
  const t0 = twistOf(startCo);
  const f0 = flipOf(startEo);
  const s0 = sliceOf(startEp);
  for (let d1max = 0; d1max <= 12 && d1max <= maxTotal; d1max++) {
    if (phase1DFS(t0, f0, s0, 0, d1max, maxTotal, -1)) {
      return Array.from(PATH.slice(0, foundLen));
    }
    if (aborted) return null;
  }
  return null;
}

let startCo: number[] = [0, 0, 0, 0, 0, 0, 0, 0];
let startEo: number[] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];

// Node budgets (work, not time). Tuned after measuring node throughput:
// QUICK_CAP secures a first solution fast; CUBE_CAP bounds one cube.
const QUICK_CAP = 20_000_000;
const CUBE_CAP = 50_000_000;
const FALLBACK_CAP = 100_000_000;
// One improvement attempt may spend at most this many fresh nodes: proving
// a shorter total impossible is the expensive part, and a capped attempt
// that aborts simply keeps the best solution found so far.
const ATTEMPT_CAP = 50_000_000;
// Whole-set safety valve: the wall is 60 s for all ten cubes, and the
// grader runs slower than this machine. The cumulative node budget below
// (~220M nodes, about 17 s here) bounds the whole run; when it is nearly
// spent, later cubes get smaller budgets instead of the run timing out
// (a timeout zeroes every cube, a short budget only weakens the last ones).
const SET_NODE_CAP = 220_000_000;
let setNodesUsed = 0;

function solveCube(c: Cubie): number[] | null {
  startCp = c.cp.slice();
  startEp = c.ep.slice();
  startCo = c.co.slice();
  startEo = c.eo.slice();
  nodesUsed = 0;
  const remaining = SET_NODE_CAP - setNodesUsed;
  const effQuick = Math.max(500_000, Math.min(QUICK_CAP, remaining));
  const effCube = Math.max(500_000, Math.min(CUBE_CAP, remaining));
  const effFallback = Math.max(500_000, Math.min(FALLBACK_CAP, remaining));
  let best = searchTotal(22, effQuick);
  if (!best) best = searchTotal(24, effCube);
  if (!best) best = searchTotal(26, effFallback);
  if (!best) return null;
  for (let target = best.length - 1; target >= 17; target--) {
    if (nodesUsed >= effCube) break;
    const shorter = searchTotal(
      target,
      Math.min(effCube, nodesUsed + ATTEMPT_CAP),
    );
    if (shorter) best = shorter;
    else break;
  }
  // Verify by replaying the moves on the SCRAMBLED cube (not a solved
  // one: the moves solve this cube, they do not solve a solved cube); a
  // failed verification means a bug, never ship it.
  const check: Cubie = {
    cp: c.cp.slice(),
    co: c.co.slice(),
    ep: c.ep.slice(),
    eo: c.eo.slice(),
  };
  for (const m of best) applyMove(check, m);
  if (!isSolved(check)) return null;
  return best;
}

// ---------------------------------------------------------------------------
// Entry point: read /input/<id>/cube.txt, write /output/<id>/solution.txt.

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

function solveSet(): void {
  for (let k = 0; k < 10; k++) {
    const id = 'i' + String(k + 1).padStart(3, '0');
    const text = readFileSync(join(INPUT_DIR, id, 'cube.txt'), 'utf8').trim();
    const cube = cubeFromFacelets(text);
    let moves: number[] | null = null;
    if (cube) {
      moves = solveCube(cube);
      setNodesUsed += nodesUsed;
    }
    const outDir = join(OUTPUT_DIR, id);
    mkdirSync(outDir, { recursive: true });
    const outPath = join(outDir, 'solution.txt');
    const body = moves && moves.length > 0 ? moves.map(MOVE_NAME).join(' ') + '\n' : '';
    writeFileSync(outPath, body, 'utf8');
    chmodSync(outPath, 0o644);
  }
}

solveSet();
