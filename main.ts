// Rubik's Cube solver for make.fun's rubiks-cube-solver-01 (program/v1, Node 22: node /bot/main.ts).
//
// Kociemba's two-phase algorithm on the kit's cubie model (cube.mjs header: facelets in U R F D L B order, moves
// U U2 U' R ... B', half-turn metric). Phase 1 brings the cube into <U, D, R2, F2, L2, B2> (corner twist, edge flip
// and the UD-slice position), phase 2 solves it inside that group (corner permutation, the 8 U/D-edge permutation
// and the slice permutation). What this entry adds over a plain first-solution search:
//   * six views of every cube (the three axis rotations x the cube and its inverse): each view is a different
//     phase-1 target, and a solution of any view maps back to a solution of the original cube;
//   * a keep-searching driver: round after round every view looks for something strictly shorter than the best
//     solution so far, with a node budget that doubles each round;
//   * three phase-1 pruning tables (twist+slice, flip+slice, flip+twist) and two exact phase-2 pruning tables
//     (corners+slice permutation, U/D edges+slice permutation).
// Deterministic: the search stops on counted nodes, never on the clock.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

type Cube = { cp: number[]; co: number[]; ep: number[]; eo: number[] };

const FACES = 'URFDLB';
const f = (face: string, n: number): number => 9 * FACES.indexOf(face) + n - 1;

// ---------------------------------------------------------------------------------------------- cubie model

const CORNER_FACELET = [
  [f('U', 9), f('R', 1), f('F', 3)], [f('U', 7), f('F', 1), f('L', 3)],
  [f('U', 1), f('L', 1), f('B', 3)], [f('U', 3), f('B', 1), f('R', 3)],
  [f('D', 3), f('F', 9), f('R', 7)], [f('D', 1), f('L', 9), f('F', 7)],
  [f('D', 7), f('B', 9), f('L', 7)], [f('D', 9), f('R', 9), f('B', 7)],
];
const EDGE_FACELET = [
  [f('U', 6), f('R', 2)], [f('U', 8), f('F', 2)], [f('U', 4), f('L', 2)], [f('U', 2), f('B', 2)],
  [f('D', 6), f('R', 8)], [f('D', 2), f('F', 8)], [f('D', 4), f('L', 8)], [f('D', 8), f('B', 8)],
  [f('F', 6), f('R', 4)], [f('F', 4), f('L', 6)], [f('B', 6), f('L', 4)], [f('B', 4), f('R', 6)],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

const [URF, UFL, ULB, UBR, DFR, DLF, DBL, DRB] = [0, 1, 2, 3, 4, 5, 6, 7];
const [UR, UF, UL, UB, DR, DF, DL, DB, FR, FL, BL, BR] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];

/** The six clockwise quarter turns U R F D L B as cubie permutations with orientation changes. */
const BASIC: Cube[] = [
  { cp: [UBR, URF, UFL, ULB, DFR, DLF, DBL, DRB], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [UB, UR, UF, UL, DR, DF, DL, DB, FR, FL, BL, BR], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [DFR, UFL, ULB, URF, DRB, DLF, DBL, UBR], co: [2, 0, 0, 1, 1, 0, 0, 2], ep: [FR, UF, UL, UB, BR, DF, DL, DB, DR, FL, BL, UR], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [UFL, DLF, ULB, UBR, URF, DFR, DBL, DRB], co: [1, 2, 0, 0, 2, 1, 0, 0], ep: [UR, FL, UL, UB, DR, FR, DL, DB, UF, DF, BL, BR], eo: [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0] },
  { cp: [URF, UFL, ULB, UBR, DLF, DBL, DRB, DFR], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [UR, UF, UL, UB, DF, DL, DB, DR, FR, FL, BL, BR], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [URF, ULB, DBL, UBR, DFR, UFL, DLF, DRB], co: [0, 1, 2, 0, 0, 2, 1, 0], ep: [UR, UF, BL, UB, DR, DF, FL, DB, FR, UL, DL, BR], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [URF, UFL, UBR, DRB, DFR, DLF, ULB, DBL], co: [0, 0, 1, 2, 0, 0, 2, 1], ep: [UR, UF, UL, BR, DR, DF, DL, BL, FR, FL, UB, DB], eo: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1] },
];

const IDENT: Cube = { cp: [0, 1, 2, 3, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] };

/** a times m (m a basic turn or any cube). */
function mul(a: Cube, m: Cube): Cube {
  const cp = new Array<number>(8);
  const co = new Array<number>(8);
  const ep = new Array<number>(12);
  const eo = new Array<number>(12);
  for (let to = 0; to < 8; to++) {
    const from = m.cp[to];
    cp[to] = a.cp[from];
    co[to] = (a.co[from] + m.co[to]) % 3;
  }
  for (let to = 0; to < 12; to++) {
    const from = m.ep[to];
    ep[to] = a.ep[from];
    eo[to] = (a.eo[from] + m.eo[to]) % 2;
  }
  return { cp, co, ep, eo };
}

/** The inverse cube: mul(c, inverse(c)) is solved. */
function inverse(c: Cube): Cube {
  const cp = new Array<number>(8);
  const co = new Array<number>(8);
  const ep = new Array<number>(12);
  const eo = new Array<number>(12);
  for (let i = 0; i < 8; i++) cp[c.cp[i]] = i;
  for (let to = 0; to < 8; to++) co[to] = (3 - c.co[cp[to]]) % 3;
  for (let i = 0; i < 12; i++) ep[c.ep[i]] = i;
  for (let to = 0; to < 12; to++) eo[to] = (2 - c.eo[ep[to]]) % 2;
  return { cp, co, ep, eo };
}

/** The 18 moves, number = face x 3 + power (0 quarter turn, 1 half turn, 2 counter-clockwise quarter turn). */
const MOVE: Cube[] = [];
for (let face = 0; face < 6; face++) {
  const q1 = BASIC[face];
  const q2 = mul(q1, q1);
  MOVE.push(q1, q2, mul(q2, q1));
}

function isSolved(c: Cube): boolean {
  for (let i = 0; i < 8; i++) if (c.cp[i] !== i || c.co[i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (c.ep[i] !== i || c.eo[i] !== 0) return false;
  return true;
}

function toFacelets(c: Cube): string {
  const out = new Array<string>(54);
  for (let i = 0; i < 6; i++) out[9 * i + 4] = FACES[i];
  for (let i = 0; i < 8; i++) for (let n = 0; n < 3; n++) out[CORNER_FACELET[i][(n + c.co[i]) % 3]] = CORNER_COLOR[c.cp[i]][n];
  for (let i = 0; i < 12; i++) for (let n = 0; n < 2; n++) out[EDGE_FACELET[i][(n + c.eo[i]) % 2]] = EDGE_COLOR[c.ep[i]][n];
  return out.join('');
}

function fromFacelets(s: string): Cube | null {
  if (typeof s !== 'string' || !/^[URFDLB]{54}$/.test(s)) return null;
  for (let i = 0; i < 6; i++) if (s[9 * i + 4] !== FACES[i]) return null;
  const c: Cube = { cp: [0, 1, 2, 3, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] };
  const seenC = new Set<number>();
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    while (ori < 3 && s[CORNER_FACELET[i][ori]] !== 'U' && s[CORNER_FACELET[i][ori]] !== 'D') ori++;
    if (ori === 3) return null;
    const col1 = s[CORNER_FACELET[i][(ori + 1) % 3]];
    const col2 = s[CORNER_FACELET[i][(ori + 2) % 3]];
    const j = CORNER_COLOR.findIndex((cc) => cc[0] === s[CORNER_FACELET[i][ori]] && cc[1] === col1 && cc[2] === col2);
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
  if (toFacelets(c) !== s) return null;
  return c;
}

const moveName = (m: number): string => FACES[(m / 3) | 0] + ['', '2', "'"][m % 3];

// ---------------------------------------------------------------------------- whole-cube rotation (the 3 axes)
// Sticker positions in 3 space: x to R, y to U, z to F. A facelet (face, row, column) of the header's net is the
// cubie position p on that face with the face normal n. The rotation r: (x, y, z) -> (z, x, y) turns U to F, F to R,
// R to U and D to B, B to L, L to D, and has order 3.

function stickerPoint(face: number, r: number, c: number): number[] {
  switch (face) {
    case 0: return [c - 1, 1, r - 1, 0, 1, 0];
    case 1: return [1, 1 - r, 1 - c, 1, 0, 0];
    case 2: return [c - 1, 1 - r, 1, 0, 0, 1];
    case 3: return [c - 1, -1, 1 - r, 0, -1, 0];
    case 4: return [-1, 1 - r, c - 1, -1, 0, 0];
    default: return [1 - c, 1 - r, -1, 0, 0, -1];
  }
}
const POINTS: number[][] = [];
const POINT_INDEX = new Map<string, number>();
for (let face = 0; face < 6; face++) {
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) {
      const p = stickerPoint(face, r, c);
      POINT_INDEX.set(p.join(','), POINTS.length);
      POINTS.push(p);
    }
  }
}
/** ROT[i]: the facelet the sticker at facelet i is turned to by the rotation. */
const ROT = POINTS.map((p) => {
  const q = [p[2], p[0], p[1], p[5], p[3], p[4]];
  const j = POINT_INDEX.get(q.join(','));
  if (j === undefined) throw new Error('rotation leaves the cube');
  return j;
});
/** ROT_FACE[g]: the face the rotation turns face g to. */
const ROT_FACE = [0, 1, 2, 3, 4, 5].map((g) => (ROT[9 * g + 4] / 9) | 0);
const ROT_FACE_INV: number[] = [];
for (let g = 0; g < 6; g++) ROT_FACE_INV[ROT_FACE[g]] = g;

/** The facelet string of the same cube turned k times by the rotation (its centres named as before). */
function rotateFacelets(s: string, k: number): string {
  let cur = s;
  for (let t = 0; t < k; t++) {
    const out = new Array<string>(54);
    for (let i = 0; i < 54; i++) out[ROT[i]] = FACES[ROT_FACE[FACES.indexOf(cur[i])]];
    cur = out.join('');
  }
  return cur;
}

/** A move of a rotated view as the move of the original cube: its face is turned back k times. */
function unrotateMove(m: number, k: number): number {
  let face = (m / 3) | 0;
  for (let t = 0; t < k; t++) face = ROT_FACE_INV[face];
  return face * 3 + (m % 3);
}

// -------------------------------------------------------------------------------------------------- coordinates

const N_TWIST = 2187;
const N_FLIP = 2048;
const N_SLICE = 495;
const N_PERM8 = 40320;
const N_PERM4 = 24;

const getTwist = (c: Cube): number => {
  let v = 0;
  for (let i = 0; i < 7; i++) v = 3 * v + c.co[i];
  return v;
};
const setTwist = (t: number): Cube => {
  const c: Cube = { cp: IDENT.cp.slice(), co: new Array<number>(8).fill(0), ep: IDENT.ep.slice(), eo: new Array<number>(12).fill(0) };
  let parity = 0;
  for (let i = 6; i >= 0; i--) {
    c.co[i] = t % 3;
    t = (t / 3) | 0;
    parity += c.co[i];
  }
  c.co[7] = (3 - (parity % 3)) % 3;
  return c;
};
const getFlip = (c: Cube): number => {
  let v = 0;
  for (let i = 0; i < 11; i++) v = 2 * v + c.eo[i];
  return v;
};
const setFlip = (t: number): Cube => {
  const c: Cube = { cp: IDENT.cp.slice(), co: new Array<number>(8).fill(0), ep: IDENT.ep.slice(), eo: new Array<number>(12).fill(0) };
  let parity = 0;
  for (let i = 10; i >= 0; i--) {
    c.eo[i] = t % 2;
    t = (t / 2) | 0;
    parity += c.eo[i];
  }
  c.eo[11] = parity % 2;
  return c;
};

/** The slice coordinate: which 12 edge slots hold the four UD-slice edges (FR FL BL BR); the solved one is 0. */
const MASK_TO_SLICE = new Int16Array(4096).fill(-1);
const SLICE_TO_MASK: number[] = [0xf00];
MASK_TO_SLICE[0xf00] = 0;
for (let mask = 0; mask < 4096; mask++) {
  let bits = 0;
  for (let b = 0; b < 12; b++) bits += (mask >> b) & 1;
  if (bits === 4 && mask !== 0xf00) {
    MASK_TO_SLICE[mask] = SLICE_TO_MASK.length;
    SLICE_TO_MASK.push(mask);
  }
}
const getSlice = (c: Cube): number => {
  let mask = 0;
  for (let s = 0; s < 12; s++) if (c.ep[s] >= 8) mask |= 1 << s;
  return MASK_TO_SLICE[mask];
};
const setSlice = (i: number): Cube => {
  const c: Cube = { cp: IDENT.cp.slice(), co: new Array<number>(8).fill(0), ep: new Array<number>(12), eo: new Array<number>(12).fill(0) };
  const mask = SLICE_TO_MASK[i];
  let a = 0;
  let b = 8;
  for (let s = 0; s < 12; s++) c.ep[s] = (mask >> s) & 1 ? b++ : a++;
  return c;
};

/** Lehmer rank of a[off .. off + n - 1] (a permutation of 0 .. n - 1 once off is subtracted by the caller). */
function permRank(a: ArrayLike<number>, off: number, n: number): number {
  let r = 0;
  for (let i = 0; i < n - 1; i++) {
    let c = 0;
    for (let j = i + 1; j < n; j++) if (a[off + j] < a[off + i]) c++;
    r = r * (n - i) + c;
  }
  return r;
}
function permUnrank(r: number, n: number): number[] {
  const digits = new Array<number>(n).fill(0);
  for (let i = n - 1; i >= 0; i--) {
    digits[i] = r % (n - i);
    r = (r / (n - i)) | 0;
  }
  const avail: number[] = [];
  for (let i = 0; i < n; i++) avail.push(i);
  const out: number[] = [];
  for (let i = 0; i < n; i++) out.push(avail.splice(digits[i], 1)[0]);
  return out;
}

// ------------------------------------------------------------------------------------------------------ tables

/** Phase 2's moves: U, U2, U', R2, F2, D, D2, D', L2, B2. */
const MOVES2 = [0, 1, 2, 4, 7, 9, 10, 11, 13, 16];
const IN2 = new Uint8Array(18);
for (const m of MOVES2) IN2[m] = 1;

/** The moves allowed after a move of face `last` (6: none yet): never the same face twice, and opposite faces only in the order U D, R L, F B. */
const NEXT1: Int8Array[] = [];
const NEXT2: Int8Array[] = [];
for (let last = 0; last < 7; last++) {
  const a: number[] = [];
  for (let face = 0; face < 6; face++) if (last === 6 || (face !== last && face !== last - 3)) for (let p = 0; p < 3; p++) a.push(face * 3 + p);
  NEXT1.push(Int8Array.from(a));
  const b: number[] = [];
  MOVES2.forEach((m, k) => {
    const face = (m / 3) | 0;
    if (last === 6 || (face !== last && face !== last - 3)) b.push(k);
  });
  NEXT2.push(Int8Array.from(b));
}

let twistMove: Uint16Array;
let flipMove: Uint16Array;
let sliceMove: Uint16Array;
let cpMove: Uint16Array;
let uedgeMove: Uint16Array;
let sliceP2Move: Uint8Array;
let pruneTS: Uint8Array;
let pruneFS: Uint8Array;
let pruneFT: Uint8Array;
let pruneCS: Uint8Array;
let pruneES: Uint8Array;
/** The 18 moves flattened for the phase-2 hand-over. */
const MCP = new Int8Array(18 * 8);
const MEP = new Int8Array(18 * 12);
for (let m = 0; m < 18; m++) {
  for (let i = 0; i < 8; i++) MCP[m * 8 + i] = MOVE[m].cp[i];
  for (let i = 0; i < 12; i++) MEP[m * 12 + i] = MOVE[m].ep[i];
}

function moveTable1(n: number, set: (i: number) => Cube, get: (c: Cube) => number): Uint16Array {
  const t = new Uint16Array(n * 18);
  for (let i = 0; i < n; i++) {
    const base = set(i);
    for (let m = 0; m < 18; m++) t[i * 18 + m] = get(mul(base, MOVE[m]));
  }
  return t;
}

/** Distance table of the product of two coordinates, by breadth first search from the solved pair (0, 0). */
function pairTable(nA: number, nB: number, mA: Uint16Array | Uint8Array, mB: Uint16Array | Uint8Array, width: number): Uint8Array {
  const size = nA * nB;
  const t = new Uint8Array(size).fill(255);
  let frontier = new Int32Array(size);
  let next = new Int32Array(size);
  t[0] = 0;
  frontier[0] = 0;
  let fn = 1;
  for (let d = 0; fn > 0; d++) {
    let nn = 0;
    for (let q = 0; q < fn; q++) {
      const idx = frontier[q];
      const a = (idx / nB) | 0;
      const b = idx - a * nB;
      const ba = a * width;
      const bb = b * width;
      for (let m = 0; m < width; m++) {
        const j = mA[ba + m] * nB + mB[bb + m];
        if (t[j] === 255) {
          t[j] = d + 1;
          next[nn++] = j;
        }
      }
    }
    const swap = frontier;
    frontier = next;
    next = swap;
    fn = nn;
  }
  return t;
}

function initTables(): void {
  twistMove = moveTable1(N_TWIST, setTwist, getTwist);
  flipMove = moveTable1(N_FLIP, setFlip, getFlip);
  sliceMove = moveTable1(N_SLICE, setSlice, getSlice);

  cpMove = new Uint16Array(N_PERM8 * 10);
  uedgeMove = new Uint16Array(N_PERM8 * 10);
  sliceP2Move = new Uint8Array(N_PERM4 * 10);
  const tmp = new Array<number>(8);
  for (let r = 0; r < N_PERM8; r++) {
    const p = permUnrank(r, 8);
    for (let k = 0; k < 10; k++) {
      const M = MOVE[MOVES2[k]];
      for (let to = 0; to < 8; to++) tmp[to] = p[M.cp[to]];
      cpMove[r * 10 + k] = permRank(tmp, 0, 8);
      for (let to = 0; to < 8; to++) tmp[to] = p[M.ep[to]];
      uedgeMove[r * 10 + k] = permRank(tmp, 0, 8);
    }
  }
  for (let r = 0; r < N_PERM4; r++) {
    const p = permUnrank(r, 4);
    for (let k = 0; k < 10; k++) {
      const M = MOVE[MOVES2[k]];
      const q = [0, 0, 0, 0];
      for (let to = 0; to < 4; to++) q[to] = p[M.ep[8 + to] - 8];
      sliceP2Move[r * 10 + k] = permRank(q, 0, 4);
    }
  }

  pruneTS = pairTable(N_TWIST, N_SLICE, twistMove, sliceMove, 18);
  pruneFS = pairTable(N_FLIP, N_SLICE, flipMove, sliceMove, 18);
  pruneFT = pairTable(N_FLIP, N_TWIST, flipMove, twistMove, 18);
  pruneCS = pairTable(N_PERM8, N_PERM4, cpMove, sliceP2Move, 10);
  pruneES = pairTable(N_PERM8, N_PERM4, uedgeMove, sliceP2Move, 10);
}

// ------------------------------------------------------------------------------------------------------ search

/**
 * Looks in one view of a cube for a solution of at most maxLen moves, and goes on for shorter ones until nodeBudget
 * search nodes are spent. The moves found (or null) are in the view's own frame.
 */
function search(cube: Cube, maxLen: number, nodeBudget: number): number[] | null {
  const flip0 = getFlip(cube);
  const twist0 = getTwist(cube);
  const slice0 = getSlice(cube);
  const path = new Int8Array(48);
  const lcp = new Int8Array(8);
  const lcp2 = new Int8Array(8);
  const lep = new Int8Array(12);
  const lep2 = new Int8Array(12);
  const sl = [0, 0, 0, 0];
  let best: number[] | null = null;
  let bestLen = maxLen + 1;
  let spent = 0;
  let stop = false;

  const dist2 = (cp: number, ue: number, sp: number): number => {
    const a = pruneCS[cp * N_PERM4 + sp];
    const b = pruneES[ue * N_PERM4 + sp];
    return a > b ? a : b;
  };

  function phase2(depth: number, togo: number, cp: number, ue: number, sp: number, last: number): boolean {
    if (++spent > nodeBudget) {
      stop = true;
      return false;
    }
    const h = dist2(cp, ue, sp);
    if (h > togo) return false;
    if (togo === 0) return true;
    const nxt = NEXT2[last];
    for (let q = 0; q < nxt.length; q++) {
      const k = nxt[q];
      const m = MOVES2[k];
      path[depth] = m;
      if (phase2(depth + 1, togo - 1, cpMove[cp * 10 + k], uedgeMove[ue * 10 + k], sliceP2Move[sp * 10 + k], (m / 3) | 0)) return true;
      if (stop) return false;
    }
    return false;
  }

  function startPhase2(d1: number): void {
    for (let i = 0; i < 8; i++) lcp[i] = cube.cp[i];
    for (let i = 0; i < 12; i++) lep[i] = cube.ep[i];
    for (let s = 0; s < d1; s++) {
      const m = path[s];
      for (let to = 0; to < 8; to++) lcp2[to] = lcp[MCP[m * 8 + to]];
      for (let to = 0; to < 12; to++) lep2[to] = lep[MEP[m * 12 + to]];
      for (let i = 0; i < 8; i++) lcp[i] = lcp2[i];
      for (let i = 0; i < 12; i++) lep[i] = lep2[i];
    }
    const cp = permRank(lcp, 0, 8);
    const ue = permRank(lep, 0, 8);
    for (let i = 0; i < 4; i++) sl[i] = lep[8 + i] - 8;
    const sp = permRank(sl, 0, 4);
    const last = d1 === 0 ? 6 : (path[d1 - 1] / 3) | 0;
    for (let d2 = dist2(cp, ue, sp); d1 + d2 < bestLen; d2++) {
      if (phase2(d1, d2, cp, ue, sp, last)) {
        best = Array.from(path.subarray(0, d1 + d2));
        bestLen = d1 + d2;
        return;
      }
      if (stop) return;
    }
  }

  function phase1(depth: number, togo: number, flip: number, twist: number, slice: number, last: number): void {
    if (++spent > nodeBudget) {
      stop = true;
      return;
    }
    let h = pruneTS[twist * N_SLICE + slice];
    const h2 = pruneFS[flip * N_SLICE + slice];
    if (h2 > h) h = h2;
    const h3 = pruneFT[flip * N_TWIST + twist];
    if (h3 > h) h = h3;
    if (h > togo) return;
    if (togo === 0) {
      if (depth === 0 || IN2[path[depth - 1]] === 0) startPhase2(depth);
      return;
    }
    const nxt = NEXT1[last];
    for (let q = 0; q < nxt.length; q++) {
      const m = nxt[q];
      path[depth] = m;
      phase1(depth + 1, togo - 1, flipMove[flip * 18 + m], twistMove[twist * 18 + m], sliceMove[slice * 18 + m], (m / 3) | 0);
      if (stop) return;
    }
  }

  for (let d1 = 0; d1 < bestLen && !stop; d1++) phase1(0, d1, flip0, twist0, slice0, 6);
  return best;
}

// ------------------------------------------------------------------------------------------------------ driver

/** One view of a cube: the cube or its inverse, turned k times about the URF axis. */
interface View {
  inv: boolean;
  k: number;
  cube: Cube;
}

function makeViews(c: Cube): View[] {
  const views: View[] = [];
  for (const inv of [false, true]) {
    const base = inv ? inverse(c) : c;
    const s = toFacelets(base);
    for (let k = 0; k < 3; k++) {
      const v = fromFacelets(rotateFacelets(s, k));
      if (v === null) throw new Error('a rotated view names no cube');
      views.push({ inv, k, cube: v });
    }
  }
  return views;
}

/** A solution found in a view as a solution of the original cube. */
function backToOriginal(moves: number[], view: View): number[] {
  const unrot = moves.map((m) => unrotateMove(m, view.k));
  if (!view.inv) return unrot;
  return unrot.reverse().map((m) => ((m / 3) | 0) * 3 + (2 - (m % 3)));
}

function solves(c: Cube, moves: number[]): boolean {
  let cur = c;
  for (const m of moves) cur = mul(cur, MOVE[m]);
  return isSolved(cur);
}

/** The node budget of each view in each round: counted nodes only, so every run writes the same bytes. */
const BUDGETS = [150_000, 300_000, 600_000];

function main(): void {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  initTables();

  const ids = readdirSync(I).sort();
  const cubes: (Cube | null)[] = [];
  const views: View[][] = [];
  const bests: (number[] | null)[] = [];
  for (const id of ids) {
    const c = fromFacelets(readFileSync(join(I, id, 'cube.txt'), 'utf8').trim());
    cubes.push(c);
    views.push(c === null ? [] : makeViews(c));
    bests.push(null);
  }

  const write = (i: number): void => {
    mkdirSync(join(O, ids[i]), { recursive: true });
    const b = bests[i];
    writeFileSync(join(O, ids[i], 'solution.txt'), (b === null ? '' : b.map(moveName).join(' ')) + '\n');
  };

  for (const budget of BUDGETS) {
    for (let i = 0; i < ids.length; i++) {
      const c = cubes[i];
      if (c === null) continue;
      for (let v = 0; v < views[i].length; v++) {
        const b = bests[i];
        // Until a first solution is found the first view keeps its budget growing instead of giving up.
        if (b !== null && b.length <= 12) break;
        const found = search(views[i][v].cube, b === null ? 30 : b.length - 1, budget);
        if (found === null) continue;
        const sol = backToOriginal(found, views[i][v]);
        if (solves(c, sol) && (b === null || sol.length < b.length)) bests[i] = sol;
      }
    }
  }
  for (let i = 0; i < ids.length; i++) {
    if (cubes[i] !== null && bests[i] === null) {
      // Not reached in practice; a plain long search so the cube is answered.
      const found = search(views[i][0].cube, 30, Infinity);
      if (found !== null) bests[i] = backToOriginal(found, views[i][0]);
    }
    write(i);
  }
}

main();
