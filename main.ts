// Rubik's Cube G1-Sandwich Two-Phase Solver for make.fun's rubiks-cube-solver-01 (program/v1, Node 22/26).
//
// Mathematical basis:
//   For any move sequence S = A * B * C solving `cube` with middle block B in G1 = <U, D, R2, F2, L2, B2>:
//     cube * A * B * C = I  <=>  (C * cube) * A * B = I.
//   Thus solving the left-shifted cube (C * cube) by Kociemba's two-phase algorithm yields S = P1 * P2 * C,
//   sandwiching G1 anywhere inside the solution across all 6 views (3 URF3 axes x {cube, inverse}).
//   Using exact D4h 16-fold symmetry reduction of Phase-1 (Flip x Slice -> 64,430 classes) x Twist (2,187),
//   a 67.2 MiB 4-bit exact-up-to-9 Phase-1 distance table prunes invalid sandwiches at the root in O(1)
//   and collapses exact-depth Phase-1 search branching to ~1.4.
// Deterministic: strictly node-budgeted, zero clock reads.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

type Cube = { cp: Int8Array; co: Int8Array; ep: Int8Array; eo: Int8Array };

const FACES = 'URFDLB';
const fIdx = (face: string, n: number): number => 9 * FACES.indexOf(face) + n - 1;

// ---------------------------------------------------------------------------------------------- cubie model

const CORNER_FACELET = [
  [fIdx('U', 9), fIdx('R', 1), fIdx('F', 3)], [fIdx('U', 7), fIdx('F', 1), fIdx('L', 3)],
  [fIdx('U', 1), fIdx('L', 1), fIdx('B', 3)], [fIdx('U', 3), fIdx('B', 1), fIdx('R', 3)],
  [fIdx('D', 3), fIdx('F', 9), fIdx('R', 7)], [fIdx('D', 1), fIdx('L', 9), fIdx('F', 7)],
  [fIdx('D', 7), fIdx('B', 9), fIdx('L', 7)], [fIdx('D', 9), fIdx('R', 9), fIdx('B', 7)],
];
const EDGE_FACELET = [
  [fIdx('U', 6), fIdx('R', 2)], [fIdx('U', 8), fIdx('F', 2)], [fIdx('U', 4), fIdx('L', 2)], [fIdx('U', 2), fIdx('B', 2)],
  [fIdx('D', 6), fIdx('R', 8)], [fIdx('D', 2), fIdx('F', 8)], [fIdx('D', 4), fIdx('L', 8)], [fIdx('D', 8), fIdx('B', 8)],
  [fIdx('F', 6), fIdx('R', 4)], [fIdx('F', 4), fIdx('L', 6)], [fIdx('B', 6), fIdx('L', 4)], [fIdx('B', 4), fIdx('R', 6)],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

const [URF, UFL, ULB, UBR, DFR, DLF, DBL, DRB] = [0, 1, 2, 3, 4, 5, 6, 7];
const [UR, UF, UL, UB, DR, DF, DL, DB, FR, FL, BL, BR] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];

const toCube = (o: { cp: number[]; co: number[]; ep: number[]; eo: number[] }): Cube => ({
  cp: Int8Array.from(o.cp),
  co: Int8Array.from(o.co),
  ep: Int8Array.from(o.ep),
  eo: Int8Array.from(o.eo),
});

const BASIC: Cube[] = [
  toCube({ cp: [UBR, URF, UFL, ULB, DFR, DLF, DBL, DRB], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [UB, UR, UF, UL, DR, DF, DL, DB, FR, FL, BL, BR], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }),
  toCube({ cp: [DFR, UFL, ULB, URF, DRB, DLF, DBL, UBR], co: [2, 0, 0, 1, 1, 0, 0, 2], ep: [FR, UF, UL, UB, BR, DF, DL, DB, DR, FL, BL, UR], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }),
  toCube({ cp: [UFL, DLF, ULB, UBR, URF, DFR, DBL, DRB], co: [1, 2, 0, 0, 2, 1, 0, 0], ep: [UR, FL, UL, UB, DR, FR, DL, DB, UF, DF, BL, BR], eo: [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0] }),
  toCube({ cp: [URF, UFL, ULB, UBR, DLF, DBL, DRB, DFR], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [UR, UF, UL, UB, DF, DL, DB, DR, FR, FL, BL, BR], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }),
  toCube({ cp: [URF, ULB, DBL, UBR, DFR, UFL, DLF, DRB], co: [0, 1, 2, 0, 0, 2, 1, 0], ep: [UR, UF, BL, UB, DR, DF, FL, DB, FR, UL, DL, BR], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] }),
  toCube({ cp: [URF, UFL, UBR, DRB, DFR, DLF, ULB, DBL], co: [0, 0, 1, 2, 0, 0, 2, 1], ep: [UR, UF, UL, BR, DR, DF, DL, BL, FR, FL, UB, DB], eo: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1] }),
];

const IDENT: Cube = toCube({
  cp: [0, 1, 2, 3, 4, 5, 6, 7],
  co: [0, 0, 0, 0, 0, 0, 0, 0],
  ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
  eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
});

function mul(a: Cube, m: Cube): Cube {
  const cp = new Int8Array(8);
  const co = new Int8Array(8);
  const ep = new Int8Array(12);
  const eo = new Int8Array(12);
  for (let to = 0; to < 8; to++) {
    const from = m.cp[to];
    cp[to] = a.cp[from];
    co[to] = (a.co[from] + m.co[to]) % 3;
  }
  for (let to = 0; to < 12; to++) {
    const from = m.ep[to];
    ep[to] = a.ep[from];
    eo[to] = (a.eo[from] + m.eo[to]) & 1;
  }
  return { cp, co, ep, eo };
}

function inverse(c: Cube): Cube {
  const cp = new Int8Array(8);
  const co = new Int8Array(8);
  const ep = new Int8Array(12);
  const eo = new Int8Array(12);
  for (let i = 0; i < 8; i++) cp[c.cp[i]] = i;
  for (let to = 0; to < 8; to++) co[to] = (3 - c.co[cp[to]]) % 3;
  for (let i = 0; i < 12; i++) ep[c.ep[i]] = i;
  for (let to = 0; to < 12; to++) eo[to] = (2 - c.eo[ep[to]]) & 1;
  return { cp, co, ep, eo };
}

const MOVE: Cube[] = [];
for (let face = 0; face < 6; face++) {
  const q1 = BASIC[face];
  const q2 = mul(q1, q1);
  MOVE.push(q1, q2, mul(q2, q1));
}

function cubeEqual(a: Cube, b: Cube): boolean {
  for (let i = 0; i < 8; i++) if (a.cp[i] !== b.cp[i] || a.co[i] !== b.co[i]) return false;
  for (let i = 0; i < 12; i++) if (a.ep[i] !== b.ep[i] || a.eo[i] !== b.eo[i]) return false;
  return true;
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
  const c: Cube = { cp: Int8Array.from(IDENT.cp), co: new Int8Array(8), ep: Int8Array.from(IDENT.ep), eo: new Int8Array(12) };
  const seenC = new Set<number>();
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    while (ori < 3 && s[CORNER_FACELET[i][ori]] !== 'U' && s[CORNER_FACELET[i][ori]] !== 'D') ori++;
    if (ori === 3) return null;
    const col0 = s[CORNER_FACELET[i][ori]];
    const col1 = s[CORNER_FACELET[i][(ori + 1) % 3]];
    const col2 = s[CORNER_FACELET[i][(ori + 2) % 3]];
    const j = CORNER_COLOR.findIndex((cc) => cc[0] === col0 && cc[1] === col1 && cc[2] === col2);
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

// ------------------------------------------------------------------------ 3D sticker geometry: URF3 + D4h (16)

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

function buildFaceletMap(fn: (x: number, y: number, z: number) => [number, number, number]): { pos: Int8Array; face: Int8Array } {
  const pos = new Int8Array(54);
  for (let i = 0; i < 54; i++) {
    const p = POINTS[i];
    const [qx, qy, qz] = fn(p[0], p[1], p[2]);
    const [nx, ny, nz] = fn(p[3], p[4], p[5]);
    const j = POINT_INDEX.get(`${qx},${qy},${qz},${nx},${ny},${nz}`);
    if (j === undefined) throw new Error('invalid cube symmetry');
    pos[i] = j;
  }
  const face = new Int8Array(6);
  for (let g = 0; g < 6; g++) face[g] = (pos[9 * g + 4] / 9) | 0;
  return { pos, face };
}

function applyMapToFacelets(s: string, m: { pos: Int8Array; face: Int8Array }): string {
  const out = new Array<string>(54);
  for (let i = 0; i < 54; i++) out[m.pos[i]] = FACES[m.face[FACES.indexOf(s[i])]];
  return out.join('');
}

function conjCubeByMap(c: Cube, m: { pos: Int8Array; face: Int8Array }): Cube {
  const res = fromFacelets(applyMapToFacelets(toFacelets(c), m));
  if (res === null) throw new Error('symmetry conjugation failed');
  return res;
}

const AXIS_MAPS = [
  buildFaceletMap((x, y, z) => [x, y, z]),
  buildFaceletMap((x, y, z) => [z, x, y]),
  buildFaceletMap((x, y, z) => [y, z, x]),
];
const AXIS_UNROT_MOVE = new Uint8Array(3 * 18);
for (let k = 0; k < 3; k++) {
  for (let m = 0; m < 18; m++) {
    const cm = conjCubeByMap(MOVE[m], AXIS_MAPS[k]);
    let found = -1;
    for (let m2 = 0; m2 < 18; m2++) if (cubeEqual(cm, MOVE[m2])) { found = m2; break; }
    if (found < 0) throw new Error('axis move match failed');
    AXIS_UNROT_MOVE[k * 18 + found] = m;
  }
}

// D4h 16 symmetries preserving the U-D axis
const SYM_MAPS: { pos: Int8Array; face: Int8Array }[] = [];
for (let a = 0; a < 2; a++) {
  for (let b = 0; b < 4; b++) {
    for (let c = 0; c < 2; c++) {
      SYM_MAPS.push(buildFaceletMap((x0, y0, z0) => {
        let x = x0, y = y0, z = z0;
        if (c === 1) x = -x;
        for (let t = 0; t < b; t++) { const nx = -z, nz = x; x = nx; z = nz; }
        if (a === 1) { x = -x; y = -y; }
        return [x, y, z];
      }));
    }
  }
}

const SYM_MULT = new Uint8Array(256);
const SYM_INV = new Uint8Array(16);
for (let s1 = 0; s1 < 16; s1++) {
  for (let s2 = 0; s2 < 16; s2++) {
    const comp = new Int8Array(54);
    for (let i = 0; i < 54; i++) comp[i] = SYM_MAPS[s1].pos[SYM_MAPS[s2].pos[i]];
    let match = -1;
    for (let s = 0; s < 16; s++) {
      let ok = true;
      for (let i = 0; i < 54; i++) if (SYM_MAPS[s].pos[i] !== comp[i]) { ok = false; break; }
      if (ok) { match = s; break; }
    }
    if (match < 0) throw new Error('D4h closure failed');
    SYM_MULT[(s1 << 4) | s2] = match;
    if (match === 0) SYM_INV[s1] = s2;
  }
}

const SYM_MOVE = new Uint8Array(16 * 18);
for (let s = 0; s < 16; s++) {
  for (let m = 0; m < 18; m++) {
    const cm = conjCubeByMap(MOVE[m], SYM_MAPS[s]);
    let found = -1;
    for (let m2 = 0; m2 < 18; m2++) if (cubeEqual(cm, MOVE[m2])) { found = m2; break; }
    if (found < 0) throw new Error('D4h move conjugation failed');
    SYM_MOVE[s * 18 + m] = found;
  }
}

// ------------------------------------------------------------------------------------------------ coordinates

const N_TWIST = 2187;
const N_FLIP = 2048;
const N_SLICE = 495;
const N_RAW_FS = N_FLIP * N_SLICE; // 1,013,760
const N_FS_SYM = 64430;
const N_CP_SYM = 2768;
const N_PERM8 = 40320;
const N_PERM4 = 24;

const getTwist = (c: Cube): number => {
  const co = c.co;
  return ((((((co[0] * 3 + co[1]) * 3 + co[2]) * 3 + co[3]) * 3 + co[4]) * 3 + co[5]) * 3 + co[6]);
};
const setTwist = (t: number): Cube => {
  const c: Cube = { cp: Int8Array.from(IDENT.cp), co: new Int8Array(8), ep: Int8Array.from(IDENT.ep), eo: new Int8Array(12) };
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
  const eo = c.eo;
  return (eo[0] << 10) | (eo[1] << 9) | (eo[2] << 8) | (eo[3] << 7) | (eo[4] << 6) | (eo[5] << 5) | (eo[6] << 4) | (eo[7] << 3) | (eo[8] << 2) | (eo[9] << 1) | eo[10];
};
const setFlip = (t: number): Cube => {
  const c: Cube = { cp: Int8Array.from(IDENT.cp), co: new Int8Array(8), ep: Int8Array.from(IDENT.ep), eo: new Int8Array(12) };
  let parity = 0;
  for (let i = 10; i >= 0; i--) {
    c.eo[i] = t % 2;
    t = (t / 2) | 0;
    parity += c.eo[i];
  }
  c.eo[11] = parity % 2;
  return c;
};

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
  const ep = c.ep;
  const mask =
    ((ep[0] >= 8 ? 1 : 0)) | ((ep[1] >= 8 ? 2 : 0)) | ((ep[2] >= 8 ? 4 : 0)) | ((ep[3] >= 8 ? 8 : 0)) |
    ((ep[4] >= 8 ? 16 : 0)) | ((ep[5] >= 8 ? 32 : 0)) | ((ep[6] >= 8 ? 64 : 0)) | ((ep[7] >= 8 ? 128 : 0)) |
    ((ep[8] >= 8 ? 256 : 0)) | ((ep[9] >= 8 ? 512 : 0)) | ((ep[10] >= 8 ? 1024 : 0)) | ((ep[11] >= 8 ? 2048 : 0));
  return MASK_TO_SLICE[mask];
};
const setSlice = (i: number): Cube => {
  const c: Cube = { cp: Int8Array.from(IDENT.cp), co: new Int8Array(8), ep: new Int8Array(12), eo: new Int8Array(12) };
  const mask = SLICE_TO_MASK[i];
  let a = 0, b = 8;
  for (let s = 0; s < 12; s++) c.ep[s] = (mask >> s) & 1 ? b++ : a++;
  return c;
};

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

// --------------------------------------------------------------------------------------- move & pruning tables

const MOVES2 = [0, 1, 2, 4, 7, 9, 10, 11, 13, 16];
const M_TO_K2 = new Int8Array(18).fill(-1);
MOVES2.forEach((m, k) => { M_TO_K2[m] = k; });
const SYM_MOVE2 = new Uint8Array(16 * 10);
for (let s = 0; s < 16; s++) {
  for (let k = 0; k < 10; k++) {
    const k2 = M_TO_K2[SYM_MOVE[s * 18 + MOVES2[k]]];
    if (k2 < 0) throw new Error('D4h did not preserve G1 move');
    SYM_MOVE2[s * 10 + k] = k2;
  }
}
const IN2 = new Uint8Array(18);
for (const m of MOVES2) IN2[m] = 1;
const NON_G1 = [3, 5, 6, 8, 12, 14, 15, 17];
const NON_G1_MASK = new Uint8Array(18);
for (const m of NON_G1) NON_G1_MASK[m] = 1;

const NEXT1: Int8Array[] = [];
const NEXT1_NONG1: Int8Array[] = [];
const NEXT2: Int8Array[] = [];
for (let last = 0; last < 7; last++) {
  const a: number[] = [];
  const ng: number[] = [];
  for (let face = 0; face < 6; face++) {
    if (last === 6 || (face !== last && face !== last - 3)) {
      for (let p = 0; p < 3; p++) {
        const m = face * 3 + p;
        a.push(m);
        if (NON_G1_MASK[m]) ng.push(m);
      }
    }
  }
  NEXT1.push(Int8Array.from(a));
  NEXT1_NONG1.push(Int8Array.from(ng));
  const b: number[] = [];
  MOVES2.forEach((m, k) => {
    const face = (m / 3) | 0;
    if (last === 6 || (face !== last && face !== last - 3)) b.push(k);
  });
  NEXT2.push(Int8Array.from(b));
}

const MCP = new Int8Array(18 * 8);
const MEP = new Int8Array(18 * 12);
const MCO = new Int8Array(18 * 8);
const MEO = new Int8Array(18 * 12);
const M_IS_SLICE = new Uint8Array(18 * 12); // 1 if MEP[m*12 + piece] >= 8
for (let m = 0; m < 18; m++) {
  for (let i = 0; i < 8; i++) { MCP[m * 8 + i] = MOVE[m].cp[i]; MCO[m * 8 + i] = MOVE[m].co[i]; }
  for (let i = 0; i < 12; i++) {
    MEP[m * 12 + i] = MOVE[m].ep[i];
    MEO[m * 12 + i] = MOVE[m].eo[i];
    M_IS_SLICE[m * 12 + i] = MOVE[m].ep[i] >= 8 ? 1 : 0;
  }
}

let twistMove: Uint16Array;
let twistConj: Uint16Array;
let flipMove: Uint16Array;
let sliceMove: Uint16Array;
let pruneTS: Uint8Array;     // 1.08 MiB L3-cache fast prefilter (Twist x Slice)
let pruneFS: Uint8Array;     // 1.01 MiB L3-cache fast prefilter (Flip x Slice)
let fsClassOfRaw: Int32Array;
let fsSymOfRaw: Uint8Array;
let fsMove: Int32Array;
let fsSelfSym: Uint16Array;
let pruneP1: Uint8Array;

let cpMove: Uint16Array;
let uedgeMove: Uint16Array;
let sliceP2Move: Uint8Array;
let pruneCS: Uint8Array;
let pruneES: Uint8Array;
let cpClassOfRaw: Int16Array;
let cpSymOfRaw: Uint8Array;
let cpP2SymMove: Int32Array;  // 2768 * 10: (nextCpCls << 4) | deltaSym
let ueConj: Uint16Array;      // 40320 * 16: conjugated UDEdgePerm
let pruneP2: Uint8Array;      // 55,802,880 bytes (4-bit exact 0..10, unvisited = 11 for CPermSym x UDEdgePerm!)

function moveTable1(n: number, set: (i: number) => Cube, get: (c: Cube) => number): Uint16Array {
  const t = new Uint16Array(n * 18);
  for (let i = 0; i < n; i++) {
    const base = set(i);
    for (let m = 0; m < 18; m++) t[i * 18 + m] = get(mul(base, MOVE[m]));
  }
  return t;
}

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
    const swap = frontier; frontier = next; next = swap;
    fn = nn;
  }
  return t;
}

function initTables(): void {
  twistMove = moveTable1(N_TWIST, setTwist, getTwist);
  flipMove = moveTable1(N_FLIP, setFlip, getFlip);
  sliceMove = moveTable1(N_SLICE, setSlice, getSlice);
  pruneTS = pairTable(N_TWIST, N_SLICE, twistMove, sliceMove, 18);
  pruneFS = pairTable(N_FLIP, N_SLICE, flipMove, sliceMove, 18);

  twistConj = new Uint16Array(N_TWIST * 16);
  const flipConj = new Uint16Array(N_FLIP * 16);
  const sliceConj = new Uint16Array(N_SLICE * 16);

  const symCornerSlot = new Int8Array(16 * 8);
  const symCornerFlipOri = new Int8Array(16);
  const symEdgeSlot = new Int8Array(16 * 12);
  const symEdgeFlip = new Int8Array(16 * 12);

  for (let s = 0; s < 16; s++) {
    const map = SYM_MAPS[s];
    symCornerFlipOri[s] = s & 1;
    for (let i = 0; i < 8; i++) {
      const destSticker = map.pos[CORNER_FACELET[i][0]];
      let destSlot = -1;
      for (let j = 0; j < 8; j++) {
        if (CORNER_FACELET[j][0] === destSticker || CORNER_FACELET[j][1] === destSticker || CORNER_FACELET[j][2] === destSticker) {
          destSlot = j; break;
        }
      }
      symCornerSlot[s * 8 + i] = destSlot;
    }
    for (let i = 0; i < 12; i++) {
      const dest0 = map.pos[EDGE_FACELET[i][0]];
      let destSlot = -1, flipped = 0;
      for (let j = 0; j < 12; j++) {
        if (EDGE_FACELET[j][0] === dest0) { destSlot = j; flipped = 0; break; }
        if (EDGE_FACELET[j][1] === dest0) { destSlot = j; flipped = 1; break; }
      }
      symEdgeSlot[s * 12 + i] = destSlot;
      symEdgeFlip[s * 12 + i] = flipped;
    }
  }

  const tmpCo = new Int8Array(8);
  const tmpCo2 = new Int8Array(8);
  for (let t = 0; t < N_TWIST; t++) {
    let v = t, parity = 0;
    for (let i = 6; i >= 0; i--) { const o = v % 3; v = (v / 3) | 0; tmpCo[i] = o; parity += o; }
    tmpCo[7] = (3 - (parity % 3)) % 3;
    for (let s = 0; s < 16; s++) {
      const mir = symCornerFlipOri[s];
      const off = s * 8;
      for (let i = 0; i < 8; i++) {
        const o = tmpCo[i];
        tmpCo2[symCornerSlot[off + i]] = mir ? (o === 0 ? 0 : 3 - o) : o;
      }
      let out = 0;
      for (let i = 0; i < 7; i++) out = 3 * out + tmpCo2[i];
      twistConj[(t << 4) | s] = out;
    }
  }

  const deltaFlip = new Uint8Array(16 * 2 * 12);
  for (let s = 0; s < 16; s++) {
    const map = SYM_MAPS[s];
    for (let pieceType = 0; pieceType < 2; pieceType++) {
      const pieceCol = pieceType === 0 ? EDGE_COLOR[0] : EDGE_COLOR[8];
      const mappedA = FACES[map.face[FACES.indexOf(pieceCol[0])]];
      const mappedB = FACES[map.face[FACES.indexOf(pieceCol[1])]];
      const pieceSwapped = EDGE_COLOR.findIndex((ec) => ec[0] === mappedA && ec[1] === mappedB) < 0 ? 1 : 0;
      for (let i = 0; i < 12; i++) deltaFlip[(s * 2 + pieceType) * 12 + i] = symEdgeFlip[s * 12 + i] ^ pieceSwapped;
    }
  }

  const sliceDeltaMask = new Uint16Array(N_SLICE * 16);
  for (let sl = 0; sl < N_SLICE; sl++) {
    const mask = SLICE_TO_MASK[sl];
    for (let s = 0; s < 16; s++) {
      let newMask = 0, xorMask = 0;
      const slotOff = s * 12;
      const df0 = (s * 2) * 12;
      const df1 = (s * 2 + 1) * 12;
      for (let i = 0; i < 12; i++) {
        const isSlice = (mask >> i) & 1;
        const j = symEdgeSlot[slotOff + i];
        if (isSlice) newMask |= 1 << j;
        const df = isSlice ? deltaFlip[df1 + i] : deltaFlip[df0 + i];
        if (df && j < 11) xorMask |= 1 << (10 - j);
      }
      sliceConj[(sl << 4) | s] = MASK_TO_SLICE[newMask];
      sliceDeltaMask[(sl << 4) | s] = xorMask;
    }
  }

  for (let fl = 0; fl < N_FLIP; fl++) {
    let parity = 0;
    for (let i = 0; i < 11; i++) parity ^= (fl >> (10 - i)) & 1;
    for (let s = 0; s < 16; s++) {
      const slotOff = s * 12;
      let out = 0;
      for (let i = 0; i < 12; i++) {
        const bit = i < 11 ? ((fl >> (10 - i)) & 1) : parity;
        if (bit) {
          const j = symEdgeSlot[slotOff + i];
          if (j < 11) out |= 1 << (10 - j);
        }
      }
      flipConj[(fl << 4) | s] = out;
    }
  }

  fsClassOfRaw = new Int32Array(N_RAW_FS).fill(-1);
  fsSymOfRaw = new Uint8Array(N_RAW_FS);
  const rawOfClass = new Int32Array(N_FS_SYM);
  fsSelfSym = new Uint16Array(N_FS_SYM);
  let clsCount = 0;
  for (let raw = 0; raw < N_RAW_FS; raw++) {
    if (fsClassOfRaw[raw] !== -1) continue;
    const fl = (raw / N_SLICE) | 0;
    const sl = raw - fl * N_SLICE;
    const cls = clsCount++;
    rawOfClass[cls] = raw;
    let selfMask = 0;
    for (let s = 0; s < 16; s++) {
      const fl2 = flipConj[(fl << 4) | s] ^ sliceDeltaMask[(sl << 4) | s];
      const sl2 = sliceConj[(sl << 4) | s];
      const raw2 = fl2 * N_SLICE + sl2;
      if (raw2 === raw) selfMask |= 1 << s;
      if (fsClassOfRaw[raw2] === -1) {
        fsClassOfRaw[raw2] = cls;
        fsSymOfRaw[raw2] = SYM_INV[s];
      }
    }
    fsSelfSym[cls] = selfMask;
  }

  fsMove = new Int32Array(N_FS_SYM * 18);
  for (let cls = 0; cls < N_FS_SYM; cls++) {
    const raw = rawOfClass[cls];
    const fl = (raw / N_SLICE) | 0;
    const sl = raw - fl * N_SLICE;
    const flBase = fl * 18, slBase = sl * 18, outBase = cls * 18;
    for (let m = 0; m < 18; m++) {
      const nRaw = flipMove[flBase + m] * N_SLICE + sliceMove[slBase + m];
      fsMove[outBase + m] = (fsClassOfRaw[nRaw] << 4) | fsSymOfRaw[nRaw];
    }
  }

  // Forward BFS depths 0..7 (marks all ~48.6M states of depth <= 8; remaining unvisited states -> 9)
  const N_P1 = N_FS_SYM * N_TWIST;
  pruneP1 = new Uint8Array((N_P1 + 1) >>> 1).fill(0xff);
  pruneP1[0] = 0xf0;
  let curQ = new Int32Array(6_000_000);
  let nxtQ = new Int32Array(6_000_000);
  curQ[0] = 0;
  let curLen = 1;
  for (let d = 0; d <= 7; d++) {
    const nd = d + 1;
    const ndHi = nd << 4;
    let nxtLen = 0;
    const keepNext = d < 7;
    for (let qi = 0; qi < curLen; qi++) {
      const idx = curQ[qi];
      const cls = (idx / N_TWIST) | 0;
      const tw = idx - cls * N_TWIST;
      const fsOff = cls * 18, twOff = tw * 18;
      for (let m = 0; m < 18; m++) {
        const pk = fsMove[fsOff + m];
        const nc = pk >>> 4;
        const ds = pk & 15;
        const nt = twistConj[(twistMove[twOff + m] << 4) | ds];
        const nIdx = nc * N_TWIST + nt;
        const byteIdx = nIdx >>> 1;
        const b = pruneP1[byteIdx];
        if ((nIdx & 1) === 0) {
          if ((b & 0x0f) !== 0x0f) continue;
          pruneP1[byteIdx] = (b & 0xf0) | nd;
        } else {
          if ((b & 0xf0) !== 0xf0) continue;
          pruneP1[byteIdx] = (b & 0x0f) | ndHi;
        }
        if (keepNext) nxtQ[nxtLen++] = nIdx;
        let sm = fsSelfSym[nc];
        if (sm !== 1) {
          sm >>>= 1;
          for (let s = 1; sm !== 0; s++, sm >>>= 1) {
            if ((sm & 1) === 0) continue;
            const st = twistConj[(nt << 4) | s];
            const sIdx = nc * N_TWIST + st;
            const sbIdx = sIdx >>> 1;
            const sb = pruneP1[sbIdx];
            if ((sIdx & 1) === 0) {
              if ((sb & 0x0f) !== 0x0f) continue;
              pruneP1[sbIdx] = (sb & 0xf0) | nd;
            } else {
              if ((sb & 0xf0) !== 0xf0) continue;
              pruneP1[sbIdx] = (sb & 0x0f) | ndHi;
            }
            if (keepNext) nxtQ[nxtLen++] = sIdx;
          }
        }
      }
    }
    const tmp = curQ; curQ = nxtQ; nxtQ = tmp;
    curLen = nxtLen;
  }
  curQ = new Int32Array(0);
  nxtQ = new Int32Array(0);
  for (let i = 0; i < pruneP1.length; i++) {
    let b = pruneP1[i];
    if ((b & 0x0f) === 0x0f) b = (b & 0xf0) | 9;
    if ((b & 0xf0) === 0xf0) b = (b & 0x0f) | (9 << 4);
    pruneP1[i] = b;
  }

  // Phase-2 move & pruning tables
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
  pruneCS = pairTable(N_PERM8, N_PERM4, cpMove, sliceP2Move, 10);
  pruneES = pairTable(N_PERM8, N_PERM4, uedgeMove, sliceP2Move, 10);

  // Strong Phase-2 Pruning Table: CPermSym(2,768) x UDEdgePerm(40,320) = 111,605,760 states (53.2 MiB, exact 0..10, unvisited = 11!)
  cpClassOfRaw = new Int16Array(N_PERM8).fill(-1);
  cpSymOfRaw = new Uint8Array(N_PERM8);
  const cpRawOfClass = new Int32Array(N_CP_SYM);
  const cpSelfSym = new Uint16Array(N_CP_SYM);
  const pTmp = new Int8Array(8);
  let cpClsCnt = 0;
  for (let raw = 0; raw < N_PERM8; raw++) {
    if (cpClassOfRaw[raw] !== -1) continue;
    const p = permUnrank(raw, 8);
    const cls = cpClsCnt++;
    cpRawOfClass[cls] = raw;
    let selfMask = 0;
    for (let s = 0; s < 16; s++) {
      const off = s * 8;
      for (let i = 0; i < 8; i++) pTmp[symCornerSlot[off + i]] = symCornerSlot[off + p[i]];
      const raw2 = permRank(pTmp, 0, 8);
      if (raw2 === raw) selfMask |= 1 << s;
      if (cpClassOfRaw[raw2] === -1) {
        cpClassOfRaw[raw2] = cls;
        cpSymOfRaw[raw2] = SYM_INV[s];
      }
    }
    cpSelfSym[cls] = selfMask;
  }
  if (cpClsCnt !== N_CP_SYM) throw new Error(`expected ${N_CP_SYM} CPerm classes, got ${cpClsCnt}`);

  cpP2SymMove = new Int32Array(N_CP_SYM * 10);
  for (let cls = 0; cls < N_CP_SYM; cls++) {
    const raw = cpRawOfClass[cls];
    const inOff = raw * 10, outOff = cls * 10;
    for (let k = 0; k < 10; k++) {
      const nRaw = cpMove[inOff + k];
      cpP2SymMove[outOff + k] = (cpClassOfRaw[nRaw] << 4) | cpSymOfRaw[nRaw];
    }
  }

  ueConj = new Uint16Array(N_PERM8 * 16);
  for (let raw = 0; raw < N_PERM8; raw++) {
    const p = permUnrank(raw, 8);
    const base = raw << 4;
    for (let s = 0; s < 16; s++) {
      const off = s * 12;
      for (let i = 0; i < 8; i++) pTmp[symEdgeSlot[off + i]] = symEdgeSlot[off + p[i]];
      ueConj[base | s] = permRank(pTmp, 0, 8);
    }
  }

  // Forward BFS depths 0..9 (expands ~3.5M states -> marks all ~16M states of d2 <= 10; remaining -> 11)
  const N_P2 = N_CP_SYM * N_PERM8;
  pruneP2 = new Uint8Array((N_P2 + 1) >>> 1).fill(0xff);
  pruneP2[0] = 0xf0;
  let q2Cur = new Int32Array(3_500_000);
  let q2Nxt = new Int32Array(3_500_000);
  q2Cur[0] = 0;
  let q2Len = 1;
  for (let d = 0; d <= 9; d++) {
    const nd = d + 1;
    const ndHi = nd << 4;
    let nxtLen = 0;
    const keepNext = d < 9;
    for (let qi = 0; qi < q2Len; qi++) {
      const idx = q2Cur[qi];
      const cls = (idx / N_PERM8) | 0;
      const ue = idx - cls * N_PERM8;
      const cOff = cls * 10, uOff = ue * 10;
      for (let k = 0; k < 10; k++) {
        const pk = cpP2SymMove[cOff + k];
        const nc = pk >>> 4;
        const ds = pk & 15;
        const nue = ueConj[(uedgeMove[uOff + k] << 4) | ds];
        const nIdx = nc * N_PERM8 + nue;
        const bIdx = nIdx >>> 1;
        const b = pruneP2[bIdx];
        if ((nIdx & 1) === 0) {
          if ((b & 0x0f) !== 0x0f) continue;
          pruneP2[bIdx] = (b & 0xf0) | nd;
        } else {
          if ((b & 0xf0) !== 0xf0) continue;
          pruneP2[bIdx] = (b & 0x0f) | ndHi;
        }
        if (keepNext) q2Nxt[nxtLen++] = nIdx;
        let sm = cpSelfSym[nc];
        if (sm !== 1) {
          sm >>>= 1;
          for (let s = 1; sm !== 0; s++, sm >>>= 1) {
            if ((sm & 1) === 0) continue;
            const sue = ueConj[(nue << 4) | s];
            const sIdx = nc * N_PERM8 + sue;
            const sbIdx = sIdx >>> 1;
            const sb = pruneP2[sbIdx];
            if ((sIdx & 1) === 0) {
              if ((sb & 0x0f) !== 0x0f) continue;
              pruneP2[sbIdx] = (sb & 0xf0) | nd;
            } else {
              if ((sb & 0xf0) !== 0xf0) continue;
              pruneP2[sbIdx] = (sb & 0x0f) | ndHi;
            }
            if (keepNext) q2Nxt[nxtLen++] = sIdx;
          }
        }
      }
    }
    const tmpQ = q2Cur; q2Cur = q2Nxt; q2Nxt = tmpQ;
    q2Len = nxtLen;
  }
  q2Cur = new Int32Array(0);
  q2Nxt = new Int32Array(0);
  for (let i = 0; i < pruneP2.length; i++) {
    let b = pruneP2[i];
    if ((b & 0x0f) === 0x0f) b = (b & 0xf0) | 11;
    if ((b & 0xf0) === 0xf0) b = (b & 0x0f) | (11 << 4);
    pruneP2[i] = b;
  }

  // Self-test pruneP2 admissibility on random G1 scrambles of length 1..10
  {
    let seed = 9876543;
    const rng = () => ((seed = (seed * 1664525 + 1013904223) >>> 0), seed);
    for (let trial = 0; trial < 30; trial++) {
      let c = IDENT;
      let lastF = 6;
      for (let len = 1; len <= 10; len++) {
        const nxt = NEXT2[lastF];
        const m = MOVES2[nxt[rng() % nxt.length]];
        c = mul(c, MOVE[m]);
        lastF = (m / 3) | 0;
        const cp = permRank(c.cp, 0, 8);
        const ue = permRank(c.ep, 0, 8);
        const h = p2Dist(cpClassOfRaw[cp], cpSymOfRaw[cp], ue);
        if (h > len) throw new Error(`pruneP2 inadmissible: len=${len} h=${h}`);
      }
    }
  }
}

// ------------------------------------------------------------------------------- Exact-P1 Two-Phase Search

function p1Dist(cls: number, sym: number, twist: number): number {
  const idx = cls * N_TWIST + twistConj[(twist << 4) | sym];
  return (idx & 1) === 0 ? (pruneP1[idx >>> 1] & 0x0f) : (pruneP1[idx >>> 1] >>> 4);
}

function p2Dist(cpCls: number, cpSym: number, ue: number): number {
  const idx = cpCls * N_PERM8 + ueConj[(ue << 4) | cpSym];
  return (idx & 1) === 0 ? (pruneP2[idx >>> 1] & 0x0f) : (pruneP2[idx >>> 1] >>> 4);
}

const gPath = new Int8Array(48);
const gLcp = new Int8Array(8);
const gLcp2 = new Int8Array(8);
const gLep = new Int8Array(12);
const gLep2 = new Int8Array(12);
const gSl = [0, 0, 0, 0];

function searchTwoPhase(
  cube: Cube,
  maxLen: number,
  maxD1: number,
  maxD2: number,
  nodeBudget: number,
  p2Cap: number,
): number[] | null {
  if (maxLen < 0) return null;
  const raw0 = getFlip(cube) * N_SLICE + getSlice(cube);
  const cls0 = fsClassOfRaw[raw0];
  const sym0 = fsSymOfRaw[raw0];
  const tw0 = getTwist(cube);
  const h0 = p1Dist(cls0, sym0, tw0);
  const d1Limit = maxD1 < maxLen ? maxD1 : maxLen;
  if (h0 > d1Limit) return null;

  let best: number[] | null = null;
  let bestLen = maxLen + 1;
  let spent = 0;
  let stop = false;
  let p2Left = 0;

  function phase2(depth: number, togo: number, cp: number, cpCls: number, cpSym: number, ue: number, sp: number, last: number): boolean {
    if (--p2Left < 0 || ++spent > nodeBudget) {
      if (spent > nodeBudget) stop = true;
      return false;
    }
    const a = pruneCS[cp * N_PERM4 + sp];
    const b = pruneES[ue * N_PERM4 + sp];
    let h = a > b ? a : b;
    if (h > togo) return false;
    if (togo < 11) {
      const h2 = p2Dist(cpCls, cpSym, ue);
      if (h2 > togo) return false;
      if (h2 > h) h = h2;
    }
    if (togo === 0) return true;
    const nxt = NEXT2[last];
    const cpOff = cp * 10, cClsOff = cpCls * 10, cSymOff = cpSym * 10, ueOff = ue * 10, spOff = sp * 10;
    for (let q = 0; q < nxt.length; q++) {
      const k = nxt[q];
      const m = MOVES2[k];
      const pk = cpP2SymMove[cClsOff + SYM_MOVE2[cSymOff + k]];
      const nCls = pk >>> 4;
      const nSym = SYM_MULT[((pk & 15) << 4) | cpSym];
      gPath[depth] = m;
      if (phase2(depth + 1, togo - 1, cpMove[cpOff + k], nCls, nSym, uedgeMove[ueOff + k], sliceP2Move[spOff + k], (m / 3) | 0)) return true;
      if (stop || p2Left < 0) return false;
    }
    return false;
  }

  function startPhase2(d1: number): void {
    const allowedD2 = bestLen - 1 - d1;
    if (allowedD2 < 0) return;
    const capD2 = allowedD2 < maxD2 ? allowedD2 : maxD2;
    const ccp = cube.cp, cep = cube.ep;
    for (let i = 0; i < 8; i++) gLcp[i] = ccp[i];
    for (let i = 0; i < 12; i++) gLep[i] = cep[i];
    for (let s = 0; s < d1; s++) {
      const m = gPath[s];
      const m8 = m * 8, m12 = m * 12;
      for (let to = 0; to < 8; to++) gLcp2[to] = gLcp[MCP[m8 + to]];
      for (let to = 0; to < 12; to++) gLep2[to] = gLep[MEP[m12 + to]];
      for (let i = 0; i < 8; i++) gLcp[i] = gLcp2[i];
      for (let i = 0; i < 12; i++) gLep[i] = gLep2[i];
    }
    const cp = permRank(gLcp, 0, 8);
    const ue = permRank(gLep, 0, 8);
    for (let i = 0; i < 4; i++) gSl[i] = gLep[8 + i] - 8;
    const sp = permRank(gSl, 0, 4);
    const a = pruneCS[cp * N_PERM4 + sp];
    const b = pruneES[ue * N_PERM4 + sp];
    let d2min = a > b ? a : b;
    if (d2min > capD2) return;
    const cpCls = cpClassOfRaw[cp];
    const cpSym = cpSymOfRaw[cp];
    const h2 = p2Dist(cpCls, cpSym, ue);
    if (h2 > d2min) d2min = h2;
    if (d2min > capD2) return;
    const last = d1 === 0 ? 6 : (gPath[d1 - 1] / 3) | 0;
    p2Left = p2Cap;
    for (let d2 = d2min; d2 <= capD2 && d1 + d2 < bestLen; d2++) {
      if (phase2(d1, d2, cp, cpCls, cpSym, ue, sp, last)) {
        best = Array.from(gPath.subarray(0, d1 + d2));
        bestLen = d1 + d2;
        return;
      }
      if (stop || p2Left < 0) return;
    }
  }

  function phase1(depth: number, togo: number, cls: number, sym: number, tw: number, last: number): void {
    if (++spent > nodeBudget) { stop = true; return; }
    if (togo === 0) {
      if (cls === 0 && tw === 0) startPhase2(depth);
      return;
    }
    const nxt = NEXT1[last];
    const clsOff = cls * 18;
    const symOff = sym * 18;
    const twOff = tw * 18;
    const rem = togo - 1;
    const checkPrune = rem < 9;
    const lastStep = rem === 0;
    for (let q = 0; q < nxt.length; q++) {
      const m = nxt[q];
      if (lastStep && IN2[m] !== 0) continue;
      const pk = fsMove[clsOff + SYM_MOVE[symOff + m]];
      const nc = pk >>> 4;
      const ns = SYM_MULT[((pk & 15) << 4) | sym];
      const nt = twistMove[twOff + m];
      if (checkPrune) {
        if (lastStep) {
          if (nc !== 0 || nt !== 0) continue;
        } else if (p1Dist(nc, ns, nt) > rem) {
          continue;
        }
      }
      gPath[depth] = m;
      phase1(depth + 1, rem, nc, ns, nt, (m / 3) | 0);
      if (stop) return;
    }
  }

  for (let d1 = h0; d1 <= d1Limit && d1 < bestLen && !stop; d1++) phase1(0, d1, cls0, sym0, tw0, 6);
  return best;
}

// ------------------------------------------------------------------------------------------------------ driver

interface View { inv: boolean; k: number; cube: Cube }

function makeViews(c: Cube): View[] {
  const views: View[] = [];
  for (const inv of [false, true]) {
    const base = inv ? inverse(c) : c;
    for (let k = 0; k < 3; k++) {
      views.push({ inv, k, cube: k === 0 ? base : conjCubeByMap(base, AXIS_MAPS[k]) });
    }
  }
  return views;
}

function backToOriginal(moves: number[], view: View): number[] {
  const unrot = moves.map((m) => AXIS_UNROT_MOVE[view.k * 18 + m]);
  if (!view.inv) return unrot;
  return unrot.reverse().map((m) => ((m / 3) | 0) * 3 + (2 - (m % 3)));
}

function solvesArr(c: Cube, moves: number[]): boolean {
  let cur = c;
  for (const m of moves) cur = mul(cur, MOVE[m]);
  return isSolved(cur);
}

function simplifyMoves(moves: number[]): number[] {
  const out: number[] = [];
  for (const m of moves) {
    out.push(m);
    while (out.length >= 2) {
      const n = out.length;
      const a = out[n - 2], b = out[n - 1];
      const fa = (a / 3) | 0, fb = (b / 3) | 0;
      if (fa === fb) {
        const p = ((a % 3) + 1 + (b % 3) + 1) % 4;
        out.length -= 2;
        if (p !== 0) out.push(fa * 3 + (p - 1));
      } else if (out.length >= 3 && Math.abs(fa - fb) === 3 && ((out[n - 3] / 3) | 0) === fb) {
        const prev = out[n - 3];
        const p = ((prev % 3) + 1 + (b % 3) + 1) % 4;
        out.length -= 3;
        if (p !== 0) out.push(fb * 3 + (p - 1));
        out.push(a);
      } else {
        break;
      }
    }
  }
  return out;
}

function leftMulInto(m: number, src: Cube, dst: Cube): void {
  const m8 = m * 8, m12 = m * 12;
  const scp = src.cp, sco = src.co, sep = src.ep, seo = src.eo;
  const dcp = dst.cp, dco = dst.co, dep = dst.ep, deo = dst.eo;
  for (let to = 0; to < 8; to++) {
    const fr = scp[to];
    dcp[to] = MCP[m8 + fr];
    const o = MCO[m8 + fr] + sco[to];
    dco[to] = o >= 3 ? o - 3 : o;
  }
  for (let to = 0; to < 12; to++) {
    const fr = sep[to];
    dep[to] = MEP[m12 + fr];
    deo[to] = MEO[m12 + fr] ^ seo[to];
  }
}

// Ultra-fast zero-write root filter for left-multiplying `src` by move `m` (checks L3-cache pruneTS -> pruneFS -> 67MB pruneP1!)
function passesLeftMulFilter(m: number, src: Cube, maxD1: number): boolean {
  const m8 = m * 8, m12 = m * 12;
  const scp = src.cp, sco = src.co, sep = src.ep, seo = src.eo;
  // 1. Compute Twist (7 ops) and Slice (12 ops) without writing any array
  let t0 = MCO[m8 + scp[0]] + sco[0]; if (t0 >= 3) t0 -= 3;
  let t1 = MCO[m8 + scp[1]] + sco[1]; if (t1 >= 3) t1 -= 3;
  let t2 = MCO[m8 + scp[2]] + sco[2]; if (t2 >= 3) t2 -= 3;
  let t3 = MCO[m8 + scp[3]] + sco[3]; if (t3 >= 3) t3 -= 3;
  let t4 = MCO[m8 + scp[4]] + sco[4]; if (t4 >= 3) t4 -= 3;
  let t5 = MCO[m8 + scp[5]] + sco[5]; if (t5 >= 3) t5 -= 3;
  let t6 = MCO[m8 + scp[6]] + sco[6]; if (t6 >= 3) t6 -= 3;
  const tw = (((((t0 * 3 + t1) * 3 + t2) * 3 + t3) * 3 + t4) * 3 + t5) * 3 + t6;

  const mask =
    (M_IS_SLICE[m12 + sep[0]]) | (M_IS_SLICE[m12 + sep[1]] << 1) | (M_IS_SLICE[m12 + sep[2]] << 2) | (M_IS_SLICE[m12 + sep[3]] << 3) |
    (M_IS_SLICE[m12 + sep[4]] << 4) | (M_IS_SLICE[m12 + sep[5]] << 5) | (M_IS_SLICE[m12 + sep[6]] << 6) | (M_IS_SLICE[m12 + sep[7]] << 7) |
    (M_IS_SLICE[m12 + sep[8]] << 8) | (M_IS_SLICE[m12 + sep[9]] << 9) | (M_IS_SLICE[m12 + sep[10]] << 10) | (M_IS_SLICE[m12 + sep[11]] << 11);
  const sl = MASK_TO_SLICE[mask];
  if (pruneTS[tw * N_SLICE + sl] > maxD1) return false;

  // 2. Compute Flip (11 ops) and check L3-cache pruneFS
  const fl =
    ((MEO[m12 + sep[0]] ^ seo[0]) << 10) | ((MEO[m12 + sep[1]] ^ seo[1]) << 9) | ((MEO[m12 + sep[2]] ^ seo[2]) << 8) |
    ((MEO[m12 + sep[3]] ^ seo[3]) << 7) | ((MEO[m12 + sep[4]] ^ seo[4]) << 6) | ((MEO[m12 + sep[5]] ^ seo[5]) << 5) |
    ((MEO[m12 + sep[6]] ^ seo[6]) << 4) | ((MEO[m12 + sep[7]] ^ seo[7]) << 3) | ((MEO[m12 + sep[8]] ^ seo[8]) << 2) |
    ((MEO[m12 + sep[9]] ^ seo[9]) << 1) | (MEO[m12 + sep[10]] ^ seo[10]);
  if (pruneFS[fl * N_SLICE + sl] > maxD1) return false;

  // 3. Exact 67MB pruneP1 check (reached by only ~20% of shifts!)
  const raw = fl * N_SLICE + sl;
  return p1Dist(fsClassOfRaw[raw], fsSymOfRaw[raw], tw) <= maxD1;
}

function emptyCube(): Cube {
  return { cp: new Int8Array(8), co: new Int8Array(8), ep: new Int8Array(12), eo: new Int8Array(12) };
}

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
    bests.push(c !== null && isSolved(c) ? [] : null);
  }

  const tryImprove = (i: number, vw: View, found: number[] | null, suffix: number[]): void => {
    if (found === null) return;
    for (let s = 0; s < suffix.length; s++) found.push(suffix[s]);
    const sol = simplifyMoves(backToOriginal(found, vw));
    const b = bests[i];
    if (solvesArr(cubes[i]!, sol) && (b === null || sol.length < b.length)) bests[i] = sol;
  };

  // Stage 0: |C|=0 deep 6-view Two-Phase (d1 <= 11, d2 <= 13 with strong pruneP2!)
  for (let i = 0; i < ids.length; i++) {
    if (cubes[i] === null || (bests[i] !== null && bests[i]!.length === 0)) continue;
    for (let v = 0; v < 6; v++) {
      const b = bests[i];
      const found = searchTwoPhase(views[i][v].cube, b === null ? 24 : b.length - 1, 11, 13, 150_000, 3_000);
      tryImprove(i, views[i][v], found, []);
    }
    if (bests[i] === null) {
      for (let v = 0; v < 6 && bests[i] === null; v++) {
        tryImprove(i, views[i][v], searchTwoPhase(views[i][v].cube, 28, 12, 16, 300_000, 10_000), []);
      }
    }
    if (bests[i] === null) {
      tryImprove(i, views[i][0], searchTwoPhase(views[i][0].cube, 30, 14, 18, Infinity, 50_000), []);
    }
  }

  const buf1 = emptyCube();
  const buf2 = emptyCube();
  const buf3 = emptyCube();
  const buf4 = emptyCube();
  const buf5 = emptyCube();
  const buf6 = emptyCube();

  // Stage 1: |C|=1 G1-Sandwich (48 shifts/cube, d1 <= 10, d2 <= 13)
  for (let i = 0; i < ids.length; i++) {
    if (cubes[i] === null) continue;
    for (let v = 0; v < 6; v++) {
      const vw = views[i][v];
      for (let pi = 0; pi < NON_G1.length; pi++) {
        const b = bests[i]!;
        if (b.length <= 13) break;
        const p1 = NON_G1[pi];
        leftMulInto(p1, vw.cube, buf1);
        tryImprove(i, vw, searchTwoPhase(buf1, b.length - 2, 10, 13, 15_000, 1_500), [p1]);
      }
    }
  }

  // Stage 2: |C|=2 G1-Sandwich (~648 shifts/cube, d1 <= 10, d2 <= 13)
  for (let i = 0; i < ids.length; i++) {
    if (cubes[i] === null) continue;
    for (let v = 0; v < 6; v++) {
      const vw = views[i][v];
      for (let p1 = 0; p1 < 18; p1++) {
        leftMulInto(p1, vw.cube, buf1);
        const nxt = NEXT1[(p1 / 3) | 0];
        for (let qi = 0; qi < nxt.length; qi++) {
          const p2 = nxt[qi];
          if (!NON_G1_MASK[p2]) continue;
          const b = bests[i]!;
          if (b.length <= 13) break;
          leftMulInto(p2, buf1, buf2);
          tryImprove(i, vw, searchTwoPhase(buf2, b.length - 3, 10, 13, 8_000, 1_200), [p2, p1]);
        }
      }
    }
  }

  // Stage 3: |C|=3 G1-Sandwich (~8,748 shifts/cube, d1 <= 9, d2 <= 12)
  for (let i = 0; i < ids.length; i++) {
    if (cubes[i] === null) continue;
    for (let v = 0; v < 6; v++) {
      const vw = views[i][v];
      for (let p1 = 0; p1 < 18; p1++) {
        leftMulInto(p1, vw.cube, buf1);
        const nxt1 = NEXT1[(p1 / 3) | 0];
        for (let qi = 0; qi < nxt1.length; qi++) {
          const p2 = nxt1[qi];
          leftMulInto(p2, buf1, buf2);
          const nxt2 = NEXT1[(p2 / 3) | 0];
          for (let ri = 0; ri < nxt2.length; ri++) {
            const p3 = nxt2[ri];
            if (!NON_G1_MASK[p3]) continue;
            const b = bests[i]!;
            if (b.length <= 14) break;
            leftMulInto(p3, buf2, buf3);
            tryImprove(i, vw, searchTwoPhase(buf3, b.length - 4, 9, 12, 4_000, 1_000), [p3, p2, p1]);
          }
        }
      }
    }
  }

  // Stage 4: |C|=4 G1-Sandwich (~118k shifts/cube, d1 <= 8, d2 <= 12)
  for (let i = 0; i < ids.length; i++) {
    if (cubes[i] === null || bests[i]!.length <= 15) continue;
    for (let v = 0; v < 6; v++) {
      const vw = views[i][v];
      for (let p1 = 0; p1 < 18; p1++) {
        leftMulInto(p1, vw.cube, buf1);
        const nxt1 = NEXT1[(p1 / 3) | 0];
        for (let qi = 0; qi < nxt1.length; qi++) {
          const p2 = nxt1[qi];
          leftMulInto(p2, buf1, buf2);
          const nxt2 = NEXT1[(p2 / 3) | 0];
          for (let ri = 0; ri < nxt2.length; ri++) {
            const p3 = nxt2[ri];
            leftMulInto(p3, buf2, buf3);
            const nxt3 = NEXT1_NONG1[(p3 / 3) | 0];
            for (let si = 0; si < nxt3.length; si++) {
              const p4 = nxt3[si];
              const b = bests[i]!;
              if (b.length <= 15) break;
              if (!passesLeftMulFilter(p4, buf3, 8)) continue;
              leftMulInto(p4, buf3, buf4);
              tryImprove(i, vw, searchTwoPhase(buf4, b.length - 5, 8, 12, 2_000, 800), [p4, p3, p2, p1]);
            }
          }
        }
      }
    }
  }

  // Stage 5: |C|=5 G1-Sandwich (cubes >= 17; d1 <= 7, d2 <= 12 => 96% pruned via L3+P1 filter!)
  for (let i = 0; i < ids.length; i++) {
    if (cubes[i] === null || bests[i]!.length < 17) continue;
    for (let v = 0; v < 6; v++) {
      if (bests[i]!.length < 17) break;
      const vw = views[i][v];
      for (let p1 = 0; p1 < 18; p1++) {
        leftMulInto(p1, vw.cube, buf1);
        const nxt1 = NEXT1[(p1 / 3) | 0];
        for (let qi = 0; qi < nxt1.length; qi++) {
          const p2 = nxt1[qi];
          leftMulInto(p2, buf1, buf2);
          const nxt2 = NEXT1[(p2 / 3) | 0];
          for (let ri = 0; ri < nxt2.length; ri++) {
            const p3 = nxt2[ri];
            leftMulInto(p3, buf2, buf3);
            const nxt3 = NEXT1[(p3 / 3) | 0];
            for (let si = 0; si < nxt3.length; si++) {
              const p4 = nxt3[si];
              leftMulInto(p4, buf3, buf4);
              const nxt4 = NEXT1_NONG1[(p4 / 3) | 0];
              for (let ti = 0; ti < nxt4.length; ti++) {
                const p5 = nxt4[ti];
                const b = bests[i]!;
                if (b.length < 17) break;
                if (!passesLeftMulFilter(p5, buf4, 7)) continue;
                leftMulInto(p5, buf4, buf5);
                tryImprove(i, vw, searchTwoPhase(buf5, b.length - 6, 7, 12, 2_000, 800), [p5, p4, p3, p2, p1]);
              }
            }
          }
        }
      }
    }
  }

  // Stage 6: |C|=6 G1-Sandwich (cubes STILL >= 18; 3 forward views, d1 <= 6 => L3 prefilter + 99.67% pruned!)
  for (let i = 0; i < ids.length; i++) {
    if (cubes[i] === null || bests[i]!.length < 18) continue;
    for (let v = 0; v < 3; v++) {
      if (bests[i]!.length < 18) break;
      const vw = views[i][v];
      for (let p1 = 0; p1 < 18; p1++) {
        leftMulInto(p1, vw.cube, buf1);
        const nxt1 = NEXT1[(p1 / 3) | 0];
        for (let qi = 0; qi < nxt1.length; qi++) {
          const p2 = nxt1[qi];
          leftMulInto(p2, buf1, buf2);
          const nxt2 = NEXT1[(p2 / 3) | 0];
          for (let ri = 0; ri < nxt2.length; ri++) {
            const p3 = nxt2[ri];
            leftMulInto(p3, buf2, buf3);
            const nxt3 = NEXT1[(p3 / 3) | 0];
            for (let si = 0; si < nxt3.length; si++) {
              const p4 = nxt3[si];
              leftMulInto(p4, buf3, buf4);
              const nxt4 = NEXT1[(p4 / 3) | 0];
              for (let ti = 0; ti < nxt4.length; ti++) {
                const p5 = nxt4[ti];
                leftMulInto(p5, buf4, buf5);
                const nxt5 = NEXT1_NONG1[(p5 / 3) | 0];
                for (let ui = 0; ui < nxt5.length; ui++) {
                  const p6 = nxt5[ui];
                  const b = bests[i]!;
                  if (b.length < 18) break;
                  if (!passesLeftMulFilter(p6, buf5, 6)) continue;
                  leftMulInto(p6, buf5, buf6);
                  tryImprove(i, vw, searchTwoPhase(buf6, b.length - 7, 6, 12, 1_500, 600), [p6, p5, p4, p3, p2, p1]);
                }
              }
            }
          }
        }
      }
    }
  }

  for (let i = 0; i < ids.length; i++) {
    mkdirSync(join(O, ids[i]), { recursive: true });
    const b = bests[i];
    writeFileSync(join(O, ids[i], 'solution.txt'), (b === null ? '' : b.map(moveName).join(' ')) + '\n');
  }
}

main();
