// Reads large QR codes from phone photos. Unlike common readers it follows every alignment mark,
// so it copes with curved paper, tilt and lens distortion in very dense codes.
const QR = (() => {
  // ---- GF(256) ----
  const EXP = new Uint8Array(512), LOG = new Uint8Array(256);
  for (let i = 0, x = 1; i < 255; i++) { EXP[i] = x; LOG[x] = i; x <<= 1; if (x & 256) x ^= 0x11D; }
  for (let i = 255; i < 512; i++) EXP[i] = EXP[i - 255];
  const mul = (a, b) => a && b ? EXP[LOG[a] + LOG[b]] : 0, inv = a => EXP[255 - LOG[a]];

  // Level L layout: [ecc per block, blocks group 1, data per block] (group 2 blocks hold one more byte)
  const L_ = {10:[18,2,68,2],15:[22,5,87,1],20:[28,3,107,5],25:[26,8,106,4],30:[30,5,115,10],35:[30,12,121,7],40:[30,19,118,6],55:[22,7,126,38],70:[22,13,126,58],85:[22,39,126,64],100:[22,74,127,66]};
  const ALIGN = {10:[6,28,50],15:[6,26,48,70],20:[6,34,62,90],25:[6,32,58,84,110],30:[6,26,52,78,104,130],35:[6,30,54,78,102,126,150],40:[6,30,58,86,114,142,170],55:[6, 34, 62, 90, 118, 146, 174, 202, 230],70:[6, 34, 62, 92, 120, 148, 176, 204, 234, 262, 290],85:[6, 34, 64, 92, 120, 150, 178, 206, 236, 264, 292, 322, 350],100:[6, 34, 64, 92, 122, 150, 180, 208, 236, 266, 294, 324, 352, 382, 410]};

  // ---- Reed-Solomon with error correction. Fixes up to ecc/2 wrong bytes in place ----
  function rsFix(cw, ecc) {
    const n = cw.length, S = new Uint8Array(ecc); let bad = false;
    for (let i = 0; i < ecc; i++) { let s = 0; for (let j = 0; j < n; j++) s = mul(s, EXP[i]) ^ cw[j]; S[i] = s; if (s) bad = true; }
    if (!bad) return 0;
    let C = [1], B = [1], L = 0, m = 1, b = 1;
    for (let k = 0; k < ecc; k++) {
      let d = S[k]; for (let i = 1; i <= L; i++) d ^= mul(C[i] || 0, S[k - i]);
      if (!d) { m++; continue; }
      const T = C.slice(), f = mul(d, inv(b)); while (C.length < B.length + m) C.push(0);
      for (let i = 0; i < B.length; i++) C[i + m] ^= mul(f, B[i]);
      if (2 * L <= k) { L = k + 1 - L; B = T; b = d; m = 1; } else m++;
    }
    if (2 * L > ecc) return -1;
    const pos = [];
    for (let i = 0; i < n; i++) { const xi = EXP[(255 - i % 255) % 255]; let s = 0; for (let j = C.length - 1; j >= 0; j--) s = mul(s, xi) ^ C[j]; if (!s) pos.push(i); }
    if (pos.length !== L) return -1;
    const O = new Uint8Array(ecc); for (let i = 0; i < ecc; i++) { let s = 0; for (let j = 0; j <= i && j < C.length; j++) s ^= mul(C[j], S[i - j]); O[i] = s; }
    for (const i of pos) {
      const X = EXP[i % 255], xi = inv(X); let o = 0; for (let j = ecc - 1; j >= 0; j--) o = mul(o, xi) ^ O[j];
      let d = 0; for (let j = 1; j < C.length; j += 2) { let t = C[j]; for (let q = 0; q < j - 1; q++) t = mul(t, xi); d ^= t; }
      if (!d) return -1; cw[n - 1 - i] ^= mul(X, mul(o, inv(d)));
    }
    for (let i = 0; i < ecc; i++) { let s = 0; for (let j = 0; j < n; j++) s = mul(s, EXP[i]) ^ cw[j]; if (s) return -1; }
    return L;
  }

  // ---- image helpers ----
  function gray(im) { if (im.gray) return { w: im.width, h: im.height, g: im.gray }; const n = im.width * im.height, g = new Uint8Array(n), d = im.data; for (let i = 0, j = 0; i < n; i++, j += 4) g[i] = (d[j] * 77 + d[j + 1] * 150 + d[j + 2] * 29) >> 8; return { w: im.width, h: im.height, g }; }
  function integral(I) { const { w, h, g } = I, W = w + 1, s = new Uint32Array(W * (h + 1)); for (let y = 0; y < h; y++) { let r = 0; const o = (y + 1) * W, p = y * W, q = y * w; for (let x = 0; x < w; x++) { r += g[q + x]; s[o + x + 1] = s[p + x + 1] + r; } } return s; }
  let BIN = null;
  function binarize(I, S, rad) { const { w, h, g } = I, W = w + 1; if (!BIN || BIN.length !== w * h) BIN = new Uint8Array(w * h); const b = BIN; for (let y = 0; y < h; y++) { const y0 = Math.max(0, y - rad), y1 = Math.min(h, y + rad + 1); for (let x = 0; x < w; x++) { const x0 = Math.max(0, x - rad), x1 = Math.min(w, x + rad + 1); const m = (S[y1 * W + x1] - S[y0 * W + x1] - S[y1 * W + x0] + S[y0 * W + x0]) / ((x1 - x0) * (y1 - y0)); b[y * w + x] = g[y * w + x] < m - 4 ? 1 : 0; } } return b; }
  function bil(I, x, y) { if (!(x >= 0 && y >= 0 && x < I.w - 1 && y < I.h - 1)) return 255; const a = x | 0, b = y | 0, u = x - a, v = y - b, i = b * I.w + a, g = I.g; return (g[i] * (1 - u) + g[i + 1] * u) * (1 - v) + (g[i + I.w] * (1 - u) + g[i + I.w + 1] * u) * v; }

  // ---- finder patterns: 1:1:3:1:1 in both directions ----
  function finders(b, w, h) {
    const out = [];
    const ok = c => { const t = c[0] + c[1] + c[2] + c[3] + c[4]; if (t < 7) return 0; const m = t / 7, v = m * 0.65 + 0.4; return Math.abs(c[0] - m) < v && Math.abs(c[1] - m) < v && Math.abs(c[2] - 3 * m) < 3 * v && Math.abs(c[3] - m) < v && Math.abs(c[4] - m) < v ? m : 0; };
    const cross = (x, y, dx, dy, lim) => { // counts through the centre along one direction
      const at = (k) => { const X = x + dx * k, Y = y + dy * k; return X < 0 || Y < 0 || X >= w || Y >= h ? -1 : b[Y * w + X]; };
      if (at(0) !== 1) return null; const c = [0, 0, 0, 0, 0]; let k = 0; while (at(k) === 1) { k++; if (k > lim * 4) return null; } const e1 = k; while (at(k) === 0) { c[3]++; k++; if (c[3] > lim * 3) return null; } while (at(k) === 1) { c[4]++; k++; if (c[4] > lim * 3) return null; }
      k = -1; while (at(k) === 1) { k--; if (-k > lim * 4) return null; } const e0 = k + 1; while (at(k) === 0) { c[1]++; k--; if (c[1] > lim * 3) return null; } while (at(k) === 1) { c[0]++; k--; if (c[0] > lim * 3) return null; }
      c[2] = e1 - e0; const m = ok(c); return m ? { m, mid: (e0 + e1 - 1) / 2 } : null;
    };
    for (let y = 0; y < h; y++) {
      const runs = []; let s = 0, v = b[y * w]; for (let x = 1; x <= w; x++) { const q = x < w ? b[y * w + x] : 2; if (q !== v) { runs.push([s, x - s, v]); s = x; v = q; } }
      for (let i = 0; i + 4 < runs.length; i++) { if (runs[i][2] !== 1) continue; const m = ok([runs[i][1], runs[i + 1][1], runs[i + 2][1], runs[i + 3][1], runs[i + 4][1]]); if (!m) continue;
        let cx = Math.round(runs[i + 2][0] + (runs[i + 2][1] - 1) / 2); const V = cross(cx, y, 0, 1, m + 1); if (!V) continue; const cy = Math.round(y + V.mid); const H = cross(cx, cy, 1, 0, m + 1); if (!H) continue; const fx = cx + H.mid, fy = y + V.mid, M = (V.m + H.m) / 2;
        if (V.m > H.m * 1.7 || H.m > V.m * 1.7) continue;
        const p = out.find(p => Math.hypot(p.x - fx, p.y - fy) < M * 2.5); if (p) { p.x = (p.x * p.n + fx) / (p.n + 1); p.y = (p.y * p.n + fy) / (p.n + 1); p.m = (p.m * p.n + M) / (p.n + 1); p.n++; } else out.push({ x: fx, y: fy, m: M, n: 1 }); }
    }
// compare with the full 9x9 picture of a corner mark at every rotation: real ones match almost everywhere
    const fit = p => { let best = 81; for (let k = 0; k < 12; k++) { const t = k * Math.PI / 24, c = Math.cos(t) * p.m, s = Math.sin(t) * p.m; let bad = 0; for (let i = -4; i <= 4 && bad < best; i++) for (let j = -4; j <= 4; j++) { const X = Math.round(p.x + j * c - i * s), Y = Math.round(p.y + j * s + i * c), r = Math.max(Math.abs(i), Math.abs(j)), want = r === 2 || r === 4 ? 0 : 1; if ((X < 0 || Y < 0 || X >= w || Y >= h ? 0 : b[Y * w + X]) !== want) bad++; } if (bad < best) { best = bad; p.t = t; } } return best; };
    return out.filter(p => (p.bad = fit(p)) <= 26).sort((a, b) => a.bad - b.bad).slice(0, 80);
  }
  function triples(F) { // candidate (top-left, top-right, bottom-left)
    const T = [];
    for (let i = 0; i < F.length; i++) for (let j = 0; j < F.length; j++) for (let k = j + 1; k < F.length; k++) { if (i === j || i === k) continue; const A = F[i], B = F[j], C = F[k]; const ms = [A.m, B.m, C.m], mn = Math.min(...ms), mx = Math.max(...ms); if (mx > mn * 1.6) continue;
      const ux = B.x - A.x, uy = B.y - A.y, vx = C.x - A.x, vy = C.y - A.y, u = Math.hypot(ux, uy), v = Math.hypot(vx, vy); if (u > v * 1.35 || v > u * 1.35) continue; const cos = Math.abs(ux * vx + uy * vy) / (u * v); if (cos > 0.35) continue; const mod = (A.m + B.m + C.m) / 3, n = (u + v) / 2 / mod + 7; if (n < 45 || n > 460) continue;
      const cr = ux * vy - uy * vx; T.push({ A, B: cr > 0 ? B : C, C: cr > 0 ? C : B, n, score: cos + Math.abs(u - v) / (u + v) + (mx / mn - 1) * 0.5 + (A.bad + B.bad + C.bad) * 0.01 }); }
    return T.sort((a, b) => a.score - b.score).slice(0, 600);
  }

  // ---- fixed pattern map ----
  const cache = {};
  function layout(ver) {
    if (cache[ver]) return cache[ver]; const N = 17 + 4 * ver, r = new Uint8Array(N * N), al = ALIGN[ver], last = al[al.length - 1]; const put = (y, x) => { if (y >= 0 && x >= 0 && y < N && x < N) r[y * N + x] = 1; };
    for (const [a, b] of [[0, 0], [0, N - 8], [N - 8, 0]]) for (let y = 0; y < 8; y++) for (let x = 0; x < 8; x++) put(a + y, b + x);
    for (let i = 0; i < N; i++) { put(6, i); put(i, 6); } for (let i = 0; i < 9; i++) { put(8, i); put(i, 8); } for (let i = 0; i < 8; i++) { put(8, N - 1 - i); put(N - 1 - i, 8); }
    if (ver >= 7) for (let i = 0; i < 6; i++) for (let j = 0; j < 3; j++) { put(N - 11 + j, i); put(i, N - 11 + j); }
    const marks = []; for (const y of al) for (const x of al) { if ((y === 6 && x === 6) || (y === 6 && x === last) || (y === last && x === 6)) continue; marks.push([y, x]); for (let a = -2; a <= 2; a++) for (let b = -2; b <= 2; b++) put(y + a, x + b); }
    const cells = []; let up = true; for (let x = N - 1; x > 0; x -= 2) { if (x === 6) x--; for (let k = 0; k < N; k++) { const y = up ? N - 1 - k : k; for (const c of [x, x - 1]) if (!r[y * N + c]) cells.push(y * N + c); } up = !up; }
    return cache[ver] = { N, al, marks, cells };
  }
  const MASK = [(y, x) => (y + x) % 2 === 0, (y) => y % 2 === 0, (y, x) => x % 3 === 0, (y, x) => (y + x) % 3 === 0, (y, x) => ((y >> 1) + (x / 3 | 0)) % 2 === 0, (y, x) => y * x % 2 + y * x % 3 === 0, (y, x) => (y * x % 2 + y * x % 3) % 2 === 0, (y, x) => ((y + x) % 2 + y * x % 3) % 2 === 0];

  function homography(src, dst) { // least squares, points as [x,y]
    const A = [], n = src.length; for (let i = 0; i < n; i++) { const [x, y] = src[i], [u, v] = dst[i]; A.push([x, y, 1, 0, 0, 0, -u * x, -u * y, u], [0, 0, 0, x, y, 1, -v * x, -v * y, v]); }
    const M = Array.from({ length: 8 }, () => new Float64Array(9)); for (const r of A) for (let i = 0; i < 8; i++) for (let j = 0; j < 9; j++) M[i][j] += r[i] * r[j];
    for (let i = 0; i < 8; i++) { let p = i; for (let k = i + 1; k < 8; k++) if (Math.abs(M[k][i]) > Math.abs(M[p][i])) p = k;[M[i], M[p]] = [M[p], M[i]]; if (Math.abs(M[i][i]) < 1e-12) return null; for (let k = 0; k < 8; k++) if (k !== i) { const f = M[k][i] / M[i][i]; for (let j = i; j < 9; j++) M[k][j] -= f * M[i][j]; } }
    const h = M.map((r, i) => r[8] / r[i]); return (x, y) => { const z = h[6] * x + h[7] * y + 1; return [(h[0] * x + h[1] * y + h[2]) / z, (h[3] * x + h[4] * y + h[5]) / z]; };
  }
  // find a 5x5 alignment mark near the expected place, using the local module vectors
  function seek(I, px, py, ax, ay, bx, by, R) {
    const score = (cx, cy) => { // how well the 25 cells match the mark: 1 is perfect
      let sd = 0, sl = 0, q = 0; for (let a = -2; a <= 2; a++) for (let b = -2; b <= 2; b++) { const v = bil(I, cx + b * ax + a * bx, cy + b * ay + a * by); q += v * v; if (Math.max(Math.abs(a), Math.abs(b)) === 1) sl += v; else sd += v; }
      const m = (sl + sd) / 25, vr = q / 25 - m * m; return vr < 25 ? 0 : (sl / 8 - sd / 17) * Math.sqrt(8 * 17) / 25 / Math.sqrt(vr); };
    const step = Math.max(0.5, Math.hypot(ax, ay) / 4); let best = -1e9, X = px, Y = py; const mod = Math.hypot(ax, ay), r = R * mod;
    for (let y = -r; y <= r; y += step) for (let x = -r; x <= r; x += step) { const s = score(px + x, py + y) - Math.hypot(x, y) / mod * 0.02; if (s > best) { best = s; X = px + x; Y = py + y; } }
    for (let st = step / 2; st > 0.08; st /= 2) for (const [a, b] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) { const s = score(X + a * st, Y + b * st); if (s > score(X, Y)) { X += a * st; Y += b * st; } }
    return { x: X, y: Y, s: score(X, Y) };
  }

  function tryVersion(I, S, t, ver, info) {
    const { N, al, marks, cells } = layout(ver), W = I.w + 1;
    const pts = [[3.5, 3.5], [N - 3.5, 3.5], [3.5, N - 3.5]], img = [[t.A.x + .5, t.A.y + .5], [t.B.x + .5, t.B.y + .5], [t.C.x + .5, t.C.y + .5]];
    // start from a parallelogram, then grow outwards from the finders, refitting as marks are found
    const ux = (img[1][0] - img[0][0]) / (N - 7), uy = (img[1][1] - img[0][1]) / (N - 7), vx = (img[2][0] - img[0][0]) / (N - 7), vy = (img[2][1] - img[0][1]) / (N - 7);
    let H = (x, y) => [img[0][0] + (x - 3.5) * ux + (y - 3.5) * vx, img[0][1] + (x - 3.5) * uy + (y - 3.5) * vy];
    const grid = {}, G = al.length, key = (i, j) => i * G + j; const order = marks.map(([y, x]) => ({ i: al.indexOf(y), j: al.indexOf(x), y: y + .5, x: x + .5 }));
    const anchors = () => [[0, 0, 0], [0, G - 1, 1], [G - 1, 0, 2]].map(([i, j, k]) => ({ i, j, x: pts[k][0], y: pts[k][1], X: img[k][0], Y: img[k][1] }));
    const all = () => anchors().concat(Object.values(grid)); let good = 0; const todo = order.slice();
    while (todo.length) {
      const known = all(); let bi = 0, bd = 1e9; todo.forEach((m, q) => { const d = Math.min(...known.map(k => Math.hypot(k.x - m.x, k.y - m.y))); if (d < bd) { bd = d; bi = q; } }); const m = todo.splice(bi, 1)[0];
      let P = H(m.x, m.y); // correct the prediction by the error seen at the nearest found marks
      let sx = 0, sy = 0, sw = 0; for (const k of known) { const d2 = (k.x - m.x) ** 2 + (k.y - m.y) ** 2, q = H(k.x, k.y), wt = 1 / (d2 * d2 + 1); sx += (k.X - q[0]) * wt; sy += (k.Y - q[1]) * wt; sw += wt; } P = [P[0] + sx / sw, P[1] + sy / sw];
      const Px = H(m.x + 1, m.y), Py = H(m.x, m.y + 1), P0 = H(m.x, m.y); const f = seek(I, P[0] - .5, P[1] - .5, Px[0] - P0[0], Px[1] - P0[1], Py[0] - P0[0], Py[1] - P0[1], good < 4 ? 4.5 : 2.5);
      if (f.s > 0.72) { grid[key(m.i, m.j)] = { i: m.i, j: m.j, x: m.x, y: m.y, X: f.x + .5, Y: f.y + .5 }; good++; if (good >= 2 && (good < 14 || good % 8 === 0)) { const a = all(), h = homography(a.map(k => [k.x, k.y]), a.map(k => [k.X, k.Y])); if (h) H = h; } }
      const tried = marks.length - todo.length; if ((tried >= 5 && good < tried * 0.45) || good + todo.length < marks.length * 0.4) return null; // wrong size or wrong corners: give up early
    }
    info.marks = good + '/' + marks.length; if (good < Math.max(3, marks.length * 0.4)) return null;
    // smooth correction: inverse-distance blend of the leftover errors
    const K = all().map(k => { const q = H(k.x, k.y); return [k.x, k.y, k.X - q[0], k.Y - q[1]]; }); const NG = 12, gs = Math.ceil(N / NG) + 1, cor = new Float32Array(gs * gs * 2);
    for (let a = 0; a < gs; a++) for (let b = 0; b < gs; b++) { let sx = 0, sy = 0, sw = 0; for (const k of K) { const d2 = (k[0] - b * NG) ** 2 + (k[1] - a * NG) ** 2, wt = 1 / (d2 * d2 + 50); sx += k[2] * wt; sy += k[3] * wt; sw += wt; } cor[(a * gs + b) * 2] = sx / sw; cor[(a * gs + b) * 2 + 1] = sy / sw; }
    const pos = (x, y) => { const q = H(x, y), b = x / NG, a = y / NG, bi = b | 0, ai = a | 0, u = b - bi, v = a - ai, g = (p, r, c) => cor[(p * gs + r) * 2 + c]; const z = c => (g(ai, bi, c) * (1 - u) + g(ai, bi + 1, c) * u) * (1 - v) + (g(ai + 1, bi, c) * (1 - u) + g(ai + 1, bi + 1, c) * u) * v; return [q[0] + z(0) - .5, q[1] + z(1) - .5]; };
    const val = new Float32Array(N * N); for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) { const [a, b] = pos(x + .5, y + .5); val[y * N + x] = bil(I, a, b); }
    // undo blur between neighbours a little, then compare with the local average
    let best = null;
    for (const sharp of [0.12, 0, 0.22]) {
      const v2 = new Float32Array(N * N); for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) { const c = val[y * N + x]; v2[y * N + x] = c + sharp * (4 * c - val[y * N + Math.max(0, x - 1)] - val[y * N + Math.min(N - 1, x + 1)] - val[Math.max(0, y - 1) * N + x] - val[Math.min(N - 1, y + 1) * N + x]); }
      const s = new Float64Array((N + 1) * (N + 1)); for (let y = 0; y < N; y++) { let r = 0; for (let x = 0; x < N; x++) { r += v2[y * N + x]; s[(y + 1) * (N + 1) + x + 1] = s[y * (N + 1) + x + 1] + r; } }
      const bits = new Uint8Array(N * N), R = 7; for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) { const y0 = Math.max(0, y - R), y1 = Math.min(N, y + R + 1), x0 = Math.max(0, x - R), x1 = Math.min(N, x + R + 1), M = N + 1; const m = (s[y1 * M + x1] - s[y0 * M + x1] - s[y1 * M + x0] + s[y0 * M + x0]) / ((y1 - y0) * (x1 - x0)); bits[y * N + x] = v2[y * N + x] < m ? 1 : 0; }
      const r = fromBits(bits, ver, info); if (r) { r.pos = pos; return r; }
    }
    return best;
  }
  function fromBits(bits, ver, info) {
    const { N, cells } = layout(ver); const A = []; for (let i = 0; i < 6; i++) A.push([8, i]); A.push([8, 7], [8, 8], [7, 8]); for (let i = 5; i >= 0; i--) A.push([i, 8]); const B = []; for (let i = 0; i < 7; i++) B.push([N - 1 - i, 8]); for (let i = 0; i < 8; i++) B.push([8, N - 8 + i]);
    let bm = -1, bd = 99; for (let m = 0; m < 8; m++) { let v = (8 | m) << 10, c = v; for (let i = 14; i >= 10; i--) if (c >> i & 1) c ^= 0x537 << (i - 10); v = (v | c) ^ 0x5412; for (const g of [A, B]) { let d = 0; g.forEach(([y, x], i) => { if (bits[y * N + x] !== (v >> (14 - i) & 1)) d++; }); if (d < bd) { bd = d; bm = m; } } } if (bd > 4) return null;
    const f = MASK[bm], [ecc, n1, d1, n2] = L_[ver], nb = n1 + n2, total = n1 * (d1 + ecc) + n2 * (d1 + 1 + ecc), cw = new Uint8Array(total);
    for (let i = 0; i < total * 8; i++) { const c = cells[i], y = c / N | 0, x = c % N; if (bits[c] ^ (f(y, x) ? 1 : 0)) cw[i >> 3] |= 128 >> (i & 7); }
    const bl = []; for (let k = 0; k < nb; k++) bl.push(new Uint8Array(d1 + (k >= n1 ? 1 : 0) + ecc)); let p = 0; for (let i = 0; i <= d1; i++) for (let k = 0; k < nb; k++) if (i < d1 || k >= n1) bl[k][i] = cw[p++]; for (let i = 0; i < ecc; i++) for (let k = 0; k < nb; k++) bl[k][bl[k].length - ecc + i] = cw[p++];
    let fixed = 0, fail = 0; for (const b of bl) { const e = rsFix(b, ecc); if (e < 0) fail++; else fixed += e; } info.fail = Math.min(info.fail ?? 99, fail); info.blocks = nb; if (fail) return null;
    const mat = new Int8Array(N * N).fill(-1); { const fix = new Uint8Array(total); let p = 0; for (let i = 0; i <= d1; i++) for (let k = 0; k < nb; k++) if (i < d1 || k >= n1) fix[p++] = bl[k][i]; for (let i = 0; i < ecc; i++) for (let k = 0; k < nb; k++) fix[p++] = bl[k][bl[k].length - ecc + i]; for (let i = 0; i < total * 8; i++) { const c = cells[i]; mat[c] = (fix[i >> 3] >> (7 - (i & 7)) & 1) ^ (f(c / N | 0, c % N) ? 1 : 0); } }
    const D = []; bl.forEach((b, k) => { for (let i = 0; i < b.length - ecc; i++) D.push(b[i]); }); if (D[0] >> 4 !== 4) return null; const lb = ver > 9 ? 16 : 8; let len = ((D[0] & 15) << 12) | (D[1] << 4) | (D[2] >> 4); const out = new Uint8Array(len); for (let i = 0; i < len; i++) out[i] = ((D[i + 2] & 15) << 4) | (D[i + 3] >> 4); return { bytes: out, version: ver, fixed, blocks: nb, mat };
  }

  // Reads every code it can find in the picture. Returns {codes, info}
  function read(im, max = 12) {
    const I = gray(im), S = integral(I), info = { w: I.w, h: I.h, finders: 0, best: {} }, codes = [], used = new Set(), vers = Object.keys(L_).map(Number);
    let total = 0; // book codes say how many there are, so we know when to stop
    for (const div of [60, 130, 25]) {
      const b = binarize(I, S, Math.max(8, Math.round(Math.max(I.w, I.h) / div))), F = finders(b, I.w, I.h); info.finders = Math.max(info.finders, F.length);
      for (const t of triples(F)) { if (codes.length >= max) break; const id = [t.A, t.B, t.C].map(p => Math.round(p.x / 12) + ':' + Math.round(p.y / 12)); if (id.some(k => used.has(k))) continue;
        const cand = vers.slice().sort((a, b) => Math.abs(17 + 4 * a - t.n) - Math.abs(17 + 4 * b - t.n)).slice(0, 3); for (const v of cand) { if (Math.abs(17 + 4 * v - t.n) > Math.max(45, t.n * 0.2)) continue; const q = {}; const r = tryVersion(I, S, t, v, q); if (q.marks && (!info.best.marks || (q.fail ?? 99) < (info.best.fail ?? 99))) info.best = { v, ...q }; if (r) { r.where = [t.A, t.B, t.C].map(p => [p.x, p.y]); codes.push(r); if (r.bytes[0] === 84 && (r.bytes[1] === 81 || r.bytes[1] === 82)) total = r.bytes[5]; /* with spare codes, this many are enough */ id.forEach(k => used.add(k)); break; } } }
      if (total ? codes.length >= total : codes.length) break;
    }
    return { codes, info };
  }
  return { read, rsFix, layout, L_, ALIGN, fromBits, bil };
})();
if (typeof module !== 'undefined') module.exports = QR;
