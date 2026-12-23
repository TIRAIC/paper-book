// Colour codes: three ordinary codes printed on top of each other in cyan, magenta and yellow (or shown as red, green, blue).
// Splits a photo into the three layers, then the normal reader reads each one.
const QRC = (() => {
  // how much each ink darkens red, green, blue. Rows: R,G,B; columns: C,M,Y
  const MODELS = { print: [[1.0, .15, .02], [.38, 1.0, .08], [.18, .45, 1.0]], screen: [[1, .06, 0], [.12, 1, .08], [0, .1, 1]], heavy: [[1.0, .25, .05], [.55, 1.0, .15], [.3, .65, 1.0]] };
  const inv3 = m => { const [a, b, c] = m[0], [d, e, f] = m[1], [g, h, i] = m[2], D = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g); return [[(e * i - f * h) / D, (c * h - b * i) / D, (b * f - c * e) / D], [(f * g - d * i) / D, (a * i - c * g) / D, (c * d - a * f) / D], [(d * h - e * g) / D, (b * g - a * h) / D, (a * e - b * d) / D]]; };
  // paper brightness per colour, measured in blocks so shadows do not matter
  function white(p, w, h, B) { const W = Math.ceil(w / B), H = Math.ceil(h / B), o = new Float32Array(W * H), hist = new Uint32Array(256); for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) { hist.fill(0); let n = 0; for (let j = y * B; j < Math.min(h, y * B + B); j += 2) for (let i = x * B; i < Math.min(w, x * B + B); i += 2) { hist[p[j * w + i]]++; n++; } let c = 0, v = 255; while (v > 0 && (c += hist[v]) < n * .06) v--; o[y * W + x] = Math.max(v, 20); } return { W, H, B, o }; }
  // measure the three ink colours in this very photo: the purest cyan, magenta and yellow spots
  function measure(P, T, w, h) {
    const N = 40000, st = Math.max(1, Math.floor(w * h / N)), D = [], B = T[0].B, W = T[0].W; for (let q = (st >> 1); q < w * h; q += st) { const y = q / w | 0, x = q % w, b = (y / B | 0) * W + (x / B | 0); D.push([0, 1, 2].map(c => Math.max(0, -Math.log(Math.max(P[c][q], 4) / T[c].o[b])))); }
    const cols = []; for (let k = 0; k < 3; k++) { const s = D.map(d => d[k]).sort((a, b) => a - b), hi = s[s.length * .97 | 0], o = [0, 1, 2].filter(c => c !== k); if (hi < .15) return null; const pure = D.filter(d => d[k] > hi * .6).sort((a, b) => (a[o[0]] + a[o[1]]) / a[k] - (b[o[0]] + b[o[1]]) / b[k]); const n = Math.max(20, pure.length * .12 | 0), m = [0, 0, 0]; pure.slice(0, n).forEach(d => d.forEach((v, c) => m[c] += v / n)); cols.push(m); }
    return [0, 1, 2].map(r => cols.map(c => c[r]));
  }
  function layers(P, w, h, model) {
    const B = Math.max(24, Math.round(Math.max(w, h) / 70)), T = P.map(p => white(p, w, h, B)), M = model === 'auto' ? measure(P, T, w, h) : MODELS[model]; if (!M) return null; const K = inv3(M), out = [0, 1, 2].map(() => new Uint8Array(w * h)), lg = new Float32Array(2048); for (let i = 0; i < 2048; i++) lg[i] = -Math.log(Math.max(i, 8) / 1024);
    const { W, H } = T[0], d = [0, 0, 0];
    for (let y = 0; y < h; y++) { const fy = Math.min(H - 1.001, Math.max(0, y / B - .5)), a = fy | 0, v = H > 1 ? fy - a : 0, a2 = Math.min(H - 1, a + 1); for (let x = 0; x < w; x++) { const fx = Math.min(W - 1.001, Math.max(0, x / B - .5)), b = fx | 0, u = W > 1 ? fx - b : 0, b2 = Math.min(W - 1, b + 1), q = y * w + x; for (let c = 0; c < 3; c++) { const o = T[c].o, wh = (o[a * W + b] * (1 - u) + o[a * W + b2] * u) * (1 - v) + (o[a2 * W + b] * (1 - u) + o[a2 * W + b2] * u) * v; d[c] = lg[Math.min(2047, P[c][q] / wh * 1024 | 0)]; } for (let k = 0; k < 3; k++) { const s = (K[k][0] * d[0] + K[k][1] * d[1] + K[k][2] * d[2]) * (model === 'auto' ? 1.1 : 1); out[k][q] = s <= 0 ? 235 : s >= 1.5 ? 15 : 235 - s * 146; } } }
    return out;
  }
  function solve(A, b) { const n = b.length; for (let i = 0; i < n; i++) { let p = i; for (let k = i + 1; k < n; k++) if (Math.abs(A[k][i]) > Math.abs(A[p][i])) p = k;[A[i], A[p]] = [A[p], A[i]];[b[i], b[p]] = [b[p], b[i]]; for (let k = 0; k < n; k++) if (k !== i) { const f = A[k][i] / A[i][i]; if (f) { for (let j = i; j < n; j++) A[k][j] -= f * A[i][j]; b[k] -= f * b[i]; } } } return b.map((v, i) => v / A[i][i]); }
  // Known layers are exact, so predict what they add to every square (and spill onto its neighbours) and take that away.
  function finish(P, w, h, known, want, M) {
    const g = known[0], N = 17 + 4 * g.version, n = N * N, info = {}, K = inv3(M); const I = P.map(p => ({ w, h, g: p }));
    for (const [ox, oy] of [[0, 0], [.35, 0], [-.35, 0], [0, .35], [0, -.35], [.35, .35], [-.35, -.35], [.35, -.35], [-.35, .35]]) {
      const D = [0, 1, 2].map(() => new Float32Array(n)); for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) { const [a, b] = g.pos(x + .5 + ox, y + .5 + oy), [a2, b2] = g.pos(x + .5 + ox + .22, y + .5 + oy), ux = a2 - a, uy = b2 - b; for (let c = 0; c < 3; c++) D[c][y * N + x] = -Math.log(Math.max(4, (QR.bil(I[c], a, b) * 2 + QR.bil(I[c], a + ux, b + uy) + QR.bil(I[c], a - ux, b - uy) + QR.bil(I[c], a - uy, b + ux) + QR.bil(I[c], a + uy, b - ux)) / 6) / 255); }
      const v = new Float32Array(n); for (let i = 0; i < n; i++) v[i] = K[want][0] * D[0][i] + K[want][1] * D[1][i] + K[want][2] * D[2][i];
      const F = known.length * 9 + 1 + (known.length > 1 ? 1 : 0), A = Array.from({ length: F }, () => new Float64Array(F)), B = new Float64Array(F), f = new Float64Array(F), feat = i => { let k = 0; for (const q of known) for (let a = -1; a <= 1; a++) for (let b = -1; b <= 1; b++) { const m = q.mat[i + a * N + b]; if (m < 0) return false; f[k++] = m; } if (known.length > 1) f[k++] = known[0].mat[i] * known[1].mat[i]; f[k] = 1; return true; };
      const local = (z, R) => { const s = new Float64Array((N + 1) * (N + 1)), o = new Float32Array(n); for (let y = 0; y < N; y++) { let r = 0; for (let x = 0; x < N; x++) { r += z[y * N + x]; s[(y + 1) * (N + 1) + x + 1] = s[y * (N + 1) + x + 1] + r; } } for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) { const a = Math.max(0, y - R), b = Math.min(N, y + R + 1), c = Math.max(0, x - R), d = Math.min(N, x + R + 1), W = N + 1; o[y * N + x] = (s[b * W + d] - s[a * W + d] - s[b * W + c] + s[a * W + c]) / ((b - a) * (d - c)); } return o; };
      const v0 = local(v, 9); for (let i = 0; i < n; i++) v[i] -= v0[i]; // even out lighting first
      for (let y = 1; y < N - 1; y++) for (let x = 1; x < N - 1; x++) { const i = y * N + x; if (!feat(i)) continue; for (let a = 0; a < F; a++) if (f[a]) { B[a] += f[a] * v[i]; for (let b = 0; b < F; b++) A[a][b] += f[a] * f[b]; } }
      for (let a = 0; a < F; a++) A[a][a] += 1e-3; const co = solve(A.map(r => Array.from(r)), Array.from(B)), r = new Float32Array(n); for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) { const i = y * N + x; r[i] = v[i]; if (y && x && y < N - 1 && x < N - 1 && feat(i)) for (let a = 0; a < F; a++) r[i] -= co[a] * f[a]; }
      for (const sh of [.12, .25, 0]) { const z = new Float32Array(n); for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) { const i = y * N + x, c = r[i]; z[i] = c + sh * (4 * c - r[y * N + Math.max(0, x - 1)] - r[y * N + Math.min(N - 1, x + 1)] - r[Math.max(0, y - 1) * N + x] - r[Math.min(N - 1, y + 1) * N + x]); } const m = local(z, 7), bits = new Uint8Array(n); for (let i = 0; i < n; i++) bits[i] = z[i] > m[i] ? 1 : 0; const o = QR.fromBits(bits, g.version, info); if (o) { o.pos = g.pos; return o; } }
    }
    return null;
  }
  function read(P, w, h, max = 12) { // P = [red, green, blue]
    const groups = [], infos = [], same = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]) < 60; // a group is one printed code with up to 3 layers
    const add = (c, k, M, m) => { const at = c.pos((17 + 4 * c.version) / 2, (17 + 4 * c.version) / 2); let g = groups.find(g => g.v === c.version && same(g.at, at)); if (!g) groups.push(g = { v: c.version, at, L: [null, null, null], M, m }); if (!g.L[k]) { c.layer = k; g.L[k] = c; } return g; };
    const done = () => groups.length && groups.every(g => g.L.every(Boolean));
    for (const m of ['print', 'screen', 'auto', 'heavy']) {
      const L = layers(P, w, h, m); if (!L) continue; const M = MODELS[m] || MODELS.print;
      for (let k = 0; k < 3; k++) { const o = QR.read({ width: w, height: h, gray: L[k] }, max); o.codes.forEach(c => add(c, k, M, m)); infos.push(o.info); }
      for (const g of groups) for (let turn = 0; turn < 2; turn++) for (let k = 0; k < 3; k++) if (!g.L[k]) { const kn = g.L.filter(Boolean); for (const q of [M, MODELS.print, MODELS.heavy, MODELS.screen]) { const o = finish(P, w, h, kn, k, q); if (o && !g.L.some(x => x && x.bytes.every((b, i) => b === o.bytes[i]))) { o.layer = k; o.rescued = true; g.L[k] = o; break; } } }
      if (done() || (m === 'screen' && groups.length)) break; // a second photo beats a longer search
    }
    return { codes: groups.flatMap(g => g.L.filter(Boolean)), info: infos, groups: groups.length };
  }
  return { read, layers, MODELS };
})();
if (typeof module !== 'undefined') module.exports = QRC;
