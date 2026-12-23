// Makes the codes for a printed sheet. Same output as tools/sheet.py, module for module.
// Sizes 10..40 are standard QR; 55, 70, 85 and 100 are larger than the standard allows and only this app reads them.
const QRGen = (() => {
  const SPEC = {10: [18, 2, 68, 2, [6, 28, 50]], 15: [22, 5, 87, 1, [6, 26, 48, 70]], 20: [28, 3, 107, 5, [6, 34, 62, 90]],
    25: [26, 8, 106, 4, [6, 32, 58, 84, 110]], 30: [30, 5, 115, 10, [6, 26, 52, 78, 104, 130]],
    35: [30, 12, 121, 7, [6, 30, 54, 78, 102, 126, 150]], 40: [30, 19, 118, 6, [6, 30, 58, 86, 114, 142, 170]],
    55: [22, 7, 126, 38, [6, 34, 62, 90, 118, 146, 174, 202, 230]],
    70: [22, 13, 126, 58, [6, 34, 62, 92, 120, 148, 176, 204, 234, 262, 290]],
    85: [22, 39, 126, 64, [6, 34, 64, 92, 120, 150, 178, 206, 236, 264, 292, 322, 350]],
    100: [22, 74, 127, 66, [6, 34, 64, 92, 122, 150, 180, 208, 236, 266, 294, 324, 352, 382, 410]]};
  const EXP = new Uint8Array(512), LOG = new Uint8Array(256);
  for (let i = 0, x = 1; i < 255; i++) { EXP[i] = x; LOG[x] = i; x = (x << 1) ^ (x & 0x80 ? 0x11D : 0); }
  for (let i = 255; i < 512; i++) EXP[i] = EXP[i - 255];
  const mul = (a, b) => a && b ? EXP[LOG[a] + LOG[b]] : 0;
  const bitlen = v => v ? 32 - Math.clz32(v) : 0;
  const bch = (value, poly, bits) => { let v = value << bits; while (bitlen(v) > bits) v ^= poly << (bitlen(v) - bitlen(poly)); return (value << bits) | v; };
  const MASKS = [(y, x) => (y + x) % 2 === 0, (y, x) => y % 2 === 0, (y, x) => x % 3 === 0, (y, x) => (y + x) % 3 === 0,
    (y, x) => ((y >> 1) + Math.floor(x / 3)) % 2 === 0, (y, x) => y * x % 2 + y * x % 3 === 0,
    (y, x) => (y * x % 2 + y * x % 3) % 2 === 0, (y, x) => ((y + x) % 2 + y * x % 3) % 2 === 0];

  function setup(ver) {
    const [ECC, n1, d1, n2, AL] = SPEC[ver], BLOCKS = [...Array(n1).fill(d1), ...Array(n2).fill(d1 + 1)], WORDS = BLOCKS.reduce((a, b) => a + b, 0);
    let GEN = [1];
    for (let i = 0; i < ECC; i++) { const nx = new Array(GEN.length + 1).fill(0); GEN.forEach((c, j) => { nx[j] ^= c; nx[j + 1] ^= mul(c, EXP[i]); }); GEN = nx; }
    return { ver, N: 17 + 4 * ver, ECC, BLOCKS, AL, WORDS, CAP: WORDS - 3, GEN };
  }
  function rs(S, block) {
    const rem = new Array(S.ECC).fill(0);
    for (const b of block) { const f = b ^ rem[0]; rem.shift(); rem.push(0); if (f) for (let j = 0; j < S.ECC; j++) rem[j] ^= mul(S.GEN[j + 1], f); }
    return rem;
  }
  function template(S) {
    const N = S.N, g = new Uint8Array(N * N), r = new Uint8Array(N * N);
    const put = (y, x, v) => { if (y >= 0 && y < N && x >= 0 && x < N) { g[y * N + x] = v ? 1 : 0; r[y * N + x] = 1; } };
    for (const [cy, cx] of [[3, 3], [3, N - 4], [N - 4, 3]]) for (let dy = -4; dy <= 4; dy++) for (let dx = -4; dx <= 4; dx++) { const d = Math.max(Math.abs(dy), Math.abs(dx)); put(cy + dy, cx + dx, d !== 2 && d !== 4); }
    for (let i = 8; i < N - 8; i++) { put(6, i, i % 2 === 0); put(i, 6, i % 2 === 0); }
    const al = S.AL, last = al[al.length - 1];
    for (const cy of al) for (const cx of al) {
      if ((cy === 6 && cx === 6) || (cy === 6 && cx === last) || (cy === last && cx === 6)) continue;
      for (let dy = -2; dy <= 2; dy++) for (let dx = -2; dx <= 2; dx++) put(cy + dy, cx + dx, Math.max(Math.abs(dy), Math.abs(dx)) !== 1);
    }
    const ver = bch(S.ver & 63, 0x1F25, 12);
    for (let i = 0; i < 18; i++) { const a = N - 11 + i % 3, b = Math.floor(i / 3); put(a, b, ver >> i & 1); put(b, a, ver >> i & 1); }
    for (let i = 0; i < 9; i++) { r[8 * N + i] = 1; r[i * N + 8] = 1; }
    for (let i = 0; i < 8; i++) { r[8 * N + N - 1 - i] = 1; r[(N - 1 - i) * N + 8] = 1; }
    return [g, r];
  }
  function formatCells(N) {
    const a = []; for (let i = 0; i < 6; i++) a.push([8, i]); a.push([8, 7], [8, 8], [7, 8]); for (let i = 0; i < 6; i++) a.push([5 - i, 8]);
    const b = []; for (let i = 0; i < 7; i++) b.push([N - 1 - i, 8]); for (let i = 0; i < 8; i++) b.push([8, N - 8 + i]);
    return [a, b];
  }
  function dataCells(N, r) {
    const out = []; let x = N - 1, up = true;
    while (x > 0) { if (x === 6) x--; for (let k = 0; k < N; k++) { const y = up ? N - 1 - k : k; for (const c of [x, x - 1]) if (!r[y * N + c]) out.push(y * N + c); } x -= 2; up = !up; }
    return out;
  }
  function penalty(g, N) {
    let s = 0;
    const P1 = [1, 0, 1, 1, 1, 0, 1, 0, 0, 0, 0], P2 = [0, 0, 0, 0, 1, 0, 1, 1, 1, 0, 1];
    for (let t = 0; t < 2; t++) for (let i = 0; i < N; i++) {
      const at = j => t ? g[j * N + i] : g[i * N + j];
      let run = 1;
      for (let j = 0; j < N; j++) { if (j + 1 < N && at(j) === at(j + 1)) run++; else { if (run >= 5) s += run - 2; run = 1; } }
      for (let j = 0; j + 11 <= N; j++) { let a = true, b = true; for (let k = 0; k < 11 && (a || b); k++) { const v = at(j + k); if (v !== P1[k]) a = false; if (v !== P2[k]) b = false; } if (a) s += 40; if (b) s += 40; }
    }
    let dark = 0;
    for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) { dark += g[y * N + x]; if (y < N - 1 && x < N - 1) { const v = g[y * N + x]; if (v === g[y * N + x + 1] && v === g[(y + 1) * N + x] && v === g[(y + 1) * N + x + 1]) s += 3; } }
    return s + Math.floor(Math.abs(dark * 100 / N / N - 50) / 5) * 10;
  }
  // payload bytes -> N*N grid of 0/1 (1 = dark)
  function encode(S, payload) {
    if (payload.length > S.CAP) throw Error('too much for one code');
    const bits = [], add = (v, n) => { for (let i = n - 1; i >= 0; i--) bits.push(v >> i & 1); };
    add(4, 4); add(payload.length, 16); for (const b of payload) add(b, 8); add(0, 4);
    bits.length = Math.min(bits.length, S.WORDS * 8); while (bits.length % 8) bits.push(0);
    const words = []; for (let i = 0; i < bits.length; i += 8) { let w = 0; for (let k = 0; k < 8; k++) w = w << 1 | bits[i + k]; words.push(w); }
    for (let i = 0; words.length < S.WORDS; i++) words.push(i % 2 ? 0x11 : 0xEC);
    const blocks = []; let p = 0; for (const n of S.BLOCKS) { blocks.push(words.slice(p, p + n)); p += n; }
    const checks = blocks.map(b => rs(S, b)), stream = [];
    for (let i = 0; i < S.BLOCKS[S.BLOCKS.length - 1]; i++) for (const b of blocks) if (i < b.length) stream.push(b[i]);
    for (let i = 0; i < S.ECC; i++) for (const c of checks) stream.push(c[i]);
    const N = S.N, [base, res] = template(S), cells = dataCells(N, res), fc = formatCells(N);
    let best = null;
    for (let m = 0; m < 8; m++) {
      const g = base.slice(), f = MASKS[m];
      for (let i = 0, L = Math.min(cells.length, stream.length * 8); i < L; i++) { const c = cells[i], b = stream[i >> 3] >> (7 - (i & 7)) & 1; g[c] = b ^ (f(Math.floor(c / N), c % N) ? 1 : 0); }
      const fmt = bch(0b01 << 3 | m, 0x537, 10) ^ 0x5412;
      for (const group of fc) group.forEach(([y, x], i) => { g[y * N + x] = fmt >> (14 - i) & 1; });
      g[(N - 8) * N + 8] = 1;
      const s = penalty(g, N);
      if (!best || s < best[0]) best = [s, g];
    }
    return best[1];
  }
  function crc32(d) { let c = ~0; for (const b of d) { c ^= b; for (let k = 0; k < 8; k++) c = c >>> 1 ^ (0xEDB88320 & -(c & 1)); } return ~c >>> 0; }
  // Cut the file into parts and add spare parts: any missing parts, up to the number of spares, can be rebuilt.
  function shares(S, data, spare, layers) {
    const room = S.CAP - 7, k = Math.ceil(data.length / room), m = Math.max(spare, ((-(k + spare)) % layers + layers) % layers + spare), n = Math.ceil(data.length / k);
    if (k + m >= 128) throw Error('too many codes: pick a bigger code size');
    const rows = []; for (let i = 0; i < k; i++) { const r = new Uint8Array(n); r.set(data.subarray(i * n, (i + 1) * n)); rows.push(r); }
    const fid = crc32(data) & 0xFFFF, inv = v => EXP[255 - LOG[v]];
    for (let j = 0; j < m; j++) { const out = new Uint8Array(n); for (let i = 0; i < k; i++) { const c = inv((255 - j) ^ i); for (let t = 0; t < n; t++) out[t] ^= mul(c, rows[i][t]); } rows.push(out); }
    return { parts: rows.map((r, i) => { const o = new Uint8Array(7 + n); o.set([84, 82, fid >> 8, fid & 255, i + 1, k, m]); o.set(r, 7); return o; }), k, m };
  }
  // grids -> SVG markup; one grid is black and white, three grids are printed as cyan, magenta and yellow layers
  function svg(grids, N) {
    const one = grids.length === 1, paths = {};
    for (let y = 0; y < N; y++) for (let x = 0; x < N;) {
      const v = one ? grids[0][y * N + x] : grids[0][y * N + x] | grids[1][y * N + x] << 1 | grids[2][y * N + x] << 2;
      if (!v) { x++; continue; }
      let e = x; while (e < N && (one ? grids[0][y * N + e] : grids[0][y * N + e] | grids[1][y * N + e] << 1 | grids[2][y * N + e] << 2) === v) e++;
      (paths[v] = paths[v] || []).push(`M${x} ${y}h${e - x}v1h${x - e}z`); x = e;
    }
    const fill = v => one ? '#000' : '#' + [0, 1, 2].map(k => v >> k & 1 ? '00' : 'ff').join('');
    return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${N} ${N}" shape-rendering="crispEdges"><rect width="${N}" height="${N}" fill="#fff"/>${Object.keys(paths).map(v => `<path fill="${fill(+v)}" d="${paths[v].join('')}"/>`).join('')}</svg>`;
  }
  return { SPEC, setup, encode, shares, svg };
})();
if (typeof module !== 'undefined') module.exports = QRGen;
