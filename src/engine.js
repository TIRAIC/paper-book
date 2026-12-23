// tacho engine for browsers. Same arithmetic as tacho5.cpp, step for step, in 32-bit floats.
const Tacho = (() => {
  const fr = Math.fround, imul = Math.imul, C = 192, L = 2, X = 2 * C, CL = C * L, V = 256, HZ = 16, TB = 18, NC = 28, DMASK = 544768, ADD = 193, WARM = 100000;
  const NETLR = fr(0.0003), LRS = fr(0.7), D0 = fr(3), NETDEC = fr(100000);
  const QN = [0,1,2,3,4,5,6,7,7,8,8,8,9,9,9,9,10,10,10,10,10,10,11,11,11,11,11,11,11,11,12,12,12,12,12,12,12,12,13,13,14];
  const ON = []; for (let i = 0; i < NC; i++) if (!((DMASK >> i) & 1) && (i < 20 || ((ADD >> (i - 20)) & 1))) ON.push(i);
  const H = (a, b, c, e) => { let r = (imul(a, 0x2F0B4C47) + imul(b, 0x9E3779B1) + imul(c, 0x85EBCA6B) + imul(e, 0xC2B2AE35)) | 0; r ^= r >>> 15; r = imul(r, 0x2545F491); r ^= r >>> 13; return r; };
  const cvt = new ArrayBuffer(4), cf32 = new Float32Array(cvt), cu32 = new Uint32Array(cvt);
  const c1_ = fr(1.44269504), c2_ = fr(0.69314718), e3 = fr(0.16666667), e4 = fr(0.041666667), e5 = fr(0.0083333333), half = fr(0.5);
  function fexp(x) { if (x < -30) x = -30; if (x > 30) x = 30; const z = fr(x * c1_), k = fr(z + (z < 0 ? -0.5 : 0.5)) | 0, r = fr(fr(z - k) * c2_);
    const p = fr(1 + fr(r * fr(1 + fr(r * fr(half + fr(r * fr(e3 + fr(r * fr(e4 + fr(r * e5))))))))));  cu32[0] = (k + 127) << 23; return fr(p * cf32[0]); }
  const fsig = x => fr(1 / fr(1 + fexp(-x)));

  // same loops without WebAssembly, for browsers that block it: slower, identical results
  function plain(F) {
    const four = (a, b, n, s) => { let p = 0, q = 0, r = 0, t = 0; for (let i = 0; i < n; i += s) { p = fr(p + fr(F[a + i] * F[b + i])); q = fr(q + fr(F[a + i + 1] * F[b + i + 1])); r = fr(r + fr(F[a + i + 2] * F[b + i + 2])); t = fr(t + fr(F[a + i + 3] * F[b + i + 3])); } return [p, q, r, t]; };
    const dot = (a, b, n) => { a >>= 2; b >>= 2; let p = 0, q = 0, r = 0, t = 0, P = 0, Q = 0, R = 0, T = 0; for (let i = 0; i < n; i += 8) { const x = a + i, y = b + i; p = fr(p + fr(F[x] * F[y])); q = fr(q + fr(F[x + 1] * F[y + 1])); r = fr(r + fr(F[x + 2] * F[y + 2])); t = fr(t + fr(F[x + 3] * F[y + 3])); P = fr(P + fr(F[x + 4] * F[y + 4])); Q = fr(Q + fr(F[x + 5] * F[y + 5])); R = fr(R + fr(F[x + 6] * F[y + 6])); T = fr(T + fr(F[x + 7] * F[y + 7])); } return fr(fr(fr(p + P) + fr(q + Q)) + fr(fr(r + R) + fr(t + T))); };
    const axpy = (a, k, b, n) => { a >>= 2; b >>= 2; k = fr(k); for (let i = 0; i < n; i++) F[a + i] = fr(F[a + i] + fr(k * F[b + i])); };
    return { dot, axpy, mdot: (a, b, n) => { const [p, q, r, t] = four(a >> 2, b >> 2, n, 4); return fr(fr(p + q) + fr(r + t)); },
      matvec: (o, M, x, rows, st, n) => { for (let i = 0; i < rows; i++) F[(o >> 2) + i] = dot(M + i * st, x, n); },
      back: (D, G, W, x, a1, n1, a2, n2, rows, st, xn, eps) => { for (let i = 0; i < rows; i++) { const d = F[(D >> 2) + i]; if (Math.abs(d) < eps) continue; axpy(G + i * st, d, x, xn); axpy(a1, d, W + i * st, n1); if (n2) axpy(a2, d, W + i * st + n1 * 4, n2); } },
      adam: (w, g, m, v, n, L, c2) => { w >>= 2; g >>= 2; m >>= 2; v >>= 2; const B1 = fr(0.9), A1 = fr(0.1), B2 = fr(0.999), A2 = fr(0.001), E = fr(1e-6); L = fr(L); c2 = fr(c2); for (let i = 0; i < n; i++) { const q = F[g + i], a = fr(fr(B1 * F[m + i]) + fr(A1 * q)), b = fr(fr(B2 * F[v + i]) + fr(A2 * fr(q * q))); F[m + i] = a; F[v + i] = b; F[w + i] = fr(F[w + i] - fr(fr(L * a) / fr(fr(Math.sqrt(fr(b * c2))) + E))); F[g + i] = 0; } } };
  }

  async function create(kernBytes, weights, tables) {
    const tb = new Int32Array(tables.buffer.slice(tables.byteOffset, tables.byteOffset + 32768)), ST = new Float32Array(4096), SQ = new Float32Array(4097);
    for (let i = 0; i < 4096; i++) { ST[i] = tb[i] / 4096; SQ[i] = tb[4096 + i] / 4194304; }
    const squash = x => { if (x > fr(11.9)) x = fr(11.9); if (x < fr(-11.9)) x = fr(-11.9); const f = fr(fr(x * 170) + 2048), i = f | 0, w = fr(f - i); return fr(SQ[i] + fr(fr(SQ[i + 1] - SQ[i]) * w)); };
    // ---- memory plan (byte offsets) ----
    let top = 1024; const al = n => { const p = top; top = (top + n * 4 + 63) & ~63; return p; };
    const NW = L * 3 * (V * C + C * X + C) + V * CL + V, W = al(NW), G = al(NW), M = al(NW), VV = al(NW);
    const oE = (l, k) => (l * 3 + k) * (V * C + C * X + C) * 4, oR = (l, k) => oE(l, k) + V * C * 4, oB = (l, k) => oR(l, k) + C * X * 4, oO = oE(L, 0), oOB = oO + V * CL * 4;
    const S = (HZ + 1) * CL, hh = al(S), cc = al(S), gf = al(S), gg = al(S), go = al(S), gx = al((HZ + 1) * L * X), pr = al((HZ + 1) * V), tmp = al(C), DD = al(C * 3), dh = al(CL), dc = al(CL), nh = al(CL), up = al(CL), De = al(V);
    const N = 124, IN = al(N), FI = al(8), sets = [1024, 2048, 2048, 768, 1024, 4096, 2048], MX = sets.map(q => al(N * q)), FW = al(8 * 256);
    let F, K; try { if (create.slow) throw 0; const mem = new WebAssembly.Memory({ initial: Math.ceil(top / 65536) + 1 }); K = (await WebAssembly.instantiate(kernBytes, { e: { m: mem } })).instance.exports; F = new Float32Array(mem.buffer); } catch (e) { F = new Float32Array((Math.ceil(top / 65536) + 1) * 16384); K = plain(F); }
    const f4 = p => p >> 2; const fW = f4(W), fG = f4(G);
    { // weights: 8-bit, one scale per table
      const dv = new DataView(weights.buffer, weights.byteOffset); if (dv.getInt32(0, true) !== C || dv.getInt32(4, true) !== L) throw Error('wrong network file'); let p = 8, q = fW; const t = n => { const sc = dv.getFloat32(p, true); p += 4; for (let i = 0; i < n; i++) F[q++] = fr(dv.getInt8(p++) * sc); };
      for (let l = 0; l < L; l++) for (let k = 0; k < 3; k++) { t(V * C); t(C * X); t(C); } t(V * CL); t(V); }
    // ---- network ----
    let t = 0, steps = 0, b1 = 1, b2 = 1, frozen = true, netOn = true; const prob = new Float32Array(256).fill(1 / 256), sy = new Int32Array(HZ + 1), ty = new Int32Array(HZ + 1), at = (b, tt, l) => b + (tt * L + l) * C * 4;
    function forward(s) {
      t++; sy[t] = s;
      for (let l = 0; l < L; l++) {
        const x = gx + (t * L + l) * X * 4; F.copyWithin(f4(x), f4(at(hh, t - 1, l)), f4(at(hh, t - 1, l)) + C); if (l) F.copyWithin(f4(x) + C, f4(at(hh, t, l - 1)), f4(at(hh, t, l - 1)) + C); else F.fill(0, f4(x) + C, f4(x) + X);
        const xn = l ? X : C, out = [f4(at(gf, t, l)), f4(at(gg, t, l)), f4(at(go, t, l))], T = f4(tmp);
        for (let k = 0; k < 3; k++) { K.matvec(tmp, W + oR(l, k), x, C, X * 4, xn); const e = fW + f4(oE(l, k)) + s * C, b = fW + f4(oB(l, k)), o = out[k]; if (k === 1) for (let i = 0; i < C; i++) { const a = fr(fr(F[e + i] + F[b + i]) + F[T + i]); F[o + i] = fr(fr(2 * fsig(fr(2 * a))) - 1); } else for (let i = 0; i < C; i++) F[o + i] = fsig(fr(fr(F[e + i] + F[b + i]) + F[T + i])); }
        const a = f4(at(cc, t, l)), pc = f4(at(cc, t - 1, l)), h = f4(at(hh, t, l)), [f, g, q] = out; for (let i = 0; i < C; i++) { const v = fr(fr(F[f + i] * F[pc + i]) + fr(fr(1 - F[f + i]) * F[g + i])); F[a + i] = v; F[h + i] = fr(F[q + i] * v); }
      }
      const P = pr + t * V * 4, p = f4(P), ob = fW + f4(oOB); K.matvec(P, W + oO, at(hh, t, 0), V, CL * 4, CL); let mx = fr(-1e9); for (let v = 0; v < V; v++) { const a = fr(F[ob + v] + F[p + v]); F[p + v] = a; if (a > mx) mx = a; } let z = 0; for (let v = 0; v < V; v++) { const a = fexp(fr(F[p + v] - mx)); F[p + v] = a; z = fr(z + a); } for (let v = 0; v < V; v++) prob[v] = F[p + v] = fr(F[p + v] / z);
    }
    function learn() {
      steps++; b1 *= 0.9; b2 *= 0.999; F.fill(0, f4(dh), f4(dh) + CL); F.fill(0, f4(dc), f4(dc) + CL); const D = f4(De), U = f4(up), DCx = f4(dc), DDx = f4(DD), eps = fr(1e-5);
      for (let tt = HZ; tt >= 1; tt--) {
        const p = f4(pr) + tt * V; F.copyWithin(U, f4(dh), f4(dh) + CL); const gb = fG + f4(oOB); for (let v = 0; v < V; v++) { const e = fr(F[p + v] - (v === ty[tt] ? 1 : 0)); F[D + v] = e; if (!(e < eps && e > -eps)) F[gb + v] = fr(F[gb + v] + e); }
        K.back(De, G + oO, W + oO, at(hh, tt, 0), up, CL, 0, 0, V, CL * 4, CL, eps); F.fill(0, f4(nh), f4(nh) + CL);
        for (let l = L - 1; l >= 0; l--) {
          const f = f4(at(gf, tt, l)), g = f4(at(gg, tt, l)), q = f4(at(go, tt, l)), a = f4(at(cc, tt, l)), pc = f4(at(cc, tt - 1, l)), s = sy[tt], u0 = U + l * C, d0 = DCx + l * C;
          for (let i = 0; i < C; i++) { const e = F[u0 + i], Fi = F[f + i], Gi = F[g + i], Qi = F[q + i], d = fr(F[d0 + i] + fr(e * Qi)), nf = fr(1 - Fi); F[DDx + i] = fr(fr(fr(d * fr(F[pc + i] - Gi)) * Fi) * nf); F[DDx + C + i] = fr(fr(d * nf) * fr(1 - fr(Gi * Gi))); F[DDx + 2 * C + i] = fr(fr(fr(e * F[a + i]) * Qi) * fr(1 - Qi)); F[d0 + i] = fr(d * Fi); }
          for (let k = 0; k < 3; k++) { const ge = fG + f4(oE(l, k)) + s * C, gb = fG + f4(oB(l, k)), z = DDx + k * C; for (let i = 0; i < C; i++) { F[ge + i] = fr(F[ge + i] + F[z + i]); F[gb + i] = fr(F[gb + i] + F[z + i]); }
            K.back(DD + k * C * 4, G + oR(l, k), W + oR(l, k), gx + (tt * L + l) * X * 4, nh + l * C * 4, C, l ? up + (l - 1) * C * 4 : 0, l ? C : 0, C, X * 4, l ? X : C, 0); }
        }
        F.copyWithin(f4(dh), f4(nh), f4(nh) + CL);
      }
      const lr = fr(fr(NETLR / fr(Math.sqrt(fr(1 + fr(fr(steps * HZ) / NETDEC))))) + fr(NETLR * fr(0.05))); K.adam(W, G, M, VV, NW, fr(lr * fr(1 / (1 - b1))), fr(1 / (1 - b2)));
    }
    function netByte(s) { if (t > 0) { ty[t] = s; if (t === HZ) { if (!frozen) learn(); for (const b of [hh, cc]) F.copyWithin(f4(b), f4(at(b, HZ, 0)), f4(at(b, HZ, 0)) + CL); t = 0; } } forward(s); }

    // ---- contexts ----
    const size = 1 << TB, nd = ON.length, slots = new ArrayBuffer(nd * size * 8), S16 = new Uint16Array(slots), S8 = new Uint8Array(slots); for (let i = 1; i < S16.length; i += 4) S16[i] = 32768;
    const map = new Uint32Array(nd * 2048), h = new Int32Array(NC), cur = new Int32Array(nd), mi = new Int32Array(nd); { const one = new Uint32Array(2048); for (let a = 0; a < 16; a++) for (let b = 0; b < 16; b++) for (let l = 0; l < 8; l++) one[(a * 16 + b) * 8 + l] = Math.floor((b + 0.4) / (a + b + 0.8) * 4194303) << 10; for (let i = 0; i < nd; i++) map.set(one, i * 2048); }
    const REC = new Int32Array(256); for (let i = 1; i < 256; i++) REC[i] = 65536 / Math.min(i + 0.6, 250) | 0; REC[0] = 65535; REC[1] = 65535 * 6 / 10 | 0;
    for (let i = 0; i < 7; i++) F.fill(fr(0.1), f4(MX[i]), f4(MX[i]) + N * sets[i]); F.fill(fr(1 / 7), f4(FW), f4(FW) + 2048);
    const apm = n => { const a = new Uint16Array(n * 33); for (let j = 0; j < 33; j++) { const v = fr(squash(fr((j - 16) * 0.5)) * 65535) | 0; for (let i = 0; i < n; i++) a[i * 33 + j] = v; } return a; }, A = [apm(256), apm(65536), apm(65536), apm(65536)], ai = new Int32Array(4);
    const app = (k, st, cx) => { let f = fr(fr(st + 8) * 2); if (f < 0) f = 0; if (f > fr(31.99)) f = fr(31.99); const j = f | 0, w = fr(f - j), a = A[k], b = cx * 33 + j; ai[k] = b + (w > 0.5 ? 1 : 0); return fr(fr(fr(a[b] * fr(1 - w)) + fr(a[b + 1] * w)) / 65536); };
    let buf = new Uint8Array(1 << 20), pos = 0, c0 = 1, bit = 0, c4 = 0, c8 = 0, w0 = 0, w1 = 0, w2 = 0, w3 = 0, sent = 0, wl = 0, lastP = 0, quo = 0, nlo = 0, nhi = 256, lrScale = fr(1), P = 0; const ind1 = new Int32Array(256), ind2 = new Int32Array(65536), sel = new Int32Array(7), mpr = new Float32Array(7); let fpr = 0;
    const MM = [5, 9, 16].map(ml => { const sm = new Uint32Array(128).fill(Math.floor(0.5 * 4194303) << 10); for (let i = 0; i < 64; i++) sm[i * 2] = Math.floor((0.75 + 0.2 * i / 64) * 4194303) << 10; return { ml, tab: new Int32Array(1 << 20), ptr: 0, len: 0, pred: 0, sm, si: 0, on: false }; });
    function contexts() {
      const a = c4 & 255, b = (c4 >>> 8) & 255, d = (c4 >>> 16) & 255; let i = 0;
      h[i++] = 0; h[i++] = H(1, a, 0, 0); h[i++] = H(2, c4 & 0xffff, 0, 0); h[i++] = H(3, c4 & 0xffffff, 0, 0); h[i++] = H(4, c4, 0, 0); h[i++] = H(5, c4, c8 & 255, 0); h[i++] = H(6, c4, c8 & 0xffff, 0); h[i++] = H(8, c4, c8, 0);
      h[i++] = H(9, w0, a, 0); h[i++] = H(10, w0, w1, 0); h[i++] = H(11, w0, w1, w2); h[i++] = H(12, w0, w2, 0); h[i++] = 0; h[i++] = H(14, w0, lastP, sent); h[i++] = 0; h[i++] = H(16, ind2[c4 & 0xffff] & 0xffffff, 0, 0); h[i++] = H(17, c4 & 0xf0ffff, 0, 0);
      h[i++] = H(18, w1, a, wl); h[i++] = H(19, b | d << 8, wl, 0); h[i++] = 0; h[i++] = H(21, c4 & 0xffffff, w1, 0); h[26] = H(27, wsh, a, 0); h[27] = H(28, w0, quo, 0);
      for (let k = 0; k < NC; k++) h[k] = H(h[k], k + 77, 0, 0);
    }
    let wsh = 0; const i0 = f4(IN), mask = size - 1, c15 = fr(1.5);
    function predict() {
      let hits = 0;
      for (let k = 0; k < nd; k++) {
        const i = ON[k], x = H(h[i], c0, i, 0), ck = x >>> 16, ix = imul(x, 0x9E3779B1) >>> (32 - TB), base = k << TB; let s = -1, low = 999, bs = 0; for (let j = 0; j < 4; j++) { const q = (base + ((ix ^ j) & mask)) * 8, n = S8[q + 4]; if (n && S16[q >> 1] === ck) { s = q; break; } if (n < low) { low = n; bs = q; } }
        let j = i0 + i * 4; if (s < 0) { s = bs; S16[s >> 1] = ck; S16[(s >> 1) + 1] = 32768; S8[s + 4] = S8[s + 5] = S8[s + 6] = S8[s + 7] = 0; cur[k] = s; mi[k] = -1; F[j] = F[j + 1] = F[j + 2] = F[j + 3] = 0; continue; }
        cur[k] = s; hits++; const n = S8[s + 4], n0 = S8[s + 5], n1 = S8[s + 6], q = (QN[n0] * 16 + QN[n1]) * 8 + (S8[s + 7] & 3) + (bit > 3 ? 4 : 0); mi[k] = k * 2048 + q; const p = map[mi[k]] >>> 16, a = ST[p >> 4], b = ST[S16[(s >> 1) + 1] >> 4], cf = n > 30 ? 30 : n;
        F[j] = a; F[j + 1] = fr(b * fr(cf / fr(cf + c15))); F[j + 2] = (p - 32768) / 16384; F[j + 3] = n0 === 0 || n1 === 0 ? fr(a * 0.5) : 0;
      }
      let best = 0, j = i0 + NC * 4; const K1 = 8 - bit;
      for (let k = 0; k < 3; k++) { const m = MM[k]; m.on = false; F[j] = F[j + 1] = 0; if (m.len > 0 && ((buf[m.ptr] + 256) >> K1) === c0) { const e = (buf[m.ptr] >> (7 - bit)) & 1; let l = m.len > 31 ? 31 + (m.len > 48) + (m.len > 100) + (m.len > 300) : m.len; m.si = l * 2; m.pred = e; m.on = true; let p = m.sm[m.si] >>> 16; if (p > 65500) p = 65500; const s = ST[p >> 4]; F[j] = e ? s : -s; F[j + 1] = (e ? 1 : -1) * (p - 32768) / 16384; if (k === 0 || l > best) best = l; } else m.len = 0; j += 2; }
      { const mid = (nlo + nhi) >> 1; let a = fr(1e-6), b = a; for (let v = nlo; v < mid; v++) a = fr(a + prob[v]); for (let v = mid; v < nhi; v++) b = fr(b + prob[v]); const p = fr(b / fr(a + b)); let q = fr(p * 65535) | 0; if (q < 16) q = 16; if (q > 65519) q = 65519; F[j++] = ST[q >> 4]; F[j++] = fr(fr(p - half) * 2); } F[j++] = fr(0.4); while (j < i0 + N) F[j++] = 0;
      const c1 = c4 & 255, c2 = (c4 >>> 8) & 255, lq = best === 0 ? 0 : best < 12 ? 1 : best < 24 ? 2 : 3;
      sel[0] = c0 + 256 * lq; sel[1] = c0 + 256 * (hits < 8 ? 0 : hits < 10 ? 1 : hits < 12 ? 2 : hits < 14 ? 3 : hits < 16 ? 4 : hits < 18 ? 5 : hits < 20 ? 6 : 7); sel[2] = c1 * 8 + bit; sel[3] = c0 + 256 * (wl === 0 ? 0 : wl < 4 ? 1 : 2); sel[4] = (best > 40 ? 40 : best) * 8 + bit; sel[5] = ((c2 >> 4) * 16 + (c1 >> 4)) * 8 + bit; sel[6] = c0 + 256 * (c1 > 127 ? 1 : c1 === 32 ? 2 : c1 >= 97 && c1 <= 122 ? 3 : c1 >= 65 && c1 <= 90 ? 4 : c1 === 10 ? 5 : 6);
      for (let i = 0; i < 7; i++) { let d = K.mdot(MX[i] + sel[i] * N * 4, IN, N); if (d > 11.5) d = 11.5; if (d < -11.5) d = -11.5; mpr[i] = squash(d); F[f4(FI) + i] = d; }
      let st = K.mdot(FW + c0 * 32, FI, 8); if (st > 11.5) st = 11.5; if (st < -11.5) st = -11.5; fpr = squash(st);
      const pa = app(0, st, c0), pb = app(1, st, (c0 | c1 << 8) & 0xffff), pc = app(2, st, H(c0, c4 & 0xffff, 0, 0) & 0xffff), pe = app(3, st, H(c0, w0, c1, 0) & 0xffff);
      const r = fr(fr(fpr * FA) + fr(fr(fr(fr(pa * T1) + fr(pb * T2)) + fr(pc * T3)) + fr(pe * T2))), q = fr(r * 65536) | 0; P = q < 16 ? 16 : q > 65520 ? 65520 : q;
    }
    const FA = fr(1 - fr(0.6)), T1 = fr(0.1), T2 = fr(0.15), T3 = fr(0.2), LR0 = fr(0.0025), LR1 = fr(0.0005);
    function update(y) {
      for (let i = 0; i < 7; i++) K.axpy(MX[i] + sel[i] * N * 4, fr(fr(fr(y - mpr[i]) * LR0) * lrScale), IN, N); K.axpy(FW + c0 * 32, fr(fr(y - fpr) * LR1), FI, 8);
      for (let k = 0; k < 4; k++) { const r = k ? 6 : 7, g = (y << 16) + (y << r) - y - y, a = A[k], i = ai[k]; a[i] += (g - a[i]) >> r; }
      for (let k = 0; k < nd; k++) { const s = cur[k], m = mi[k]; if (m >= 0) { const v = map[m]; let n = v & 1023, p = v >>> 10; p += ((y << 22) - y - p) * (1 / (n + 1.6)) | 0; if (n < 1000) n++; map[m] = p << 10 | n; }
        if (S8[s + 4] < 255) S8[s + 4]++; const r = REC[S8[s + 4]], q = (s >> 1) + 1; S16[q] = S16[q] + (imul((y ? 65535 : 0) - S16[q], r) >> 16); const a = y ? s + 6 : s + 5, b = y ? s + 5 : s + 6; if (S8[a] < 40) S8[a]++; if (S8[b] > 2) S8[b] = (S8[b] + 3) >> 1; S8[s + 7] = S8[s + 7] << 1 | y; }
      for (const m of MM) if (m.on) { const v = m.sm[m.si]; let n = v & 1023, p = v >>> 10; const ok = m.pred === y ? 1 : 0; p += ((ok << 22) - ok - p) * (1 / (n + 1.6)) | 0; if (n < 1000) n++; m.sm[m.si] = p << 10 | n; }
      const mid = (nlo + nhi) >> 1; if (y) nlo = mid; else nhi = mid; c0 = c0 * 2 + y; if (++bit === 8) { const c = c0 & 255; if (netOn) netByte(c); nlo = 0; nhi = 256; byteDone(c); c0 = 1; bit = 0; lrScale = -1; } predict();
      if (lrScale < 0) lrScale = fr(LRS * fr(1 + fr(D0 / fr(1 + fr(fr(pos) / 30000)))));
    }
    function byteDone(c) {
      if (pos === buf.length) { const b = new Uint8Array(pos * 2); b.set(buf); buf = b; } buf[pos++] = c; const q = c4 & 0xffff; ind2[q] = ind2[q] << 8 | c; c8 = c8 << 8 | c4 >>> 24; c4 = c4 << 8 | c;
      const up_ = c >= 65 && c <= 90, lc = up_ ? c + 32 : c, Lt = lc >= 97 && lc <= 122; if (c === 34) quo ^= 1; if (c === 10) quo = 0; if (c === 0x9c && ((c4 >>> 8) & 0xffff) === 0xe280) quo = 1; if (c === 0x9d && ((c4 >>> 8) & 0xffff) === 0xe280) quo = 0;
      const k = Lt ? (up_ ? 2 : 1) : c === 32 ? 3 : c < 128 ? c & 31 | 32 : 4; if (k !== 1 || (wsh & 63) !== 1) wsh = wsh << 6 | k;
      if (Lt) { w0 = H(w0, lc, 3, 0); wl++; } else if (c === 39 && wl) w0 = H(w0, c, 3, 0); else { if (wl) { w3 = w2; w2 = w1; w1 = w0; sent = sent < 3 ? sent + 1 : 3; } w0 = 0; wl = 0; if (c !== 32) lastP = c; if (c === 46 || c === 33 || c === 63 || c === 10) sent = 0; }
      for (const m of MM) { if (m.len > 0 && buf[m.ptr] === c) { m.len++; m.ptr++; if (m.len > 65000) m.len = 65000; } else m.len = 0;
        if (pos >= m.ml) { let x = 0; for (let i = 0; i < m.ml; i++) { x = imul(x + buf[pos - 1 - i] + 1, 0x2F0B4C47); x ^= x >>> 13; } x = imul(x, 0x9E3779B1) >>> 12; if (m.len === 0) { const q = m.tab[x]; if (q > 0) { let l = 0; while (l < 400 && l < q && buf[q - 1 - l] === buf[pos - 1 - l]) l++; if (l >= m.ml) { m.len = l; m.ptr = q; } } } m.tab[x] = pos; } }
      contexts();
    }
    contexts(); predict();

    // ---- arithmetic decoder / encoder ----
    function unvar(b, i) { let n = 0, s = 1; for (; ;) { const x = b[i++]; n += (x & 127) * s; s *= 128; if (!(x & 128)) return [n, i]; if (i >= b.length) throw Error('damaged'); } }
    async function unpack(b, i, n, sample, progress) {
      let a = 0, e = 0xffffffff, x = 0; const nx = () => i < b.length ? b[i++] : 0; for (let k = 0; k < 4; k++) x = (x * 256 + nx()) >>> 0; const out = new Uint8Array(n); let last = Date.now();
      for (let k = 0; k < n; k++) { if (sample) netOn = n - k <= WARM; let v = 1; while (v < 256) { const m = (a + Math.floor((e - a) * P / 65536)) >>> 0, y = x <= m ? 1 : 0; if (y) e = m; else a = m + 1; while (((a ^ e) & 0xff000000) === 0) { a = (a << 8) >>> 0; e = (e << 8 | 255) >>> 0; x = ((x << 8) | nx()) >>> 0; } update(y); v = v * 2 + y; } out[k] = v; if ((k & 127) === 0 && progress && Date.now() - last > 120) { last = Date.now(); await progress(k / n, out, k); } }
      return out;
    }
    async function pack(t, progress) {
      let a = 0, e = 0xffffffff, last = Date.now(); const o = [];
      for (let k = 0; k < t.length; k++) { for (let j = 7; j >= 0; j--) { const y = (t[k] >> j) & 1, m = (a + Math.floor((e - a) * P / 65536)) >>> 0; if (y) e = m; else a = m + 1; while (((a ^ e) & 0xff000000) === 0) { o.push(e >>> 24); a = (a << 8) >>> 0; e = (e << 8 | 255) >>> 0; } update(y); } if ((k & 127) === 0 && progress && Date.now() - last > 120) { last = Date.now(); await progress(k / t.length); } }
      for (let k = 1; k <= 4; k++) { const m = k === 4 ? 0 : (0xffffffff >>> (8 * k)), s = a + m, v = s > 0xffffffff ? 0 : (s & ~m) >>> 0; if (v >= a && v <= e) { for (let i = 0; i < k; i++) o.push((v >>> (24 - 8 * i)) & 255); break; } }
      while (o.length && o[o.length - 1] === 0) o.pop(); return o;
    }
    const hash = (r, x) => { for (let i = 0; i < x.length; i++) r = imul(r ^ x[i], 16777619); return r; }; let base = 0;
    return {
      async start(eng, progress) { const [n, i] = unvar(eng, 0); const t = await unpack(eng, i, n, true, progress); base = hash(2166136261 | 0, t); netOn = true; frozen = false; },
      async compress(t, progress) { let q = hash(base, t); q ^= q >>> 16; const o = [84, 53, q & 255, (q >>> 8) & 255]; let n = t.length; do { o.push((n & 127) | (n > 127 ? 128 : 0)); n = Math.floor(n / 128); } while (n); return new Uint8Array(o.concat(await pack(t, progress))); },
      async open(f, progress) { if (f[0] !== 84 || (f[1] !== 53 && f[1] !== 54)) throw Error('not a tacho 5 file'); const [n, i] = unvar(f, 4), o = await unpack(f, i, n, false, progress); let q = hash(base, o); q ^= q >>> 16; if ((q & 255) !== f[2] || ((q >>> 8) & 255) !== f[3]) throw Error('check failed'); return o; }
    };
  }
  return { create };
})();
if (typeof module !== 'undefined') module.exports = Tacho;
