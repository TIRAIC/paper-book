// Spare codes. Data is cut into K equal parts; M extra parts are mixed from them (Cauchy matrix over GF(256)).
// Any K of the K+M codes rebuild the file. Header: T R, file id (2), number, K, M, then the part.
const Spare = (() => {
  const E = new Uint8Array(512), L = new Uint8Array(256); for (let i = 0, x = 1; i < 255; i++) { E[i] = E[i + 255] = x; L[x] = i; x = x << 1 ^ (x & 128 ? 0x11D : 0); }
  const mul = (a, b) => a && b ? E[L[a] + L[b]] : 0, inv = a => E[255 - L[a]], co = (j, i) => inv((255 - j) ^ i); // row j of the spares, column i
  function rebuild(parts, K, M) { // parts: {number: Uint8Array}, numbers 1..K+M
    const have = Object.keys(parts).map(Number), miss = []; for (let i = 0; i < K; i++) if (!parts[i + 1]) miss.push(i); if (have.length < K) return null; const n = parts[have[0]].length, out = new Uint8Array(K * n);
    for (let i = 0; i < K; i++) if (parts[i + 1]) out.set(parts[i + 1], i * n); if (!miss.length) return out;
    const rows = have.filter(x => x > K).slice(0, miss.length).map(x => x - K - 1), m = miss.length, A = rows.map(j => miss.map(i => co(j, i))), B = rows.map(j => { const s = parts[K + 1 + j].slice(); for (let i = 0; i < K; i++) if (parts[i + 1]) { const c = co(j, i), d = parts[i + 1]; for (let b = 0; b < n; b++) s[b] ^= mul(c, d[b]); } return s; });
    for (let i = 0; i < m; i++) { let p = i; while (p < m && !A[p][i]) p++; if (p === m) return null;[A[i], A[p]] = [A[p], A[i]];[B[i], B[p]] = [B[p], B[i]]; const q = inv(A[i][i]); A[i] = A[i].map(v => mul(v, q)); B[i] = B[i].map(v => mul(v, q)); for (let k = 0; k < m; k++) if (k !== i && A[k][i]) { const f = A[k][i]; A[k] = A[k].map((v, z) => v ^ mul(f, A[i][z])); for (let b = 0; b < n; b++) B[k][b] ^= mul(f, B[i][b]); } }
    miss.forEach((i, k) => out.set(B[k], i * n)); return out;
  }
  return { rebuild };
})();
if (typeof module !== 'undefined') module.exports = Spare;
