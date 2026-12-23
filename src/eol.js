// EOL transform for tacho: joins hard-wrapped lines before compressing, and rebuilds them exactly after.
// encode(bytes) -> bytes, decode(bytes) -> bytes. First byte: 0 = text left as it was, 1 = EOL transform.
// Layout of version 1: [1][width][crlf 0/1][varint n][n varint gaps], then the text.
// Every line in the text longer than `width` characters is re-wrapped on decode, except the n listed ones.
const EOL = (() => {
  const wrap = (line, W) => { const t = line.split(' '), out = []; let cur = t[0], cl = [...cur].length;
    for (let i = 1; i < t.length; i++) { const wl = [...t[i]].length; if (cl + 1 + wl > W) { out.push(cur); cur = t[i]; cl = wl; } else { cur += ' ' + t[i]; cl += 1 + wl; } }
    out.push(cur); return out; };
  const clen = s => { let n = 0; for (const _ of s) n++; return n; };
  const putv = (a, n) => { while (n >= 128) { a.push(n & 127 | 128); n = Math.floor(n / 128); } a.push(n); };
  const getv = (b, i) => { let n = 0, s = 1; for (;;) { const x = b[i++]; n += (x & 127) * s; s *= 128; if (!(x & 128)) return [n, i]; } };
  const raw = b => { const o = new Uint8Array(b.length + 1); o.set(b, 1); return o; };
  // A line can come from the re-wrap only if it has no space at either end and fits the width (or is one long word).
  // Two lines in a row come from the re-wrap only if the next line's first word would not have fitted on the first.
  function join(lines, W) { // returns {out, exc, joined}, or null when nothing joins
    const len = lines.map(clen), first = lines.map(l => clen(l.split(' ')[0]));
    const fits = q => lines[q] !== '' && lines[q][0] !== ' ' && lines[q].at(-1) !== ' ' && (len[q] <= W || !lines[q].includes(' '));
    const out = [], exc = []; let joined = 0, k = 0;
    while (k < lines.length) {
      let e = k + 1; if (fits(k)) while (e < lines.length && fits(e) && len[e - 1] + 1 + first[e] > W) e++;
      if (e - k > 1) { out.push(lines.slice(k, e).join(' ')); joined += e - k - 1; }
      else { if (len[k] > W) exc.push(out.length); out.push(lines[k]); }
      k = e;
    }
    return joined ? { out, exc, joined } : null;
  }
  function encode(bytes) {
    let s; try { s = new TextDecoder('utf-8', { fatal: true }).decode(bytes); } catch { return raw(bytes); }
    const crlf = s.includes('\r\n'); if (crlf) { if (s.replace(/\r\n/g, '').includes('\r') || s.replace(/\r\n/g, '').includes('\n')) return raw(bytes); s = s.replace(/\r\n/g, '\n'); } else if (s.includes('\r')) return raw(bytes);
    const lines = s.split('\n'); let best = null;
    // try the common widths, keep the one that removes the most line breaks
    const cand = new Map(); for (const l of lines) { const n = clen(l); if (n >= 40 && n <= 120) cand.set(n, (cand.get(n) || 0) + 1); }
    const widths = [...cand.entries()].sort((a, b) => b[1] - a[1]).slice(0, 6).map(e => e[0]);
    for (const W of new Set(widths.flatMap(w => [w, w + 1, w + 2, w + 3]))) { if (W > 255) continue; const r = join(lines, W); if (r && (!best || r.joined > best.joined || (r.joined === best.joined && r.exc.length < best.exc.length))) best = { ...r, W }; }
    // only clearly hard-wrapped prose: verse, plays and unwrapped texts come out worse (measured on Hamlet and Persuasion)
    if (!best || best.joined < 20 * best.exc.length || best.joined < 0.1 * lines.length) return raw(bytes);
    const h = [1, best.W, crlf ? 1 : 0]; putv(h, best.exc.length); let p = 0; for (const e of best.exc) { putv(h, e - p); p = e; }
    const body = new TextEncoder().encode(best.out.join('\n')), o = new Uint8Array(h.length + body.length); o.set(h); o.set(body, h.length);
    const back = decode(o); if (back.length !== bytes.length || back.some((x, i) => x !== bytes[i])) return raw(bytes); // never risk a wrong book
    return o; // same length as the text: the gain comes from fewer line breaks to predict, not fewer bytes
  }
  function decode(b) {
    if (b[0] === 0) return b.slice(1); if (b[0] !== 1) throw Error('unknown text transform ' + b[0]);
    const W = b[1], crlf = b[2]; let [n, i] = getv(b, 3); const exc = new Set(); let p = 0; for (let k = 0; k < n; k++) { let d; [d, i] = getv(b, i); p += d; exc.add(p); }
    const lines = new TextDecoder().decode(b.subarray(i)).split('\n'), out = [];
    lines.forEach((l, q) => { if (!exc.has(q) && clen(l) > W) out.push(...wrap(l, W)); else out.push(l); });
    return new TextEncoder().encode(out.join(crlf ? '\r\n' : '\n'));
  }
  return { encode, decode };
})();
if (typeof module !== 'undefined') module.exports = EOL;
