// Command-line compressor, same files as the app.  node tools/tacho.js c book.txt book.t5   |   node tools/tacho.js d book.t5 book.txt
// Joins hard-wrapped lines first (src/eol.js) and marks such files "T6"; tools/tacho5.cpp reads and writes plain "T5" files only.
const fs = require('fs'), path = require('path'), R = f => new Uint8Array(fs.readFileSync(path.join(__dirname, '..', f)));
const Tacho = require('../src/engine.js'), EOL = require('../src/eol.js');
const [cmd, src, dst] = process.argv.slice(2);
if (!['c', 'd'].includes(cmd) || !dst) { console.log('node tools/tacho.js c book.txt book.t5   compress\nnode tools/tacho.js d book.t5 book.txt   restore'); process.exit(1); }
(async () => {
  const e = await Tacho.create(R('model/kern.wasm'), R('model/network.bin'), R('model/tables.bin')); await e.start(R('model/english.bin'));
  const b = new Uint8Array(fs.readFileSync(src)), t = Date.now();
  if (cmd === 'c') { const pre = EOL.encode(b), o = await e.compress(pre[0] ? pre : b); if (pre[0]) o[1] = 54; fs.writeFileSync(dst, o);
    console.log(`${b.length} -> ${o.length} bytes, ${(8 * o.length / b.length).toFixed(4)} bits/byte${pre[0] ? ', line breaks joined' : ''}, ${((Date.now() - t) / 1000).toFixed(0)} s`); }
  else { let o = await e.open(b); if (b[1] === 54) o = EOL.decode(o); fs.writeFileSync(dst, o); console.log(`${o.length} bytes restored`); }
})().catch(x => { console.error(x.message); process.exit(2); });
