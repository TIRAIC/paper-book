import base64,re,shutil,os
R=''
r=lambda f:open(f,encoding='utf-8').read(); b=lambda f:base64.b64encode(open(f,'rb').read()).decode()
strip=lambda s:re.sub(r"\nif \(typeof module.*","",s)
h=r(R+'src/app.src.html')
for k,v in (('/*QR*/',strip(r(R+'src/qrread.js'))),('/*COLOR*/','\n'+strip(r(R+'src/qrcolor.js'))),('/*SPARE*/',strip(r(R+'src/spare.js'))),('/*GEN*/',strip(r(R+'src/qrgen.js'))),('/*ENGINE*/','\n'+strip(r(R+'src/engine.js'))),('/*EOL*/','\n'+strip(r(R+'src/eol.js'))),('/*KERN*/',b(R+'model/kern.wasm')),('/*NET*/',b(R+'model/network.bin')),('/*TAB*/',b(R+'model/tables.bin')),('/*ENG*/',b(R+'model/english.bin'))): assert k in h,k; h=h.replace(k,v)
for f in ('engine.js','qrread.js','qrcolor.js','qrgen.js','spare.js','eol.js'): assert '</script' not in r(R+'src/'+f)
open(R+'index.html','w',encoding='utf-8',newline='\n').write(h); print(len(h)//1024,'KB')
