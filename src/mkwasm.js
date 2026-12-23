// Writes kern.wasm by hand: the few number-crunching loops the engine needs, with 128-bit SIMD.
const fs=require('fs');
const u=n=>{const o=[];do{let b=n&127;n>>>=7;if(n)b|=128;o.push(b)}while(n);return o}, s=n=>{const o=[];for(;;){const b=n&127;n>>=7;if((n===0&&!(b&64))||(n===-1&&(b&64))){o.push(b);return o}o.push(b|128)}};
const f32=x=>[...new Uint8Array(new Float32Array([x]).buffer)], vec=a=>[...u(a.length),...a.flat()], I=0x7f,F=0x7d,V=0x7b;
const get=i=>[0x20,...u(i)],set=i=>[0x21,...u(i)],tee=i=>[0x22,...u(i)],ic=n=>[0x41,...s(n)],fc=x=>[0x43,...f32(x)],add=[0x6a],sub=[0x6b],mul=[0x6c];
const sd=(...n)=>[0xfd,...n.flatMap(u)], vl=(o=0)=>[0xfd,0,2,...u(o)], vs=(o=0)=>[0xfd,11,2,...u(o)], splat=sd(19), ext=l=>[0xfd,31,l], vadd=sd(228),vsub=sd(229),vmul=sd(230),vdiv=sd(231),vsqrt=sd(227), vz=[0xfd,12,...Array(16).fill(0)];
const fl=[0x2a,2,0],fst=[0x38,2,0],fabs=[0x8b],flt=[0x5d],fadd=[0x92];
const loop=b=>[0x03,0x40,...b,0x0b], brif=n=>[0x0d,...u(n)], block=b=>[0x02,0x40,...b,0x0b], ltu=[0x49], call=i=>[0x10,...u(i)], iff=b=>[0x04,0x40,...b,0x0b];
const hsum=v=>[...get(v),...ext(0),...get(v),...ext(1),...fadd,...get(v),...ext(2),...get(v),...ext(3),...fadd,...fadd];
const bump=(p,n)=>[...get(p),...ic(n),...add,...set(p)];
const fn=[];
// 0 dot(a,b,n) n multiple of 8
fn.push({n:'dot',p:[I,I,I],r:[F],l:[I,V,V],b:[...get(0),...get(2),...ic(4),...mul,...add,...set(3), ...loop([...get(4),...get(0),...vl(),...get(1),...vl(),...vmul,...vadd,...set(4), ...get(5),...get(0),...vl(16),...get(1),...vl(16),...vmul,...vadd,...set(5), ...bump(0,32),...bump(1,32),...get(0),...get(3),...ltu,...brif(0)]), ...get(4),...get(5),...vadd,...set(4),...hsum(4)]});
// 1 axpy(a,k,b,n) n multiple of 4
fn.push({n:'axpy',p:[I,F,I,I],r:[],l:[I,V],b:[...get(1),...splat,...set(5),...get(0),...get(3),...ic(4),...mul,...add,...set(4),...loop([...get(0),...get(0),...vl(),...get(5),...get(2),...vl(),...vmul,...vadd,...vs(),...bump(0,16),...bump(2,16),...get(0),...get(4),...ltu,...brif(0)])]});
// 2 adam(w,g,m,v,n,L,c2)
fn.push({n:'adam',p:[I,I,I,I,I,F,F],r:[],l:[I,V,V,V],b:[...get(0),...get(4),...ic(4),...mul,...add,...set(7),...loop([...get(1),...vl(),...set(8),
 ...fc(0.9),...splat,...get(2),...vl(),...vmul,...fc(0.1),...splat,...get(8),...vmul,...vadd,...set(9), ...fc(0.999),...splat,...get(3),...vl(),...vmul,...fc(0.001),...splat,...get(8),...get(8),...vmul,...vmul,...vadd,...set(10),
 ...get(2),...get(9),...vs(),...get(3),...get(10),...vs(), ...get(0),...get(0),...vl(),...get(5),...splat,...get(9),...vmul,...get(10),...get(6),...splat,...vmul,...vsqrt,...fc(1e-6),...splat,...vadd,...vdiv,...vsub,...vs(), ...get(1),...vz,...vs(),
 ...bump(0,16),...bump(1,16),...bump(2,16),...bump(3,16),...get(0),...get(7),...ltu,...brif(0)])]});
// 3 mdot(a,b,n) one 4-wide running sum
fn.push({n:'mdot',p:[I,I,I],r:[F],l:[I,V],b:[...get(0),...get(2),...ic(4),...mul,...add,...set(3),...loop([...get(4),...get(0),...vl(),...get(1),...vl(),...vmul,...vadd,...set(4),...bump(0,16),...bump(1,16),...get(0),...get(3),...ltu,...brif(0)]),...hsum(4)]});
// 4 matvec(out,M,x,rows,stride,n): out[i]=dot(M+i*stride,x,n)
fn.push({n:'matvec',p:[I,I,I,I,I,I],r:[],l:[],b:[...loop([...get(0),...get(1),...get(2),...get(5),...call(0),...fst,...bump(0,4),...get(1),...get(4),...add,...set(1),...get(3),...ic(1),...sub,...tee(3),...brif(0)])]});
// 5 back(D,G,W,x,acc1,n1,acc2,n2,rows,stride,xn,eps)
fn.push({n:'back',p:[I,I,I,I,I,I,I,I,I,I,I,F],r:[],l:[F],b:[...loop([...block([...get(0),...fl,...tee(12),...fabs,...get(11),...flt,...brif(0), ...get(1),...get(12),...get(3),...get(10),...call(1), ...get(4),...get(12),...get(2),...get(5),...call(1), ...get(7),...iff([...get(6),...get(12),...get(2),...get(5),...ic(4),...mul,...add,...get(7),...call(1)])]), ...bump(0,4),...get(1),...get(9),...add,...set(1),...get(2),...get(9),...add,...set(2),...get(8),...ic(1),...sub,...tee(8),...brif(0)])]});
const sec=(id,b)=>[id,...u(b.length),...b], str=t=>[...u(t.length),...Buffer.from(t)];
const types=vec(fn.map(f=>[0x60,...u(f.p.length),...f.p,...u(f.r.length),...f.r]));
const code=vec(fn.map(f=>{const L=[...u(f.l.length),...f.l.flatMap(t=>[1,t])],b=[...L,...f.b,0x0b];return[...u(b.length),...b]}));
const bin=[0,0x61,0x73,0x6d,1,0,0,0,...sec(1,types),...sec(2,vec([[...str('e'),...str('m'),2,0,1]])),...sec(3,vec(fn.map((_,i)=>u(i)))),...sec(7,vec(fn.map((f,i)=>[...str(f.n),0,...u(i)]))),...sec(10,code)];
fs.writeFileSync('kern.wasm',Buffer.from(bin)); console.log(bin.length,'bytes, valid:',WebAssembly.validate(Buffer.from(bin)));
