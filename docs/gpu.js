// WebGPU 版推論：權重以 int8（每 4 個裝一個 u32）＋每 32 個一個 fp32 scale 放在 GPU，KV cache 也在 GPU。
// 介面和 model.js 的 GPT 一樣，但 step / feed 是 async（每個字要等 GPU 算完、讀回 logits）。
import { GPT, UNK } from "./model.js";

const G = 32;  // scale 分組

function f16(u16) {
  const out = new Float32Array(u16.length);
  for (let i = 0; i < u16.length; i++) {
    const h = u16[i], s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    out[i] = e === 0 ? s * m * 2 ** -24 : e === 31 ? (m ? NaN : s * Infinity) : s * (1 + m / 1024) * 2 ** (e - 15);
  }
  return out;
}

// 矩陣轉成統一格式：int8 值＋每 32 個一個 scale。i4 減 8 後本來就在 int8 範圍；i8 每列 scale 攤到各組。
function quant(meta, buf, name) {
  const t = meta.tensors[name], [r, c] = t.shape, n = r * c;
  const w = new Int8Array(n), s = new Float32Array(n / G);
  if (t.dtype === "i4") {
    const q = new Uint8Array(buf, t.offset, n / 2), sc = f16(new Uint16Array(buf, t.scale, n / t.group));
    for (let i = 0; i < n; i += 2) { const b = q[i >> 1]; w[i] = (b & 15) - 8; w[i + 1] = (b >> 4) - 8; }
    for (let g = 0; g < n / G; g++) s[g] = sc[((g * G) / t.group) | 0];
  } else if (t.dtype === "i8") {
    w.set(new Int8Array(buf, t.offset, n));
    const sc = new Float32Array(buf, t.scale, r);
    for (let g = 0; g < n / G; g++) s[g] = sc[((g * G) / c) | 0];
  } else throw new Error(`${name}：WebGPU 版只支援 q4 / q8 格式`);
  return { w, s };
}

const ERF = /* wgsl */ `
fn erf_(x: f32) -> f32 {  // Abramowitz–Stegun 7.1.26，和 model.js 一樣
  let a = abs(x); let t = 1.0 / (1.0 + 0.3275911 * a);
  let y = 1.0 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-a * a);
  return select(-y, y, x >= 0.0);
}`;

const I8 = /* wgsl */ `
fn i8(w: u32, k: u32) -> f32 { return f32(bitcast<i32>(w << (24u - 8u * k)) >> 24u); }
fn dq(w: u32) -> vec4f { return vec4f(i8(w, 0u), i8(w, 1u), i8(w, 2u), i8(w, 3u)); }`;

// y[r] = Σ W[r,i]·x[i]；mode 0 直接寫、1 加到原值（殘差）、2 寫 GELU 後的值。一個 workgroup 算一列。
const MATVEC = /* wgsl */ `${ERF}${I8}
struct P { nOut: u32, nIn: u32, mode: u32, pad: u32 }
@group(0) @binding(0) var<storage, read> W: array<u32>;
@group(0) @binding(1) var<storage, read> S: array<f32>;
@group(0) @binding(2) var<storage, read> X: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> Y: array<f32>;
@group(0) @binding(4) var<uniform> p: P;
var<workgroup> part: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let r = wg.x + wg.y * 1024u;
  let nw = p.nIn / 4u;
  var s = 0.0;
  if (r < p.nOut) {
    let base = r * nw;
    // 每個執行緒拿 8 個 u32（同一組 scale 的 32 個數），組內先加完再乘 scale
    for (var g = li; g < nw / 8u; g += 64u) {
      var a = 0.0;
      for (var k = 0u; k < 8u; k++) { let j = g * 8u + k; a += dot(dq(W[base + j]), X[j]); }
      s += a * S[(base / 8u) + g];
    }
  }
  part[li] = s;
  workgroupBarrier();
  for (var k = 32u; k > 0u; k >>= 1u) {
    if (li < k) { part[li] += part[li + k]; }
    workgroupBarrier();
  }
  if (li == 0u && r < p.nOut) {
    var v = part[0];
    if (p.mode == 2u) { v = 0.5 * v * (1.0 + erf_(v * 0.70710678)); }
    if (p.mode == 1u) { v += Y[r]; }
    Y[r] = v;
  }
}`;

const STATE = /* wgsl */ `struct St { id: u32, t: u32, pad0: u32, pad1: u32 }`;

// x = tok[id] + pos[t]
const EMBED = /* wgsl */ `${I8}${STATE}
@group(0) @binding(0) var<storage, read> TW: array<u32>;
@group(0) @binding(1) var<storage, read> TS: array<f32>;
@group(0) @binding(2) var<storage, read> PW: array<u32>;
@group(0) @binding(3) var<storage, read> PS: array<f32>;
@group(0) @binding(4) var<storage, read_write> Xo: array<f32>;
@group(0) @binding(5) var<uniform> st: St;
override D: u32;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i >= D) { return; }
  let a = st.id * D + i; let b = st.t * D + i;
  Xo[i] = i8(TW[a / 4u], a % 4u) * TS[a / 32u] + i8(PW[b / 4u], b % 4u) * PS[b / 32u];
}`;

// 單一 workgroup 做 LayerNorm（D 不超過 256×4）
const LN = /* wgsl */ `
@group(0) @binding(0) var<storage, read> X: array<f32>;
@group(0) @binding(1) var<storage, read> Wt: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<f32>;
@group(0) @binding(3) var<storage, read_write> Yo: array<f32>;
override D: u32;
var<workgroup> red: array<f32, 256>;
fn total(li: u32, v: f32) -> f32 {
  red[li] = v;
  workgroupBarrier();
  for (var k = 128u; k > 0u; k >>= 1u) {
    if (li < k) { red[li] += red[li + k]; }
    workgroupBarrier();
  }
  let s = red[0];
  workgroupBarrier();
  return s;
}
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) li: u32) {
  var s = 0.0;
  for (var i = li; i < D; i += 256u) { s += X[i]; }
  let mean = total(li, s) / f32(D);
  var v = 0.0;
  for (var i = li; i < D; i += 256u) { let d = X[i] - mean; v += d * d; }
  let inv = inverseSqrt(total(li, v) / f32(D) + 1e-5);
  for (var i = li; i < D; i += 256u) { Yo[i] = (X[i] - mean) * inv * Wt[i] + B[i]; }
}`;

// 一個 workgroup 一個 head（head 維度 = 64）：先把這個位置的 k、v 寫進 cache，再對 0..t 做 attention
const ATTN = /* wgsl */ `${STATE}
@group(0) @binding(0) var<storage, read> QKV: array<f32>;
@group(0) @binding(1) var<storage, read_write> K: array<f32>;
@group(0) @binding(2) var<storage, read_write> Vc: array<f32>;
@group(0) @binding(3) var<storage, read_write> O: array<f32>;
@group(0) @binding(4) var<uniform> st: St;
override D: u32;
override T: u32;
var<workgroup> sc: array<f32, 1024>;
var<workgroup> red: array<f32, 64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) li: u32) {
  let h = wg.x; let qo = h * 64u; let t = st.t;
  K[t * D + qo + li] = QKV[D + qo + li];
  Vc[t * D + qo + li] = QKV[2u * D + qo + li];
  storageBarrier();
  workgroupBarrier();
  var mx = -3.4e38;
  for (var j = li; j <= t; j += 64u) {
    var s = 0.0;
    for (var i = 0u; i < 64u; i++) { s += QKV[qo + i] * K[j * D + qo + i]; }
    s *= 0.125;
    sc[j] = s; mx = max(mx, s);
  }
  red[li] = mx;
  workgroupBarrier();
  for (var k = 32u; k > 0u; k >>= 1u) {
    if (li < k) { red[li] = max(red[li], red[li + k]); }
    workgroupBarrier();
  }
  let m = red[0];
  workgroupBarrier();
  var sum = 0.0;
  for (var j = li; j <= t; j += 64u) { let e = exp(sc[j] - m); sc[j] = e; sum += e; }
  red[li] = sum;
  workgroupBarrier();
  for (var k = 32u; k > 0u; k >>= 1u) {
    if (li < k) { red[li] += red[li + k]; }
    workgroupBarrier();
  }
  let tot = red[0];
  var a = 0.0;
  for (var j = 0u; j <= t; j++) { a += sc[j] * Vc[j * D + qo + li]; }
  O[qo + li] = a / tot;
}`;

export class GpuGPT {
  static async create(meta, buf) {
    if (!navigator.gpu) throw new Error("這個瀏覽器不支援 WebGPU");
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) throw new Error("找不到 WebGPU adapter");
    const device = await adapter.requestDevice();
    return new GpuGPT(meta, buf, device);
  }

  constructor(meta, buf, device) {
    const c = meta.cfg;
    Object.assign(this, { V: c.vocab, T: c.block, L: c.n_layer, H: c.n_head, D: c.n_embd, device });
    const { D, T, V, L } = this;
    if (D / this.H !== 64 || T > 1024 || D > 1024) throw new Error("WebGPU 版目前只支援 head 維度 64、context ≤ 1024");
    this.itos = meta.itos;
    this.stoi = new Map(meta.itos.map((ch, i) => [ch, i]));
    const S = GPUBufferUsage.STORAGE, CD = GPUBufferUsage.COPY_DST, CS = GPUBufferUsage.COPY_SRC;
    const upload = (arr, usage = S) => {
      const b = device.createBuffer({ size: Math.max(16, arr.byteLength), usage: usage | CD });  // 長度都是 4 的倍數
      device.queue.writeBuffer(b, 0, arr.buffer, arr.byteOffset, arr.byteLength);
      return b;
    };
    const empty = (n, usage = S) => device.createBuffer({ size: n * 4, usage: usage | CD | CS });
    const mat = (name) => { const { w, s } = quant(meta, buf, name); return { w: upload(w), s: upload(s) }; };
    const vec = (name) => upload(f16(new Uint16Array(buf, meta.tensors[name].offset, meta.tensors[name].shape[0])));

    const pipe = (code, constants) => device.createComputePipeline({
      layout: "auto", compute: { module: device.createShaderModule({ code }), entryPoint: "main", constants } });
    const pMat = pipe(MATVEC), pEmb = pipe(EMBED, { D }), pLn = pipe(LN, { D }), pAtt = pipe(ATTN, { D, T });
    const bg = (p, bufs) => device.createBindGroup({ layout: p.getBindGroupLayout(0),
      entries: bufs.map((b, i) => ({ binding: i, resource: { buffer: b } })) });
    const uni = (arr) => upload(new Uint32Array(arr), GPUBufferUsage.UNIFORM);

    this.state = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | CD });
    const x = empty(D), h = empty(D), qkv = empty(3 * D), att = empty(D), f = empty(4 * D);
    this.logits = empty(V);
    this.read = device.createBuffer({ size: V * 4, usage: GPUBufferUsage.MAP_READ | CD });
    const tok = mat("tok.weight"), pos = mat("pos.weight");

    // 一個字要跑的所有 dispatch，事先建好 bind group，之後每個字只換 state
    const ops = [];
    const mv = (m, xin, yout, nOut, nIn, mode) =>
      ops.push([pMat, bg(pMat, [m.w, m.s, xin, yout, uni([nOut, nIn, mode, 0])]), [Math.min(nOut, 1024), Math.ceil(nOut / 1024)]]);
    ops.push([pEmb, bg(pEmb, [tok.w, tok.s, pos.w, pos.s, x, this.state]), [Math.ceil(D / 64), 1]]);
    for (let l = 0; l < L; l++) {
      const p = `blocks.${l}.`;
      const K = empty(T * D), Vc = empty(T * D);
      ops.push([pLn, bg(pLn, [x, vec(p + "ln1.weight"), vec(p + "ln1.bias"), h]), [1, 1]]);
      mv(mat(p + "qkv.weight"), h, qkv, 3 * D, D, 0);
      ops.push([pAtt, bg(pAtt, [qkv, K, Vc, att, this.state]), [this.H, 1]]);
      mv(mat(p + "proj.weight"), att, x, D, D, 1);
      ops.push([pLn, bg(pLn, [x, vec(p + "ln2.weight"), vec(p + "ln2.bias"), h]), [1, 1]]);
      mv(mat(p + "mlp.0.weight"), h, f, 4 * D, D, 2);
      mv(mat(p + "mlp.2.weight"), f, x, D, 4 * D, 1);
    }
    ops.push([pLn, bg(pLn, [x, vec("ln.weight"), vec("ln.bias"), h]), [1, 1]]);
    mv(tok, h, this.logits, V, D, 0);
    this.ops = ops;
    this.out = new Float32Array(V);
    this.reset();
  }

  reset() { this.ids = []; }
  encode(s) { const u = this.stoi.get(UNK); return [...s].map((ch) => this.stoi.get(ch) ?? u); }
  decode(ids) { return ids.map((i) => this.itos[i]).join(""); }
  sample(logits, temp, topK) { return GPT.prototype.sample.call(this, logits, temp, topK); }

  // 送出一個字的計算；want 為 true 時讀回 logits
  async step(id, want = true) {
    if (this.ids.length >= this.T) await this.reprefill();
    const { device } = this;
    device.queue.writeBuffer(this.state, 0, new Uint32Array([id, this.ids.length, 0, 0]));
    const enc = device.createCommandEncoder(), pass = enc.beginComputePass();
    for (const [p, g, [nx, ny]] of this.ops) { pass.setPipeline(p); pass.setBindGroup(0, g); pass.dispatchWorkgroups(nx, ny); }
    pass.end();
    if (want) enc.copyBufferToBuffer(this.logits, 0, this.read, 0, this.V * 4);
    device.queue.submit([enc.finish()]);
    this.ids.push(id);
    if (!want) return null;
    await this.read.mapAsync(GPUMapMode.READ);
    this.out.set(new Float32Array(this.read.getMappedRange()));
    this.read.unmap();
    return this.out;
  }

  async reprefill() {
    const keep = this.ids.slice(-Math.floor(this.T * 3 / 4));
    this.ids = [];
    for (const id of keep) await this.step(id, false);
  }

  async feed(ids) {
    let lg = null;
    for (let i = 0; i < ids.length; i++) lg = await this.step(ids[i], i === ids.length - 1);
    return lg;
  }
  feedAsync(ids) { return this.feed(ids); }
}
