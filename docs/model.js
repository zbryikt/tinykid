// 手寫的 GPT 推論（含 KV cache），對應 train.py 的架構。瀏覽器和 node 都能用。
export const ADULT = "", CHILD = "", STORY = "", END = "", UNK = "";

function f16ToF32(u16) {
  const out = new Float32Array(u16.length);
  for (let i = 0; i < u16.length; i++) {
    const h = u16[i], s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    out[i] = e === 0 ? s * m * 2 ** -24 : e === 31 ? (m ? NaN : s * Infinity) : s * (1 + m / 1024) * 2 ** (e - 15);
  }
  return out;
}

// y[o] = sum_i W[o, i] * x[i]，W 為 (out, in) row-major
// 4 路分開累加，減少相依、JS 裡約快 1.35 倍（nIn 都是 4 的倍數）
function matvec(W, x, nOut, nIn, y) {
  for (let o = 0; o < nOut; o++) {
    let s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    const r = o * nIn;
    for (let i = 0; i < nIn; i += 4) {
      s0 += W[r + i] * x[i]; s1 += W[r + i + 1] * x[i + 1]; s2 += W[r + i + 2] * x[i + 2]; s3 += W[r + i + 3] * x[i + 3];
    }
    y[o] = (s0 + s1) + (s2 + s3);
  }
  return y;
}

function layerNorm(x, w, b, y) {
  const n = x.length;
  let mean = 0, v = 0;
  for (let i = 0; i < n; i++) mean += x[i];
  mean /= n;
  for (let i = 0; i < n; i++) v += (x[i] - mean) ** 2;
  const inv = 1 / Math.sqrt(v / n + 1e-5);
  for (let i = 0; i < n; i++) y[i] = (x[i] - mean) * inv * w[i] + b[i];
  return y;
}

// erf 近似（Abramowitz–Stegun 7.1.26，誤差 < 1.5e-7），對應 PyTorch 的精確 GELU
function erf(x) {
  const s = x < 0 ? -1 : 1, a = Math.abs(x), t = 1 / (1 + 0.3275911 * a);
  return s * (1 - ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-a * a));
}

export class GPT {
  constructor(meta, buf) {
    let get;
    if (meta.format === "q8" || meta.format === "q4") {  // 矩陣是 int8 + 每列 fp32 scale（或 int4，見下），一維張量是 fp16；載入時還原成 fp32
      get = (name) => {
        const t = meta.tensors[name], n = t.shape.reduce((a, b) => a * b, 1);
        if (t.dtype === "f16") return f16ToF32(new Uint16Array(buf, t.offset, n));
        if (t.dtype === "i4") {  // 兩個數一個 byte（低 4 位元在前），存成 0–15，減 8 後乘上該組的 fp16 scale
          const q = new Uint8Array(buf, t.offset, n / 2), s = f16ToF32(new Uint16Array(buf, t.scale, n / t.group)), out = new Float32Array(n);
          for (let i = 0; i < n; i += 2) {
            const b = q[i >> 1], sc = s[(i / t.group) | 0];
            out[i] = ((b & 15) - 8) * sc; out[i + 1] = ((b >> 4) - 8) * sc;
          }
          return out;
        }
        const q = new Int8Array(buf, t.offset, n), s = new Float32Array(buf, t.scale, t.shape[0]), out = new Float32Array(n), c = t.shape[1];
        for (let r = 0; r < t.shape[0]; r++) for (let i = r * c, e = i + c; i < e; i++) out[i] = q[i] * s[r];
        return out;
      };
    } else {  // 舊格式：全部 fp16 串接，offset 以元素計
      const all = f16ToF32(new Uint16Array(buf));
      get = (name) => {
        const t = meta.tensors[name], n = t.shape.reduce((a, b) => a * b, 1);
        return all.subarray(t.offset, t.offset + n);
      };
    }
    const c = meta.cfg;
    Object.assign(this, { V: c.vocab, T: c.block, L: c.n_layer, H: c.n_head, D: c.n_embd });
    this.tok = get("tok.weight"); this.pos = get("pos.weight");
    this.lnw = get("ln.weight"); this.lnb = get("ln.bias");
    this.blocks = [];
    for (let l = 0; l < this.L; l++) {
      const p = `blocks.${l}.`;
      this.blocks.push({
        ln1w: get(p + "ln1.weight"), ln1b: get(p + "ln1.bias"), ln2w: get(p + "ln2.weight"), ln2b: get(p + "ln2.bias"),
        qkv: get(p + "qkv.weight"), proj: get(p + "proj.weight"), fc: get(p + "mlp.0.weight"), out: get(p + "mlp.2.weight"),
      });
    }
    this.itos = meta.itos;
    this.stoi = new Map(meta.itos.map((ch, i) => [ch, i]));
    const D = this.D;
    this.kc = this.blocks.map(() => new Float32Array(this.T * D));
    this.vc = this.blocks.map(() => new Float32Array(this.T * D));
    this.buf = { x: new Float32Array(D), h: new Float32Array(D), qkv: new Float32Array(3 * D), att: new Float32Array(D),
      o: new Float32Array(D), f: new Float32Array(4 * D), sc: new Float32Array(this.T), logits: new Float32Array(this.V) };
    this.reset();
  }

  reset() { this.ids = []; }  // ids 為目前 KV cache 裡的 token

  encode(s) { const u = this.stoi.get(UNK); return [...s].map((ch) => this.stoi.get(ch) ?? u); }
  decode(ids) { return ids.map((i) => this.itos[i]).join(""); }

  // 餵一個 token，更新 KV cache，回傳下一個 token 的 logits
  step(id) {
    if (this.ids.length >= this.T) this.reprefill();
    const { D, H, V } = this, hd = D / H, t = this.ids.length, b = this.buf, x = b.x;
    for (let i = 0; i < D; i++) x[i] = this.tok[id * D + i] + this.pos[t * D + i];
    this.blocks.forEach((blk, l) => {
      layerNorm(x, blk.ln1w, blk.ln1b, b.h);
      matvec(blk.qkv, b.h, 3 * D, D, b.qkv);
      const K = this.kc[l], Vc = this.vc[l];
      K.set(b.qkv.subarray(D, 2 * D), t * D);
      Vc.set(b.qkv.subarray(2 * D), t * D);
      const scale = 1 / Math.sqrt(hd);
      for (let h = 0; h < H; h++) {
        const qo = h * hd;
        let mx = -Infinity;
        for (let j = 0; j <= t; j++) {
          let s = 0;
          for (let i = 0; i < hd; i++) s += b.qkv[qo + i] * K[j * D + qo + i];
          b.sc[j] = s * scale;
          if (b.sc[j] > mx) mx = b.sc[j];
        }
        let sum = 0;
        for (let j = 0; j <= t; j++) { b.sc[j] = Math.exp(b.sc[j] - mx); sum += b.sc[j]; }
        for (let i = 0; i < hd; i++) b.att[qo + i] = 0;
        for (let j = 0; j <= t; j++) {
          const w = b.sc[j] / sum;
          for (let i = 0; i < hd; i++) b.att[qo + i] += w * Vc[j * D + qo + i];
        }
      }
      matvec(blk.proj, b.att, D, D, b.o);
      for (let i = 0; i < D; i++) x[i] += b.o[i];
      layerNorm(x, blk.ln2w, blk.ln2b, b.h);
      matvec(blk.fc, b.h, 4 * D, D, b.f);
      for (let i = 0; i < 4 * D; i++) b.f[i] = 0.5 * b.f[i] * (1 + erf(b.f[i] / Math.SQRT2));
      matvec(blk.out, b.f, D, 4 * D, b.o);
      for (let i = 0; i < D; i++) x[i] += b.o[i];
    });
    this.ids.push(id);
    layerNorm(x, this.lnw, this.lnb, b.h);
    return matvec(this.tok, b.h, V, D, b.logits);
  }

  // 超過 context 時只留後面四分之三重算（位置編碼是絕對位置，不能只平移 cache）
  reprefill() {
    const keep = this.ids.slice(-Math.floor(this.T * 3 / 4));
    this.ids = [];
    for (const id of keep) this.step(id);
  }

  feed(ids) { let lg; for (const id of ids) lg = this.step(id); return lg; }

  // 同 feed，但每 every 個字讓出一次主執行緒，長一點的輸入不會把整個頁面卡住
  async feedAsync(ids, every = 4) {
    let lg;
    for (let i = 0; i < ids.length; i++) {
      lg = this.step(ids[i]);
      if (i % every === every - 1) await new Promise((r) => setTimeout(r));
    }
    return lg;
  }


  sample(logits, temp = 0.8, topK = 40) {
    const idx = Array.from(logits.keys()).sort((a, b) => logits[b] - logits[a]).slice(0, topK);
    const mx = logits[idx[0]], p = idx.map((i) => Math.exp((logits[i] - mx) / temp));
    let r = Math.random() * p.reduce((a, b) => a + b, 0);
    for (let k = 0; k < idx.length; k++) if ((r -= p[k]) <= 0) return idx[k];
    return idx[idx.length - 1];
  }
}
