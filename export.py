#!/usr/bin/env python3
"""把 out/<size>/best.pt 匯出成網頁用的權重檔和詞表。

用法：python3 export.py [--size small] [--b64] [--bits 4]（size 就是 out/ 底下的資料夾名稱）
矩陣量化成 int8（每列一個 fp32 scale，val loss 與 fp16 相同），一維張量存 fp16。
--bits 4：詞表、位置以外的矩陣改成 int4（每 32 個一組、fp16 scale，兩個數塞一個 byte），val loss 約 +0.01。
輸出：web/model-0.bin…（所有權重依序串接、切成 ≤8MB）、web/model.json（形狀、位元組位移、詞表）
--b64：改輸出 base64 的 model-*.txt，給只收文字檔的 artifact 平台用（大 1/3）
"""
import argparse, base64, glob, json, os
import numpy as np
import torch

PART = 8 * 1024 * 1024

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="small")
    ap.add_argument("--b64", action="store_true")
    ap.add_argument("--vocab", default="data/vocab.json")
    ap.add_argument("--out", default="web", help="輸出資料夾")
    ap.add_argument("--bits", type=int, default=8, choices=[8, 4])
    ap.add_argument("--group", type=int, default=32, help="int4 每幾個數共用一個 scale")
    args = ap.parse_args()
    ck = torch.load(f"out/{args.size}/best.pt", map_location="cpu")
    sd, cfg = ck["model"], ck["cfg"]
    os.makedirs(args.out, exist_ok=True)
    tensors, offset, chunks = {}, 0, []
    def put(a):  # 回傳位元組位移；每段補齊到 4 的倍數，JS 端才能直接開 Float32Array
        nonlocal offset
        at, b = offset, a.tobytes()
        b += bytes(-len(b) % 4)
        chunks.append(b); offset += len(b)
        return at
    for name, t in sd.items():
        if name == "head.weight":  # 和 tok.weight 共用
            continue
        w = t.float().numpy()
        if w.ndim == 2 and args.bits == 4 and not name.startswith(("tok", "pos")):
            g = w.reshape(-1, args.group)
            scale = (np.abs(g).max(1, keepdims=True) / 7).clip(1e-8).astype(np.float16)
            q = (np.clip(np.round(g / scale.astype(np.float32)), -7, 7) + 8).astype(np.uint8).reshape(-1)
            tensors[name] = {"shape": list(w.shape), "dtype": "i4", "group": args.group,
                             "offset": put(q[0::2] | (q[1::2] << 4)), "scale": put(scale)}
        elif w.ndim == 2:
            scale = (np.abs(w).max(1, keepdims=True) / 127).clip(1e-8).astype(np.float32)
            q = np.clip(np.round(w / scale), -127, 127).astype(np.int8)
            tensors[name] = {"shape": list(w.shape), "dtype": "i8", "offset": put(q), "scale": put(scale)}
        else:
            tensors[name] = {"shape": list(w.shape), "dtype": "f16", "offset": put(w.astype(np.float16))}
    for f in glob.glob(f"{args.out}/model-*"):
        os.remove(f)
    raw = b"".join(chunks)
    parts = []
    for i in range(0, len(raw), PART):
        parts.append(f"model-{len(parts)}.{'txt' if args.b64 else 'bin'}")
        part = raw[i:i + PART]
        open(f"{args.out}/{parts[-1]}", "wb").write(base64.b64encode(part) if args.b64 else part)
    itos = json.load(open(args.vocab))["itos"]
    json.dump({"name": args.size, "format": f"q{args.bits}", "cfg": cfg, "parts": parts, "tensors": tensors, "itos": itos, "iter": ck["iter"], "val": ck["val"]},
              open(f"{args.out}/model.json", "w"), ensure_ascii=False)
    print(f"{len(parts)} 個權重檔共 {sum(os.path.getsize(os.path.join(args.out, p)) for p in parts) / 1e6:.1f} MB，{len(tensors)} 個張量，詞表 {len(itos)}")

if __name__ == "__main__":
    main()
