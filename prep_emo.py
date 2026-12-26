#!/usr/bin/env python3
"""把 data/emo.jsonl（帶情緒標記的對話）和一部分舊資料混成微調用的訓練資料。

用法：python3 prep_emo.py [data/emo.jsonl] [--old-ratio 1.0] [--out data/emo]
輸出：data/emo/train.bin、val.bin、vocab.json。詞表＝舊詞表後面接上新字（〔〕+ 和缺的數字），
所以舊資料的 id 不用重編，模型也只要在 embedding 後面補幾列。
每段編成：〔名柚子女〕<大人>…〔喜5怕0氣0難0愛5〕<小孩>…〔怕+2〕<大人>…<結束>
小孩說話前的狀態依 spec/emotion.md 的規則重算（和 web/emotion.js 一致）：大人每說一句先回落，小孩說完再套變化量。
"""
import argparse, json, os, random
import numpy as np
from prep import ADULT, CHILD, END, UNK, fix

DIMS = [("喜", 5, 1), ("怕", 0, 2), ("氣", 0, 2), ("難", 0, 3), ("愛", None, 0)]  # 維度、回落目標、每幾回合回落一次

def tag(s):
    return "〔" + "".join(f"{k}{s[k]}" for k, _, _ in DIMS) + "〕"

def dtag(d):
    return "〔" + "".join(f"{k}{'+' if d[k] > 0 else '-'}{abs(d[k])}" for k, _, _ in DIMS if d.get(k)) + "〕"

def encode(rec):
    s, turn = dict(rec["start"]), 0
    out = f"〔名{rec['name']}{rec['gender']}〕"
    for x in rec["turns"]:
        if x["r"] == "大人":
            turn += 1
            for k, rest, every in DIMS:
                if rest is not None and turn % every == 0:
                    s[k] += (rest > s[k]) - (rest < s[k])
            out += ADULT + fix(x["t"])
        else:
            d = x.get("d", {})
            out += tag(s) + CHILD + fix(x["t"]) + dtag(d)
            for k in d:
                s[k] = max(0, min(10, s[k] + d[k]))
    return out + END

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", nargs="?", default="data/emo.jsonl")
    ap.add_argument("--old-ratio", type=float, default=1.0, help="舊資料 tokens 是新資料的幾倍（避免忘記原本的說話方式）；0 表示全部舊資料各用一次（從頭混合訓練）")
    ap.add_argument("--out", default="data/emo")
    args = ap.parse_args()
    recs = [json.loads(l) for l in open(args.src)]
    docs = [encode(r) for r in recs]
    itos = json.load(open("data/vocab.json"))["itos"]
    new = sorted({c for d in docs for c in d} & set("〔〕+-0123456789") - set(itos))
    itos = itos + new
    stoi = {c: i for i, c in enumerate(itos)}
    unk = stoi[UNK]
    random.seed(0); random.shuffle(docs)
    n_val = max(1, len(docs) // 20)
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(0)
    for name, part in (("val", docs[:n_val]), ("train", docs[n_val:])):
        ids = [np.array([stoi.get(c, unk) for c in d], dtype=np.uint16) for d in part]
        n_new = sum(len(a) for a in ids)
        old = np.memmap(f"data/{name}.bin", dtype=np.uint16, mode="r")
        want, L = int(n_new * args.old_ratio), 4096  # 舊資料切成 4096 token 的片段隨機抽
        if args.old_ratio == 0:
            chunks = [np.array(old[i:i + L]) for i in range(0, len(old), L)]
        else:
            chunks = [np.array(old[i:i + L]) for i in rng.integers(0, len(old) - L, max(1, want // L))]
        allp = ids + chunks
        rng.shuffle(allp)
        np.concatenate(allp).tofile(f"{args.out}/{name}.bin")
        print(f"{name}: 新 {len(part)} 段 {n_new:,} tokens＋舊 {sum(len(c) for c in chunks):,} tokens")
    json.dump({"itos": itos}, open(f"{args.out}/vocab.json", "w"), ensure_ascii=False)
    print(f"詞表 {len(itos)}（新增 {''.join(new)}）")
    print("範例：", docs[0][:300])

if __name__ == "__main__":
    main()
