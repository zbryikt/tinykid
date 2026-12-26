#!/usr/bin/env python3
"""把 data/raw.jsonl 清洗、過濾後轉成字元級的訓練資料。

輸出：data/train.bin、data/val.bin（uint16）、data/vocab.json
每段對話編成：<對話>大人說的話<小孩>小孩說的話<大人>…<結束>
繪本原文也另外收進來，編成：<故事>標題\n內容<結束>
"""
import json, random, re, sys
from collections import Counter
import numpy as np

ADULT, CHILD, STORY, END, UNK = "", "", "", "", ""
SPECIALS = [ADULT, CHILD, STORY, END, UNK]
MIN_COUNT = 3  # 出現次數少於這個的字視為罕見字

# gemma 偶爾會冒出簡體字，常見的直接轉回繁體
S2T = dict(zip("们这说过还没时会个来对为样吗请让给东车长门问间见觉学习话听读写发现开关头买卖饭鸡鱼鸟马龙爱欢应该从网电脑钱认识谁难备虽气热园乐书画妈爷边动点着处两实经带帮里么",
               "們這說過還沒時會個來對為樣嗎請讓給東車長門問間見覺學習話聽讀寫發現開關頭買賣飯雞魚鳥馬龍愛歡應該從網電腦錢認識誰難備雖氣熱園樂書畫媽爺邊動點著處兩實經帶幫裡麼"))
LATIN = re.compile(r"[A-Za-z]{2,}")

def fix(t):
    return "".join(S2T.get(c, c) for c in t)

def ok(rec):
    child = [x["t"] for x in rec["turns"] if x["r"] == "小孩"]
    if len(rec["turns"]) < 4 or len(child) < 2:
        return False
    if any(LATIN.search(x["t"]) for x in rec["turns"] if not rec["meta"].get("confusing")):
        return False
    if max(len(t) for t in child) > 120:  # 六歲小孩不會一次講這麼長
        return False
    return True

def main():
    src = sys.argv[1] if len(sys.argv) > 1 else "data/raw.jsonl"
    recs = [json.loads(l) for l in open(src)]
    kept = [r for r in recs if ok(r)]
    print(f"讀入 {len(recs)} 筆，保留 {len(kept)} 筆")

    docs, seen = [], set()
    for r in kept:
        s = "".join((ADULT if x["r"] == "大人" else CHILD) + fix(x["t"]) for x in r["turns"]) + END
        docs.append(s)
        if r["type"] == "book" and r["title"] not in seen:
            seen.add(r["title"])
            docs.append(STORY + fix(r["title"]) + "\n" + "\n".join(fix(p) for p in r["pages"]) + END)

    random.seed(0)
    random.shuffle(docs)
    cnt = Counter("".join(docs))
    chars = sorted(c for c, n in cnt.items() if n >= MIN_COUNT and c not in SPECIALS)
    itos = SPECIALS + chars
    stoi = {c: i for i, c in enumerate(itos)}
    unk = stoi[UNK]

    n_val = max(1, len(docs) // 50)
    for name, part in (("val", docs[:n_val]), ("train", docs[n_val:])):
        ids = np.array([stoi.get(c, unk) for c in "".join(part)], dtype=np.uint16)
        ids.tofile(f"data/{name}.bin")
        print(f"{name}: {len(part)} 段、{len(ids):,} tokens")
    json.dump({"itos": itos}, open("data/vocab.json", "w"), ensure_ascii=False)
    rare = sum(n for c, n in cnt.items() if c not in stoi)
    print(f"詞表 {len(itos)} 個字，罕見字佔 {rare / sum(cnt.values()):.4%}")

if __name__ == "__main__":
    main()
