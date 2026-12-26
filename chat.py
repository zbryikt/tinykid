#!/usr/bin/env python3
"""跟訓練好的小孩模型對話。你扮演大人，模型扮演小孩。

用法：python3 chat.py [--size small] [--temp 0.8]
輸入 /new 重新開始一段對話，/story 讓它說一個故事，Ctrl-D 離開。
"""
import argparse, json
import torch
from train import GPT
from prep import ADULT, CHILD, STORY, END, UNK

@torch.no_grad()
def generate(model, ids, stops, max_new, temp, top_k, dev):
    out = []
    for _ in range(max_new):
        x = torch.tensor([ids[-model.block:]], device=dev)
        logits = model(x)[0][0, -1] / temp
        v, _ = torch.topk(logits, top_k)
        logits[logits < v[-1]] = -float("inf")
        nxt = torch.multinomial(torch.softmax(logits, -1), 1).item()
        if nxt in stops:
            break
        ids.append(nxt); out.append(nxt)
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="small")
    ap.add_argument("--temp", type=float, default=0.8)
    ap.add_argument("--top-k", type=int, default=40)
    args = ap.parse_args()
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    itos = json.load(open("data/vocab.json"))["itos"]
    stoi = {c: i for i, c in enumerate(itos)}
    ck = torch.load(f"out/{args.size}/best.pt", map_location=dev)
    model = GPT(**ck["cfg"]).to(dev).eval()
    model.load_state_dict(ck["model"])
    enc = lambda s: [stoi.get(c, stoi[UNK]) for c in s]
    dec = lambda ids: "".join(itos[i] for i in ids)
    stops = {stoi[ADULT], stoi[END], stoi[STORY]}
    print(f"載入 out/{args.size}/best.pt（step {ck['iter']}, val loss {ck['val']:.3f}）。你是大人，請說話：")
    ids = []
    while True:
        try:
            s = input("大人> ").strip()
        except EOFError:
            break
        if s == "/new":
            ids = []; print("（重新開始）"); continue
        if s == "/story":
            print("故事>", dec(generate(model, enc(STORY), {stoi[END]}, 600, args.temp, args.top_k, dev)))
            continue
        ids += enc(ADULT + s + CHILD)
        print("小孩>", dec(generate(model, ids, stops, 200, args.temp, args.top_k, dev)))

if __name__ == "__main__":
    main()
