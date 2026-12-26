#!/usr/bin/env python3
"""字元級小型 GPT，在 Apple Silicon (MPS) 上訓練。架構參考 nanoGPT。

用法：python3 train.py --size small --epochs 40
checkpoint 存在 out/<name>/ckpt.pt（name 預設同 size），中斷後加 --resume 接續。
"""
import argparse, json, math, os, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

SIZES = {  # n_layer, n_head, n_embd
    "tiny":  (4, 4, 256),    # ~3M
    "small": (6, 6, 384),    # ~12M
    "base":  (8, 8, 512),    # ~27M
    "large": (12, 8, 640),   # ~60M
}

class Block(nn.Module):
    def __init__(self, d, h, drop):
        super().__init__()
        self.h, self.drop = h, drop
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d, bias=False), nn.GELU(), nn.Linear(4 * d, d, bias=False))
        self.dropout = nn.Dropout(drop)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(C, dim=2)
        q, k, v = (t.view(B, T, self.h, C // self.h).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=self.drop if self.training else 0)
        x = x + self.dropout(self.proj(y.transpose(1, 2).reshape(B, T, C)))
        return x + self.dropout(self.mlp(self.ln2(x)))

class GPT(nn.Module):
    def __init__(self, vocab, block, n_layer, n_head, n_embd, drop=0.1):
        super().__init__()
        self.block = block
        self.tok = nn.Embedding(vocab, n_embd)
        self.pos = nn.Embedding(block, n_embd)
        self.blocks = nn.ModuleList(Block(n_embd, n_head, drop) for _ in range(n_layer))
        self.ln = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab, bias=False)
        self.head.weight = self.tok.weight
        self.apply(self._init)
        for n, p in self.named_parameters():
            if n.endswith("proj.weight") or n.endswith("mlp.2.weight"):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * n_layer))

    def _init(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx, targets=None):
        x = self.tok(idx) + self.pos(torch.arange(idx.shape[1], device=idx.device))
        for b in self.blocks:
            x = b(x)
        logits = self.head(self.ln(x))
        loss = None if targets is None else F.cross_entropy(logits.view(-1, logits.size(-1)).float(), targets.view(-1))
        return logits, loss

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", default="small", choices=SIZES)
    ap.add_argument("--block", type=int, default=512)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--epochs", type=float, default=40)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--name", help="輸出資料夾名稱，預設同 --size")
    ap.add_argument("--data", default="data", help="train.bin、val.bin、vocab.json 所在的資料夾")
    ap.add_argument("--init", help="從這個 best.pt 的權重開始（微調）；詞表變大時 embedding 補上新列")
    args = ap.parse_args()

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.manual_seed(1337)
    train = np.memmap(f"{args.data}/train.bin", dtype=np.uint16, mode="r")
    val = np.memmap(f"{args.data}/val.bin", dtype=np.uint16, mode="r")
    vocab = len(json.load(open(f"{args.data}/vocab.json"))["itos"])
    n_layer, n_head, n_embd = SIZES[args.size]
    cfg = dict(vocab=vocab, block=args.block, n_layer=n_layer, n_head=n_head, n_embd=n_embd)
    model = GPT(**cfg, drop=args.dropout).to(dev)
    if args.init:
        sd = torch.load(args.init, map_location="cpu")["model"]
        old = sd["tok.weight"]
        if len(old) < vocab:  # 新字的 embedding 用舊 embedding 的平均加一點雜訊
            extra = old.mean(0) + 0.02 * torch.randn(vocab - len(old), old.shape[1])
            sd["tok.weight"] = sd["head.weight"] = torch.cat([old, extra])
        model.load_state_dict(sd)
        print(f"從 {args.init} 開始微調", flush=True)
    n_params = sum(p.numel() for p in model.parameters())
    max_iters = int(args.epochs * len(train) / (args.batch * args.block))
    warmup = min(500, max_iters // 20)
    print(f"模型 {args.size}：{n_params / 1e6:.1f}M 參數，詞表 {vocab}；訓練資料 {len(train):,} tokens，"
          f"共 {max_iters} 步（{args.epochs} epochs）", flush=True)

    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0}],
                            lr=args.lr, betas=(0.9, 0.95))
    out = f"out/{args.name or args.size}"
    os.makedirs(out, exist_ok=True)
    it, best = 0, float("inf")
    if args.resume and os.path.exists(f"{out}/ckpt.pt"):
        ck = torch.load(f"{out}/ckpt.pt", map_location=dev)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        it, best = ck["iter"], ck["best"]
        print(f"從第 {it} 步接續", flush=True)

    def batch(data):
        ix = np.random.randint(0, len(data) - args.block - 1, args.batch)
        x = torch.from_numpy(np.stack([data[i:i + args.block] for i in ix]).astype(np.int64))
        y = torch.from_numpy(np.stack([data[i + 1:i + 1 + args.block] for i in ix]).astype(np.int64))
        return x.to(dev), y.to(dev)

    @torch.no_grad()
    def evaluate():
        model.eval()
        losses = []
        for _ in range(40):
            with torch.autocast(dev, dtype=torch.bfloat16):
                losses.append(model(*batch(val))[1].item())
        model.train()
        return sum(losses) / len(losses)

    def lr_at(i):
        if i < warmup:
            return args.lr * (i + 1) / warmup
        r = (i - warmup) / max(1, max_iters - warmup)
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(r, 1))))

    t0 = time.time()
    while it < max_iters:
        for g in opt.param_groups:
            g["lr"] = lr_at(it)
        x, y = batch(train)
        with torch.autocast(dev, dtype=torch.bfloat16):
            _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        it += 1
        if it % 50 == 0:
            dt = (time.time() - t0) / 50; t0 = time.time()
            print(f"step {it}/{max_iters} loss {loss.item():.3f} {dt * 1000:.0f}ms/step "
                  f"剩約 {dt * (max_iters - it) / 60:.0f} 分", flush=True)
        if it % args.eval_every == 0 or it == max_iters:
            vl = evaluate()
            print(f"== step {it} val loss {vl:.3f}", flush=True)
            ck = {"model": model.state_dict(), "opt": opt.state_dict(), "iter": it, "best": min(best, vl), "cfg": cfg}
            torch.save(ck, f"{out}/ckpt.pt")
            if vl < best:
                best = vl
                torch.save({"model": model.state_dict(), "cfg": cfg, "iter": it, "val": vl}, f"{out}/best.pt")

if __name__ == "__main__":
    main()
