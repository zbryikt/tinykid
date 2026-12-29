# tinykid：六歲小孩對話機

一個從零訓練的繁體中文小模型，扮演一個六歲的台灣小孩。你扮演大人跟它說話，它會照小孩的口氣回答，也會說故事。
情緒版會記住「喜、怕、氣、難、愛」五種情緒，被罵會怕、被安慰會慢慢好起來。

**線上試玩：** https://zbryikt.github.io/tinykid/

整個模型在瀏覽器裡運算，不連任何伺服器。瀏覽器支援 WebGPU 就用顯示卡算（Mac 上約快 4 倍），不支援就退回純 JavaScript；網址加 `?b=js` 可以強制用 JavaScript。
`bench.html` 會比對兩種算法的結果並各自計時。

## 模型

- 字元級 GPT：8 層、8 頭、512 維，約 2,700 萬參數，詞表約 3,200 字，一次看 512 個字。
- 網頁用的權重：詞表和位置維持 int8，其他矩陣壓成 int4（每 32 個數共用一個 fp16 scale），共約 16 MB。
  val loss 比 int8 版只高約 0.01。
- 訓練資料約 3,000 萬字，全部由本機的 gemma4 生成：日常對話、繪本共讀、帶情緒標記的對話（規格見 `spec/emotion.md`），
  以及「大人講了小孩聽不懂的東西」的對話，讓它聽不懂時直接問，不會假裝懂。
  訓練資料本身沒有放在 repo 裡。

## 自己訓練

需要 Python 3.11、PyTorch（Apple Silicon 用 MPS）、numpy，以及跑 gemma4 的 Ollama。

```sh
python3 gen.py --target-chars 10000000 --workers 8      # 生成一般對話 → data/raw.jsonl
python3 gen_emo.py --count 2000 --out data/emo.jsonl     # 生成情緒對話
python3 gen_ask.py --target-chars 3000000 --out data/ask.jsonl   # 生成「聽不懂就問」對話
cat data/raw.jsonl data/ask.jsonl > data/raw_ask.jsonl
python3 prep.py data/raw_ask.jsonl                       # → data/train.bin、val.bin、vocab.json
python3 prep_emo.py data/emo.jsonl --old-ratio 0 --out data/mix
python3 train.py --size base --name base-mix --data data/mix --epochs 12
python3 export.py --size base-mix --vocab data/mix/vocab.json --out docs --bits 4
```

網頁在 `docs/`，任何靜態伺服器都能跑：`python3 -m http.server --directory docs`。
