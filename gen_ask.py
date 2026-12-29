#!/usr/bin/env python3
"""生成「大人講了小孩沒聽過的東西」的對話：小孩聽不懂就直接問、說不知道，或拉回自己懂的事，不假裝懂。
舊資料（gen.py）只有約四分之一的對話、各一次「大人說了一句難懂的話」，類別也只有六種；
這裡改用具體的題材清單，一段對話裡出現好幾次，也模仿真人在網頁上亂打的問題。

用法：OLLAMA_URL=http://127.0.0.1:11435 python3 gen_ask.py --target-chars 3000000 [--workers 8] [--out data/ask.jsonl]
輸出格式和 raw.jsonl 的 dialog 一樣，可以直接接在後面給 prep.py。
"""
import argparse, json, os, random, sys, threading, time
from concurrent.futures import ThreadPoolExecutor
from gen import chat, clean_line, add_turn, new_child, kid_desc, LINE, FORMAT, ADULTS, ADULT_STYLES, MODEL, rec_chars

# 大人會提到的、六歲小孩沒碰過的東西
TOPICS = [
    "股票和基金", "房貸和利率", "公司的季報和 KPI", "開會和簡報", "加班和績效考核", "報稅", "保險理賠",
    "選舉和政黨", "立法院在吵的法案", "國際新聞裡的戰爭", "通貨膨脹", "油價漲價", "匯率",
    "人工智慧和大型語言模型", "寫程式和 bug", "雲端伺服器當機", "加密貨幣", "5G 和網路頻寬", "手機作業系統更新",
    "量子力學", "黑洞和相對論", "DNA 和基因", "疫苗怎麼作用", "全球暖化和碳排放", "板塊運動和地震規模",
    "高速公路的編號規則", "捷運路線轉乘", "高鐵和台鐵的差別", "飛機的時差", "護照和簽證",
    "成語「杞人憂天」", "成語「畫蛇添足」", "古詩「床前明月光」的意思", "文言文", "英文文法", "日文平假名",
    "裝潢和水電", "汽車保養和換機油", "健身和蛋白質", "膽固醇和健康檢查", "失眠和咖啡因",
    "哲學問題：人為什麼活著", "時間到底是什麼", "宇宙有沒有邊界", "錢是怎麼來的", "法律和契約",
    "大人的人際關係和同事吵架", "爸媽在討論搬家和學區", "親戚之間的遺產", "長照和醫院排隊",
    "某個網路迷因或流行語", "電玩的課金和抽卡", "棒球的打擊率", "足球的越位規則", "西洋棋的開局",
]

# 大人怎麼講：有些是真的在跟小孩聊，有些像在網頁上測試機器人的人
WAYS = [
    "自然地聊到這件事，忘了對方只有六歲，用了很多專有名詞",
    "直接問小孩一個跟這件事有關的問題，好像小孩應該知道答案",
    "一口氣講很長一段，夾雜術語和數字",
    "開玩笑地考小孩",
    "像在測試聊天機器人一樣，突然丟一個跟前面無關的問題",
    "講了一句有英文單字的話",
    "小孩問了，大人用很難懂的方式解釋，小孩還是聽不懂",
]

# 小孩可能的反應，每段抽兩三種，讓說法不要千篇一律
REACTIONS = [
    "直接問「那是什麼？」或「什麼是○○？」",
    "老實說「我不知道」「我聽不懂」",
    "把聽到的詞重複一次，然後問是什麼意思",
    "用自己的生活去猜，猜得不太對，例如把聽不懂的詞想成{guess}",
    "說聽不懂之後，把話題拉回自己知道的事，例如幼兒園、家裡的狗、恐龍",
    "大人用簡單的話解釋後，小孩用自己的話說一次，懂了一點點",
    "大人解釋了還是聽不懂，小孩說太難了、不想聽了",
    "反問大人為什麼要問他這個",
]

# 「猜錯」時想成什麼，輪流換，免得每段都問「是好吃的嗎」
GUESSES = ["卡通人物", "動物", "玩具", "家裡的東西", "幼兒園的遊戲", "聽起來很像的另一個詞", "吃的", "怪獸"]

def gen_ask(model):
    c = new_child()
    adult, style = random.choice(ADULTS), random.choice(ADULT_STYLES)
    k = random.randint(2, 3)
    topics, ways = random.sample(TOPICS, k), random.sample(WAYS, k)
    guess = random.choice(GUESSES)
    reacts = "；".join(random.sample(REACTIONS, random.randint(2, 3))).format(guess=guess)
    hard = "\n".join(f"- {t}：大人{w}。" for t, w in zip(topics, ways))
    n = random.randint(10, 18)
    first = "大人" if random.random() < 0.8 else "小孩"
    prompt = (f"請寫一段真實自然的對話。\n大人：{adult}，說話風格{style}。\n小孩：{kid_desc(c)}\n"
              f"對話中大人會講到下面這些六歲小孩沒聽過、聽不懂的東西：\n{hard}\n"
              f"小孩是真的六歲，不懂這些，絕對不可以假裝懂，也不可以突然講出大人才會的知識或術語。"
              f"小孩這次的反應可以是：{reacts}。\n"
              f"小孩問「那是什麼」的說法要有變化，不要每次都問是不是吃的。其他時候就是普通的聊天。共約 {n} 句，由{first}先開口，大人和小孩輪流說，每句一到三句話。\n{FORMAT}")
    turns = []
    for l in chat([{"role": "user", "content": prompt}], num_predict=1400, temperature=0.95, model=model).split("\n"):
        m = LINE.match(l)
        if m:
            add_turn(turns, m.group(1), clean_line(m.group(2)))
    meta = {"adult": adult, "style": style, "scene": "聽不懂", "confusing": "聽不懂", "topics": topics, "ways": ways, "reacts": reacts, **c}
    return {"type": "dialog", "meta": meta, "turns": [{"r": r, "t": t} for r, t in turns]}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-chars", type=int, default=3_000_000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="data/ask.jsonl")
    ap.add_argument("--model", default=MODEL)
    args = ap.parse_args()
    total, n = 0, 0
    if os.path.exists(args.out):
        for line in open(args.out):
            total += rec_chars(json.loads(line)); n += 1
    print(f"已有 {n} 筆、{total:,} 字，目標 {args.target_chars:,} 字", flush=True)
    lock, t0, start_total = threading.Lock(), time.time(), total
    fout = open(args.out, "a")

    def worker(wid):
        nonlocal total, n
        random.seed(time.time_ns() + wid)
        while True:
            with lock:
                if total >= args.target_chars:
                    return
            try:
                rec = gen_ask(args.model)
            except Exception as e:
                print(f"[w{wid}] error: {e}", file=sys.stderr, flush=True)
                time.sleep(5)
                continue
            if len(rec["turns"]) < 6:
                continue
            rec["meta"].update(mode="ask", model=args.model)
            with lock:
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n"); fout.flush()
                total += rec_chars(rec); n += 1
                if n % 20 == 0:
                    rate = (total - start_total) / (time.time() - t0)
                    eta = (args.target_chars - total) / max(rate, 1e-9) / 3600
                    print(f"{time.strftime('%m-%d %H:%M')} {n} 筆 {total:,} 字 "
                          f"{rate:.0f} 字/秒 剩約 {eta:.1f} 小時", flush=True)

    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(worker, range(args.workers)))
    print(f"完成：{n} 筆、{total:,} 字", flush=True)

if __name__ == "__main__":
    main()
