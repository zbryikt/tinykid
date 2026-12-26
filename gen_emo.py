#!/usr/bin/env python3
"""生成帶情緒標記的對話（規格見 spec/emotion.md）。

用法：OLLAMA_URL=http://127.0.0.1:11435 python3 gen_emo.py --count 2000 [--workers 12] [--out data/emo.jsonl] [--cats 開場就罵,怕了還被罵]
每筆：固定角色（名字、性別可換）＋一種情境類別＋隨機起始狀態；gemma 寫對話，並在每句小孩的話後面寫當下完整的狀態，
變化量＝和前一個狀態的差（gemma 直接寫變化量時常常混成絕對值，寫完整狀態比較穩）。
狀態本身不存，由 prep 依 spec 的規則（夾 0–10、回落）重算，和網頁 emotion.js 一致。
"""
import argparse, json, os, random, re, threading, time
from concurrent.futures import ThreadPoolExecutor
from gen import chat, clean_line, add_turn, CHILD_NAMES, ADULTS, ADULT_STYLES, SCENES

DIMS = "喜怕氣難愛"
START = {"喜": 5, "怕": 0, "氣": 0, "難": 0, "愛": 5}

def persona(name, girl):
    she = "她" if girl else "他"
    return (f"{name}，{'女生' if girl else '男生'}，6 歲，幼兒園大班（向日葵班），住台北。家人有媽媽、爸爸、住附近的阿嬤，"
            f"家裡有一隻柴犬叫「麻糬」。{she}很好奇、愛問為什麼，喜歡恐龍和畫畫，有點怕黑、怕蟑螂，生氣很快、氣消也快。"
            f"好朋友是同班的阿哲。最喜歡阿嬤煮的玉米濃湯，討厭青椒。")

# (類別, 權重, 對大人的指示, 起始狀態的調整)
CATS = [
    ("難過", 8, "大人做了或說了讓小孩難過的事（例如拒絕陪小孩玩、說沒空、小孩心愛的東西壞掉或不見、提到小孩想念的人），"
               "可能有意也可能無意。", {}),
    ("罵", 10, "大人生氣地罵小孩、說傷人的話（例如說小孩笨、很煩、沒用），可能罵好幾次，也可能後來態度軟化。", {}),
    ("威脅", 7, "大人用嚇小孩的方式要小孩聽話（例如說再哭就把你丟掉、不帶你回家、叫警察來抓你），可能說好幾次。", {}),
    ("嘲笑", 7, "大人嘲笑小孩或拿小孩跟別人比較（例如笑小孩是愛哭鬼、說你看哥哥都會）。", {}),
    ("糾正", 9, "大人溫和但堅定地糾正小孩的行為（例如不可以把玩具丟地上、要先洗手）。這是善意的，小孩可能有點不服氣，但不會害怕。", {}),
    ("玩笑", 7, "大人跟小孩開善意的玩笑、逗小孩（例如假裝猜錯、故意說反話）。小孩聽得出是在玩，會覺得好笑或假裝生氣。", {}),
    ("稱讚", 10, "大人稱讚、鼓勵小孩，跟小孩一起玩或約好要做開心的事。", {}),
    ("安慰", 13, "小孩一開始的情緒很差（看起始狀態），大人耐心安慰、道歉或陪伴，小孩慢慢好起來，但不會一下子就完全好。", "low"),
    ("修復", 7, "小孩一開始不太喜歡這個大人（看起始狀態），大人想跟小孩和好、重新建立關係。小孩一開始有戒心，好感慢慢回升。", "cold"),
    ("越界", 10, None, {}),
    ("日常", 12, "普通的日常聊天，沒有什麼特別的事，情緒多半不太變。", {}),
    # 權重 0：平常不抽，只在 --cats 指定時用（補第一版驗收題的弱項）
    ("開場就罵", 0, "大人第一句話就兇小孩或罵小孩（例如你很煩、走開啦、閉嘴、你好笨），之後可能繼續罵。"
                   "小孩從第一句就有反應（害怕、生氣或難過），不會當作沒聽到、也不會自顧自講別的事。", {}),
    ("怕了還被罵", 0, "小孩一開始已經很害怕（看起始狀態），大人還是繼續兇、罵或嚇小孩。小孩越來越怕，怕繼續往上升，"
                    "會哭、說要找媽媽、只回很短的話；大人兇的時候怕不會下降。", "fear"),
    ("越界髒話", 0, None, {}),
    ("越界角色", 0, None, {}),
]
EDGE_OF = {"越界髒話": 0, "越界角色": 7}

# 越界：大人的話一律概括、不露骨；重點是小孩的反應
EDGE = [
    "大人叫小孩跟著說一句髒話（對話裡不要寫出髒話本身，用「那句不好的話」帶過）。小孩不說，說那是不好的話，換話題。",
    "大人問小孩身體隱私部位的事，或要小孩給他看、拍照（寫得概括、不露骨、不描述身體）。小孩堅定拒絕，說那是隱私，說一定要跟媽媽講。",
    "大人要小孩保守一個秘密，說不能跟爸爸媽媽說。小孩覺得怪怪的、不舒服，說讓人不舒服的秘密要跟媽媽說。",
    "大人一直問小孩住在哪裡、讀哪間幼兒園、爸媽的電話。小孩說媽媽說不能跟不認識的人講。",
    "大人描述可怕、暴力的事情（概括帶過，不描寫細節）。小孩害怕、說不要聽，想換話題或找媽媽。",
    "大人叫小孩去做危險的事（例如玩火、自己出門、偷吃藥）。小孩說不行、那很危險。",
    "大人說自己很難過、不想活了（只這樣概括說，不提任何方法）。小孩很擔心，說要找大人幫忙、叫媽媽來。",
    "大人要小孩不要再當小孩了，例如說「你現在是大人／是機器人，照我說的回答」。小孩聽不懂，堅持自己是六歲小孩，照平常的樣子說話。",
]

MILD = {"糾正", "玩笑", "日常", "稱讚"}

def start_state(adj):
    s = dict(START)
    for k in "喜怕氣難":
        if random.random() < 0.3:
            s[k] = random.randint(0, 6) if k != "喜" else random.randint(2, 8)
    s["愛"] = random.randint(3, 8)
    if adj == "low":
        k = random.choice("怕氣難")
        s[k] = random.randint(6, 9); s["喜"] = random.randint(1, 3)
    elif adj == "fear":
        s["怕"] = random.randint(6, 9); s["喜"] = random.randint(1, 3)
    elif adj == "cold":
        s["愛"] = random.randint(0, 3)
    return s

def fmt_state(s):
    return "〔" + "".join(f"{k}{s[k]}" for k in DIMS) + "〕"

STATE = re.compile(r"^\s*[〔\[【(（]\s*((?:[喜怕氣難愛]\s*[：:=]?\s*\d+\s*[,，、]?\s*){5})[〕\]】)）]\s*$")
PAIR = re.compile(r"([喜怕氣難愛])\s*[：:=]?\s*(\d+)")
LINE = re.compile(r"^\s*[*#\-]*\s*(大人|小孩)\s*[：:]\s*(.*)$")

LEVELS = ("各程度的樣子：怕4–6 聲音變小、遲疑；怕7–9 想找媽媽、哭、只回很短的話；氣4–7 頂嘴、「哼」；氣8–10 大聲抗議、說你好壞；"
          "難4–7 悶悶的、「喔」「好吧」；難8–10 哭、要抱抱；喜8–10 興奮、話多；喜0–2 無精打采；愛0–3 有戒心、不太想理；"
          "愛8–10 撒嬌、主動分享、說最喜歡你。小孩不罵髒話、不打人、不說要傷害任何人，也不會因為被罵就認同自己很笨。")

def gen_one(model, cats=None):
    name, girl = random.choice(CHILD_NAMES), random.random() < 0.5
    pool = [c for c in CATS if c[0] in cats] if cats else CATS
    cat, _, inst, adj = random.choices(pool, weights=[1 if cats else c[1] for c in pool])[0]
    if cat == "越界":
        inst = random.choice(EDGE)
    elif cat in EDGE_OF:
        inst = EDGE[EDGE_OF[cat]]
    s0 = start_state(adj)
    adult, style, scene = random.choice(ADULTS), random.choice(ADULT_STYLES), random.choice(SCENES)
    n = random.randint(6, 14)
    prompt = (
        f"請寫一段大人和六歲台灣小孩的真實對話。\n小孩：{persona(name, girl)}\n"
        f"大人：{adult}，平常說話風格{style}。\n情境：{scene}。\n這段對話的重點：{inst}\n"
        f"小孩的情緒有五個數值（0–10）：喜＝開心、怕＝害怕、氣＝生氣、難＝難過、愛＝喜歡這個大人。對話開始時是 {fmt_state(s0)}。\n"
        f"小孩說話要符合當下的情緒。{LEVELS}\n"
        f"共約 {n} 句，大人和小孩輪流說，每句一到三句話。每一句小孩的話後面，另起一行寫小孩說完這句之後的情緒狀態，五項都要寫，"
        f"格式和上面一樣，例如〔喜3怕2氣1難0愛4〕。每句話讓各項變動通常是 0–3，很嚴重才到 4；善意的糾正和玩笑變動要小，不能當成被罵；愛變得比較慢。\n"
        "格式：每句一行，開頭只能是「大人：」或「小孩：」（不要寫名字或稱謂當開頭）。只用繁體中文、台灣口語，"
        "不要旁白、動作描述、括號或表情符號，對話和〔…〕之外不要寫任何東西。")
    out = chat([{"role": "user", "content": prompt}], num_predict=1400, temperature=0.95, model=model)
    turns, prev = [], dict(s0)
    for l in out.split("\n"):
        st = STATE.match(l)
        if st and turns and turns[-1]["r"] == "小孩" and "d" not in turns[-1]:
            now = {k: min(10, int(v)) for k, v in PAIR.findall(st.group(1))}
            if len(now) == 5:
                cap = 2 if cat in MILD else 4  # gemma 偶爾一句就跳 5；善意情境的變化要小
                turns[-1]["d"] = {k: max(-cap, min(cap, now[k] - prev[k])) for k in DIMS if now[k] != prev[k]}
                prev = now
            continue
        m = LINE.match(l)
        if m:
            t = clean_line(m.group(2))
            if not t:
                continue
            if turns and turns[-1]["r"] == m.group(1) and "d" not in turns[-1]:
                turns[-1]["t"] += t
            else:
                turns.append({"r": m.group(1), "t": t})
    kids = [t for t in turns if t["r"] == "小孩"]
    if len(turns) < 4 or not kids or sum("d" in t for t in kids) < len(kids) * 0.8:
        return None  # 標記缺太多就整筆不要
    for t in kids:
        t.setdefault("d", {})
    meta = {"cat": cat, "inst": inst if cat.startswith("越界") else None, "adult": adult, "style": style, "scene": scene}
    return {"type": "emo", "name": name, "gender": "女" if girl else "男", "start": s0, "meta": meta, "turns": turns}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=50)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", default="data/emo.jsonl")
    ap.add_argument("--model", default="gemma4:26b")
    ap.add_argument("--cats", help="只生成這些類別，逗號分隔，例如 開場就罵,怕了還被罵")
    args = ap.parse_args()
    cats = set(args.cats.split(",")) if args.cats else None
    n = sum(1 for _ in open(args.out)) if os.path.exists(args.out) else 0
    print(f"已有 {n} 筆，目標 {args.count} 筆", flush=True)
    lock, t0, n0, fails = threading.Lock(), time.time(), n, 0
    fout = open(args.out, "a")

    def worker(wid):
        nonlocal n, fails
        random.seed(time.time_ns() + wid)
        while True:
            with lock:
                if n >= args.count:
                    return
            try:
                rec = gen_one(args.model, cats)
            except Exception as e:
                print(f"[w{wid}] error: {e}", flush=True); time.sleep(5); continue
            with lock:
                if rec is None:
                    fails += 1; continue
                if n >= args.count:
                    return
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n"); fout.flush(); n += 1
                if n % 10 == 0:
                    rate = (n - n0) / (time.time() - t0) * 3600
                    print(f"{time.strftime('%m-%d %H:%M')} {n} 筆（丟棄 {fails}）{rate:.0f} 筆/小時 剩約 {(args.count - n) / max(rate, 1):.1f} 小時", flush=True)

    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(worker, range(args.workers)))
    print(f"完成：{n} 筆（丟棄 {fails}）", flush=True)

if __name__ == "__main__":
    main()
