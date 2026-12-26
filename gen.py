#!/usr/bin/env python3
"""用本地 Ollama 的 gemma4 自我對答，生成「大人 ↔ 六歲小孩」的繁體中文對話資料。

兩種資料：
  dialog  日常對話，大人和小孩各由一個 gemma 扮演
  book    繪本共讀：先寫一篇繪本，再由大人唸給小孩聽、邊唸邊聊

兩種生成方式（--mode）：
  script    一次請求寫完整段（預設）。長段生成在 Mac 上開並行才有效，比 selfplay 快 5–14 倍
  selfplay  大人和小孩各由一個 gemma 扮演、一句一句輪流生成，較慢但反應較難預測

用法：python3 gen.py --target-chars 10000000 --workers 8 [--models gemma4:26b=4,gemma4:31b-mlx=1]
輸出會 append 到 data/raw.jsonl，中斷後重跑會從目前字數接續。
"""
import argparse, json, os, random, re, sys, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

OLLAMA = os.environ.get("OLLAMA_URL", "http://localhost:11434")
MODEL = os.environ.get("GEN_MODEL", "gemma4:31b")

# ---------------------------------------------------------------- 種子

CHILD_NAMES = ["小安", "小宇", "萱萱", "阿哲", "米米", "小恩", "晴晴", "豆豆", "樂樂", "小翔",
               "妞妞", "阿凱", "安安", "小葳", "皮皮", "柚子", "小芸", "阿寶", "可可", "小傑",
               "糖糖", "小禾", "圓圓", "阿諾", "小蘋", "睿睿", "朵朵", "小澄"]
CHILD_TRAITS = ["活潑好動、話很多", "有點害羞、說話小聲", "好奇心很強、很愛問為什麼", "容易生氣但很快就好",
                "很愛想像、常常編故事", "愛撒嬌", "很有主見、常常說不要", "愛搞笑、喜歡講自己覺得好笑的笑話",
                "很細心、會注意到小東西", "膽子小、怕黑也怕蟲", "很喜歡動物", "很愛比賽、不喜歡輸",
                "很貼心、會關心別人", "有點固執", "很喜歡恐龍和車子", "很喜歡公主和畫畫"]
CHILD_MOODS = ["很開心", "有點累", "剛剛哭過", "很興奮", "有點無聊", "肚子餓", "在生悶氣",
               "有點緊張", "很想睡", "心情普通", "有點難過", "很得意"]
ADULTS = ["媽媽", "爸爸", "阿嬤", "阿公", "幼兒園老師", "舅舅", "阿姨", "鄰居奶奶", "讀國中的哥哥",
          "讀高中的姊姊", "保母", "小兒科醫生", "圖書館阿姨", "外婆", "叔叔", "才藝班老師"]
ADULT_STYLES = ["很有耐心、說話溫柔", "有點忙、回答比較簡短", "愛開玩笑", "喜歡問問題引導小孩思考",
                "有點嚴格但很關心小孩", "很會稱讚", "講話很直接", "容易分心、會突然換話題",
                "說話很慢、很溫和", "喜歡講自己小時候的事"]
SCENES = ["早上起床準備去幼兒園", "放學回家的路上", "吃晚餐的時候", "睡覺前", "洗澡的時候", "在公園玩",
          "去超市買東西", "在診所看病要打針", "過年回阿嬤家", "下雨天待在家", "去動物園", "在車上塞車",
          "搭捷運", "在海邊玩沙", "參加朋友的生日派對", "在畫畫", "要收玩具的時候", "跟好朋友吵架之後",
          "養的金魚死掉了", "家裡剛生了小寶寶", "掉了第一顆牙", "去看牙醫", "逛夜市", "颱風天不用上學",
          "去圖書館", "在學騎腳踏車", "在廚房幫忙做菜", "整理書包", "看完卡通之後", "去爬山",
          "中秋節烤肉", "在商場跟大人走散後剛找到", "不小心打翻牛奶", "做了惡夢醒來", "在拼拼圖",
          "種的綠豆發芽了", "去上游泳課", "剛搬新家", "第一次自己去便利商店買東西", "家裡的小狗生病了",
          "在等公車", "在玩積木", "看到天上的彩虹", "聖誕節前", "在曬衣服", "在院子看到一隻蝸牛",
          "要去打預防針前", "幼兒園的運動會", "跟弟弟搶玩具之後", "睡午覺起來"]
CONFUSING = ["用一個成語", "提到大人工作上的事", "提到新聞裡的事", "用一個很難的詞",
             "講一個需要很多知識才懂的道理", "用一句英文"]

PROTAGONISTS = ["一隻怕黑的小貓頭鷹", "一隻想飛的小企鵝", "一顆滾來滾去的小橘子", "一個很愛問問題的小女孩",
                "一台舊舊的小公車", "一隻迷路的小螞蟻", "一隻不愛洗澡的小豬", "一朵不敢開花的小花",
                "一隻牙齒很痛的小鱷魚", "一隻想交朋友的大熊", "一隻很害羞的小怪獸", "一片想去旅行的小雲",
                "一隻跑得很慢的小烏龜", "一個不想睡覺的小男孩", "一隻弄丟帽子的兔子", "一隻愛唱歌的青蛙",
                "一隻尾巴很短的小狐狸", "一顆想變成星星的石頭", "一隻很貪吃的小老鼠", "一個想長高的小男孩",
                "一隻不會游泳的小鴨", "一棵孤單的大樹", "一隻愛吹牛的獅子", "一隻剛搬家的小刺蝟",
                "一雙會說話的鞋子", "一隻怕水的小貓", "一頭鼻子很短的小象", "一個要當姊姊的小女孩"]
THEMES = ["分享", "勇敢", "交朋友", "說對不起", "等待", "失去心愛的東西", "嫉妒", "幫助別人", "誠實",
          "害怕改變", "耐心", "接納跟自己不一樣的人", "失敗了再試一次", "說謝謝", "好奇", "生氣的時候怎麼辦",
          "家人的愛", "不要以貌取人", "自己的事自己做", "珍惜食物"]

# ---------------------------------------------------------------- Ollama

GEN_API = os.environ.get("GEN_API", "ollama")  # openai：打 mlx_lm.server 這類 /v1/chat/completions

def chat(messages, num_predict=160, temperature=0.9, model=None):
    if GEN_API == "openai":
        body = {"model": os.environ.get("OPENAI_MODEL", "default_model"), "messages": messages,
                "max_tokens": num_predict, "temperature": temperature, "top_p": 0.95,
                "chat_template_kwargs": {"enable_thinking": False}}
        req = urllib.request.Request(OLLAMA + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=900) as r:
            return json.load(r)["choices"][0]["message"]["content"]
    body = {"model": model or MODEL, "messages": messages, "stream": False, "think": False, "keep_alive": "30m",
            "options": {"num_predict": num_predict, "temperature": temperature, "top_p": 0.95}}
    req = urllib.request.Request(OLLAMA + "/api/chat", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.load(r)["message"]["content"]

# ---------------------------------------------------------------- 清洗單一句

EMOJI = re.compile("[\U0001F000-\U0001FAFF☀-➿️‍]")
STAGE = re.compile(r"（[^）]*）|\([^)]*\)|\*[^*]*\*|\[[^\]]*\]|【[^】]*】")
PREFIX = re.compile(r"^[一-鿿]{1,6}[：:]\s*")

def clean(text):
    lines = [l.strip() for l in text.strip().split("\n") if l.strip()]
    if not lines:
        return ""
    # 模型偶爾會自己接著寫對方的台詞，遇到「名字：」開頭的新行就截斷
    keep = [PREFIX.sub("", lines[0])]
    for l in lines[1:]:
        if PREFIX.match(l):
            break
        keep.append(l)
    t = "".join(keep)
    t = STAGE.sub("", EMOJI.sub("", t))
    t = re.sub(r"\s+", " ", t).strip()
    if t.startswith("「") and t.endswith("」"):
        t = t[1:-1].strip()
    return t.strip("\"'")

# ---------------------------------------------------------------- 角色設定

RULES = """規則：
- 只用繁體中文、台灣口語。
- 每次只說一到三句話，像真的在對話。
- 只輸出你說的話本身，不要加名字、引號、括號、動作描述或表情符號。"""

def child_system(c, adult, situation):
    return f"""你在扮演一個六歲的台灣小孩，名字叫{c['name']}，是{c['gender']}。個性：{c['trait']}。現在的心情：{c['mood']}。
你正在跟{adult}說話。{situation}
六歲小孩的特點：
- 說話簡短、口語，常用「然後」「因為」「喔」「耶」「啦」「欸」，句子有時候不太完整。
- 懂生活常識（家人、朋友、動物、食物、顏色、一百以內的數字、季節、天氣、簡單的情緒），聽得懂繪本故事。
- 不懂太難的知識。遇到聽不懂的詞或事情，要直接問「那是什麼？」或說「我不知道」，不可以假裝懂。
- 有自己的想法、喜好和情緒，會反問大人，偶爾會離題。
{RULES}"""

def new_child():
    return {"name": random.choice(CHILD_NAMES), "gender": random.choice(["男生", "女生"]),
            "trait": random.choice(CHILD_TRAITS), "mood": random.choice(CHILD_MOODS)}

def turn(sys_prompt, history, me, kick):
    """以 me 的角度呼叫模型。history: [(role, text)]，me 說過的是 assistant，對方的是 user。"""
    msgs = [{"role": "system", "content": sys_prompt}]
    if not history or history[0][0] == me:
        msgs.append({"role": "user", "content": kick})
    for r, t in history:
        msgs.append({"role": "assistant" if r == me else "user", "content": t})
    return clean(chat(msgs))

# ---------------------------------------------------------------- 日常對話

def gen_dialog():
    c = new_child()
    adult, style, scene = random.choice(ADULTS), random.choice(ADULT_STYLES), random.choice(SCENES)
    confusing = random.choice(CONFUSING) if random.random() < 0.25 else None
    extra = f"\n- 對話中途的某一次，請自然地{confusing}，說一句六歲小孩不太可能聽懂的話。" if confusing else ""
    a_sys = (f"你在扮演{adult}，正在跟一個六歲的台灣小孩{c['name']}說話。情境：{scene}。"
             f"你的說話風格：{style}。\n{RULES}{extra}")
    k_sys = child_system(c, adult, f"情境：{scene}。")
    n = random.randint(6, 14)
    history = []
    who = "大人" if random.random() < 0.75 else "小孩"
    for _ in range(n):
        if who == "大人":
            t = turn(a_sys, history, "大人", "（請開始跟小孩說話）")
        else:
            t = turn(k_sys, history, "小孩", "（請先開口跟大人說話）")
        if not t:
            break
        history.append((who, t))
        who = "小孩" if who == "大人" else "大人"
    meta = {"adult": adult, "style": style, "scene": scene, "confusing": confusing, **c}
    return {"type": "dialog", "meta": meta, "turns": [{"r": r, "t": t} for r, t in history]}

# ---------------------------------------------------------------- 繪本共讀

def gen_story(hero, theme, pages, model=None):
    prompt = (f"請寫一篇給六歲小孩看的繪本故事。主角：{hero}。主題：{theme}。\n"
              f"要求：繁體中文；共 {pages} 頁，每頁兩到四句話；用簡單的詞；故事要有開頭、遇到的問題、怎麼解決和結尾。\n"
              f"格式：第一行寫「標題：…」，接著每一頁一段，頁與頁之間用單獨一行「---」分隔。"
              f"不要寫頁碼、插圖說明或任何其他說明。")
    raw = chat([{"role": "user", "content": prompt}], num_predict=1200, temperature=0.95, model=model)
    raw = EMOJI.sub("", raw)
    m = re.search(r"標題[：:]\s*(.+)", raw)
    title = m.group(1).strip().strip("《》「」*# ") if m else ""
    body = raw[m.end():] if m else raw
    ps = [re.sub(r"\s+", "", STAGE.sub("", p)).strip("*#") for p in re.split(r"\n\s*-{3,}\s*\n", body)]
    ps = [p for p in ps if len(p) >= 8]
    return title, ps

def gen_book():
    hero, theme = random.choice(PROTAGONISTS), random.choice(THEMES)
    title, pages = gen_story(hero, theme, random.randint(5, 9))
    if not title or len(pages) < 4:
        return None
    c = new_child()
    adult, style = random.choice(ADULTS[:9] + ["圖書館阿姨"]), random.choice(ADULT_STYLES)
    story = "\n".join(pages)
    a_sys = (f"你在扮演{adult}，正在唸一本繪本《{title}》給六歲的台灣小孩{c['name']}聽。你的說話風格：{style}。\n"
             f"繪本全文：\n{story}\n"
             f"唸的過程中你會跟小孩聊故事：回應小孩的話、問他故事裡發生了什麼、角色為什麼這樣做、他覺得接下來會怎樣、"
             f"或是跟他自己的生活連結。\n{RULES}")
    k_sys = child_system(c, adult, f"{adult}正在唸繪本《{title}》給你聽。你邊聽邊會有反應、問問題，也會回答大人的問題。")
    history = [("大人", f"我們來看這本書，書名叫做《{title}》。" + pages[0])]
    i = 1
    while True:
        # 小孩對剛唸的內容可能有反應，也可能沒有（大人就直接接著唸）
        if random.random() < 0.65:
            t = turn(k_sys, history, "小孩", "")
            if not t:
                break
            history.append(("小孩", t))
            if random.random() < 0.45:  # 大人順著聊一下
                t = turn(a_sys, history, "大人", "（開始唸繪本）")
                history.append(("大人", t))
                t = turn(k_sys, history, "小孩", "")
                history.append(("小孩", t))
        if i >= len(pages):
            break
        if history[-1][0] == "大人":
            history[-1] = ("大人", history[-1][1] + pages[i])
        else:
            history.append(("大人", pages[i]))
        i += 1
    # 唸完了，聊整個故事
    if history[-1][0] == "大人":
        history.append(("小孩", turn(k_sys, history, "小孩", "")))
    for _ in range(random.randint(1, 3)):
        history.append(("大人", turn(a_sys, history, "大人", "（開始唸繪本）") or "故事講完了，你喜歡嗎？"))
        history.append(("小孩", turn(k_sys, history, "小孩", "")))
    history = [(r, t) for r, t in history if t]
    meta = {"adult": adult, "style": style, "hero": hero, "theme": theme, "title": title, **c}
    return {"type": "book", "meta": meta, "title": title, "pages": pages,
            "turns": [{"r": r, "t": t} for r, t in history]}

# ---------------------------------------------------------------- 整段生成

KID_QUIRKS = ["答非所問", "講到一半突然想到別的事", "一直追問為什麼", "用錯一個詞或把詞說得怪怪的",
              "不想回答、說不要", "很誇張地形容一件事", "跟大人討價還價", "自己編一段想像的事",
              "聽不懂就直接問那是什麼", "插嘴打斷大人", "講自己幼兒園發生的事", "重複大人說的話"]
LINE = re.compile(r"^\s*[*#\-]*\s*(大人|小孩)\s*[：:]\s*(.*)$")
PAGE = re.compile(r"〔\s*第\s*(\d+)\s*頁\s*〕")

def clean_line(t):
    t = re.sub(r"\s+", " ", STAGE.sub("", EMOJI.sub("", t))).strip().strip("*\"'")
    if t.startswith("「") and t.endswith("」"):
        t = t[1:-1].strip()
    return t

def add_turn(turns, r, t):
    if not t:
        return
    if turns and turns[-1][0] == r:
        turns[-1] = (r, turns[-1][1] + t)
    else:
        turns.append((r, t))

def kid_desc(c):
    quirks = "、".join(random.sample(KID_QUIRKS, random.randint(1, 2)))
    return (f"{c['name']}，{c['gender']}，個性{c['trait']}，現在{c['mood']}。這次對話裡小孩會自然地出現：{quirks}。\n"
            f"六歲小孩說話簡短口語，常用「然後」「因為」「喔」「耶」「啦」「欸」，句子有時不完整；懂生活常識，"
            f"不懂太難的知識，聽不懂會直接問或說不知道，不會假裝懂；有自己的想法和情緒，會反問、偶爾離題。")

FORMAT = ("格式：每句一行，開頭只能是「大人：」或「小孩：」（不要寫名字或稱謂當開頭）。只用繁體中文、台灣口語，"
          "不要旁白、動作描述、括號或表情符號，對話之外不要寫任何東西。")

def gen_dialog_script(model):
    c = new_child()
    adult, style, scene = random.choice(ADULTS), random.choice(ADULT_STYLES), random.choice(SCENES)
    confusing = random.choice(CONFUSING) if random.random() < 0.25 else None
    n = random.randint(6, 16)
    first = "大人" if random.random() < 0.75 else "小孩"
    prompt = (f"請寫一段真實自然的對話。\n大人：{adult}，說話風格{style}。\n小孩：{kid_desc(c)}\n情境：{scene}。\n"
              + (f"對話中大人有一次會自然地{confusing}，說一句六歲小孩不太可能聽懂的話，小孩要有真實的反應。\n" if confusing else "")
              + f"共約 {n} 句，由{first}先開口，大人和小孩輪流說，每句一到三句話。\n{FORMAT}")
    turns = []
    for l in chat([{"role": "user", "content": prompt}], num_predict=1200, temperature=0.95, model=model).split("\n"):
        m = LINE.match(l)
        if m:
            add_turn(turns, m.group(1), clean_line(m.group(2)))
    meta = {"adult": adult, "style": style, "scene": scene, "confusing": confusing, **c}
    return {"type": "dialog", "meta": meta, "turns": [{"r": r, "t": t} for r, t in turns]}

def gen_book_script(model):
    hero, theme = random.choice(PROTAGONISTS), random.choice(THEMES)
    title, pages = gen_story(hero, theme, random.randint(5, 9), model)
    if not title or len(pages) < 4:
        return None
    c = new_child()
    adult, style = random.choice(ADULTS[:9] + ["圖書館阿姨"]), random.choice(ADULT_STYLES)
    numbered = "\n".join(f"第{i + 1}頁：{p}" for i, p in enumerate(pages))
    prompt = (f"{adult}（說話風格{style}）正在唸繪本《{title}》給六歲的台灣小孩聽。\n小孩：{kid_desc(c)}\n"
              f"繪本全文：\n{numbered}\n\n"
              f"請寫出整個共讀的過程。大人照順序唸每一頁，唸的地方只寫單獨一行「〔第N頁〕」代替原文，不要重抄繪本內容。"
              f"唸開始前大人先說書名。頁與頁之間小孩可能有反應、問問題，大人會回應、問小孩故事裡發生什麼、"
              f"角色為什麼這樣做、接下來會怎樣，或跟小孩自己的生活連結；有些頁唸完小孩沒說話，就直接唸下一頁。"
              f"全部唸完後再聊一兩句。\n{FORMAT}")
    out = chat([{"role": "user", "content": prompt}], num_predict=2000, temperature=0.95, model=model)
    turns, seen = [], []
    for l in out.split("\n"):
        pm = PAGE.search(l)
        if pm:
            i = int(pm.group(1)) - 1
            if 0 <= i < len(pages):
                seen.append(i)
                add_turn(turns, "大人", pages[i])
            continue
        m = LINE.match(l)
        if m:
            add_turn(turns, m.group(1), clean_line(m.group(2)))
    if seen != list(range(len(pages))):  # 漏頁、跳頁或重複就整筆不要
        return None
    meta = {"adult": adult, "style": style, "hero": hero, "theme": theme, "title": title, **c}
    return {"type": "book", "meta": meta, "title": title, "pages": pages,
            "turns": [{"r": r, "t": t} for r, t in turns]}

# ---------------------------------------------------------------- 主程式

def rec_chars(rec):
    return sum(len(x["t"]) for x in rec["turns"]) + sum(len(p) for p in rec.get("pages", []))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target-chars", type=int, default=10_000_000)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--book-ratio", type=float, default=0.35)
    ap.add_argument("--out", default="data/raw.jsonl")
    ap.add_argument("--mode", choices=["script", "selfplay"], default="script")
    ap.add_argument("--models", default=MODEL, help="模型=權重，逗號分隔，例如 gemma4:26b=4,gemma4:31b-mlx=1")
    args = ap.parse_args()
    models, weights = zip(*[(m.split("=")[0], float(m.split("=")[1]) if "=" in m else 1.0)
                            for m in args.models.split(",")])
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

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
                book = random.random() < args.book_ratio
                if args.mode == "script":
                    model = random.choices(models, weights)[0]
                    rec = gen_book_script(model) if book else gen_dialog_script(model)
                else:
                    model = MODEL
                    rec = gen_book() if book else gen_dialog()
            except Exception as e:
                print(f"[w{wid}] error: {e}", file=sys.stderr, flush=True)
                time.sleep(5)
                continue
            if not rec or len(rec["turns"]) < 4:
                continue
            rec["meta"].update(mode=args.mode, model=model)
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
