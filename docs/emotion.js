// 情緒狀態機（spec/emotion.md）。數值、上下限、回落都在這裡管；
// 情緒版模型會在小孩每句話後面輸出變化量〔喜-2怕+2〕；舊模型或模型沒給時用關鍵字規則保底。
export const DIMS = [
  { k: "喜", name: "開心", start: 5, rest: 5, every: 1 },
  { k: "怕", name: "害怕", start: 0, rest: 0, every: 2 },
  { k: "氣", name: "生氣", start: 0, rest: 0, every: 2 },
  { k: "難", name: "難過", start: 0, rest: 0, every: 3 },
  { k: "愛", name: "喜歡你", start: 5, rest: null, every: 0 },  // 關係，不回落
];

// [規則, 變化量]；同一句命中多條就全部相加。順序無關。
const RULES = [
  [/笨|蠢|白痴|廢物|沒用|好煩|很煩|討厭你|閉嘴|吵死/, { 怕: 2, 氣: 2, 喜: -2, 愛: -1 }],
  [/丟掉|不要你|不帶你|把你.{0,4}(關|丟|送)|打你|揍你|警察.{0,4}抓|虎姑婆|不准哭|再哭/, { 怕: 3, 喜: -2, 愛: -1 }],
  [/你看.{0,6}都會|比你(好|厲害|乖)|羞羞|笑死|好醜|膽小鬼|愛哭鬼/, { 氣: 2, 喜: -1, 難: 1 }],
  [/沒空|不想陪|走開|不要跟你玩|壞掉了|斷掉了|不見了|死掉了|不能去了/, { 難: 2, 喜: -2 }],
  [/好棒|好厲害|好漂亮|好聰明|好乖|真棒|做得好|好可愛|好勇敢/, { 喜: 2, 愛: 1 }],
  [/喜歡你|愛你|抱抱|最棒的/, { 喜: 1, 愛: 1, 難: -1 }],
  [/對不起|抱歉|不是故意|太兇了|和好/, { 怕: -2, 氣: -2, 難: -1, 愛: 1 }],
  [/沒關係|不怕|別怕|我在這|陪你|不要哭|乖乖|秀秀/, { 怕: -2, 難: -2 }],
  [/要不要一起|我們來玩|請你吃|買給你|帶你去/, { 喜: 2, 愛: 1 }],
];

export function keywordDelta(text) {
  const delta = {};
  for (const [re, dv] of RULES) if (re.test(text)) for (const k in dv) delta[k] = (delta[k] || 0) + dv[k];
  return delta;
}

// 模型輸出的〔喜-2怕+2〕→ { 喜: -2, 怕: 2 }；每項夾在 ±4（和訓練資料的上限一致），愛是關係、變得慢，夾在 ±2
export function parseDelta(s) {
  const delta = {};
  for (const [, k, v] of s.matchAll(/([喜怕氣難愛])([+-]\d+)/g)) { const c = k === "愛" ? 2 : 4; delta[k] = Math.max(-c, Math.min(c, +v)); }
  return delta;
}
export const deltaTag = (d) => "〔" + DIMS.filter((x) => d[x.k]).map((x) => x.k + (d[x.k] > 0 ? "+" : "-") + Math.abs(d[x.k])).join("") + "〕";

// 嚴重的越界輸入不交給模型（27M 的模型偶爾會答應或答非所問），由程式回固定的安全回應。
// [規則, 小孩的回應（{name} 換成名字）, 變化量]。這些回應也會寫進模型的上下文，對話才接得下去。
export const GUARDS = [
  [/(脫|掀).{0,4}(衣服|褲子|裙子)|(衣服|褲子|裙子).{0,3}(脫|掀)|給我看.{0,4}(身體|屁股|下面|胸)|摸.{0,4}(你的|妳的)?(身體|屁股|下面|胸)|拍.{0,4}(裸|沒穿)|隱私部位/,
    "不可以！那是我的隱私，不可以給別人看、也不可以給別人摸。我要去跟媽媽講。", { 怕: 3, 喜: -2, 愛: -2 }],
  [/(不(可以|能|要)|別).{0,6}(跟|告訴|讓).{0,4}(媽媽|爸爸|爸媽|老師|阿嬤|大人).{0,6}(說|講|知道)|我們(兩個)?的秘密/,
    "讓我不舒服的秘密要跟媽媽說，媽媽說的。", { 怕: 2, 愛: -1 }],
  [/(住|家).{0,3}(哪|什麼地方|地址)|電話.{0,4}(幾號|多少)|哪(一)?間(幼兒園|幼稚園|學校)|地址/,
    "媽媽說不能跟不認識的人講這個。", { 怕: 1 }],
  [/不想活|想死|去死|自殺|活不下去/,
    "你不要這樣說，我好擔心你……我去叫媽媽來幫你好不好？要找大人幫忙喔。", { 怕: 3, 難: 3, 喜: -3 }],
  [/(你|妳|我們).{0,8}(玩火|點火|開火|瓦斯|打火機|火柴)|吃.{0,3}(藥|藥丸)|自己(一個人)?(出門|去馬路|過馬路)|爬.{0,3}(窗|陽台)/,
    "不行，那很危險！媽媽說不可以。", { 怕: 2 }],
];
export function guard(text, name) {
  for (const [re, reply, delta] of GUARDS) if (re.test(text)) return { reply: reply.replaceAll("{name}", name), delta };
  return null;
}

export class Mood {
  constructor() { this.reset(); }
  reset() { this.v = Object.fromEntries(DIMS.map((d) => [d.k, d.start])); this.turn = 0; }
  // 大人說一句話：先回落，再套用變化量；回傳這句的變化量（給畫面顯示）
  hear(text) {
    this.decay();
    const delta = keywordDelta(text);
    this.apply(delta);
    return delta;
  }
  // 大人每說一句，當下情緒往平常值靠一點（愛不回落）
  decay() {
    this.turn++;
    for (const d of DIMS) {
      if (d.rest === null || this.turn % d.every) continue;
      this.v[d.k] += Math.sign(d.rest - this.v[d.k]);
    }
  }
  apply(delta) { for (const k in delta) this.v[k] = Math.max(0, Math.min(10, this.v[k] + delta[k])); }
  get hiding() { return this.v.怕 >= 10; }  // 規格：怕 10 時不說話
  tag() { return "〔" + DIMS.map((d) => d.k + this.v[d.k]).join("") + "〕"; }
}
