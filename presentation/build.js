const pptxgen = require("/tmp/node_modules/pptxgenjs");
const A = "/tmp/deck/assets/";
const p = new pptxgen();
p.defineLayout({ name: "W", width: 13.33, height: 7.5 });
p.layout = "W";

const NAVY = "102C68", BLUE = "2456A6", INK = "1C1C1C", MUTED = "5A6B8C",
      WHITE = "FFFFFF", GREEN = "2E7D44", RED = "B23A48", LIGHT = "EEF2FA", MOSS = "E8F0E8";
const HF = "Georgia", BF = "Calibri";
const CX = 0.62, CW = 11.2;

let N = 1;
function footer(s) {
  N++;
  s.addText("Факультет компьютерных наук · Прикладная математика и информатика",
    { x: CX, y: 7.04, w: 9.5, h: 0.3, fontFace: BF, fontSize: 9, color: MUTED });
  s.addText(`${N}`, { x: 11.7, y: 7.0, w: 0.5, h: 0.32, fontFace: BF, fontSize: 11, color: NAVY, bold: true, align: "right" });
}
function content(title) {
  const s = p.addSlide();
  s.background = { path: A + "bg_content.jpg" };
  s.addText(title, { x: CX, y: 0.42, w: CW, h: 0.8, fontFace: HF, fontSize: 25, bold: true, color: NAVY });
  footer(s);
  return s;
}
function bullets(s, items, x, y, w, fs = 15, sa = 10) {
  s.addText(items.map(it => ({
    text: (typeof it === "string" ? it : it.t),
    options: { bullet: { code: "2022", indent: 14 }, color: (it.c || INK), bold: !!(it.b),
      fontFace: BF, fontSize: fs, paraSpaceAfter: sa, breakLine: true }
  })), { x, y, w, h: 5.2, valign: "top" });
}
function card(s, x, y, w, h, fill, line) {
  s.addShape(p.ShapeType.roundRect, { x, y, w, h, fill: { color: fill }, line: line ? { color: line, width: 1.2 } : { type: "none" }, rectRadius: 0.07 });
}
const thH = () => ({ fill: { color: NAVY }, color: WHITE, bold: true, fontFace: BF, fontSize: 12, align: "left", valign: "middle", margin: 4 });
const td = (i) => ({ fill: { color: i % 2 ? "FFFFFF" : "F4F7FC" }, color: INK, fontFace: BF, fontSize: 11.5, align: "left", valign: "middle", margin: 4 });

/* 1. TITLE */
{
  const s = p.addSlide();
  s.background = { path: A + "bg_title.jpg" };
  s.addImage({ path: A + "hse_logo.png", x: 0.6, y: 0.55, w: 1.15, h: 1.15 });
  s.addText("Выпускная квалификационная работа · Исследовательский проект",
    { x: 1.95, y: 0.66, w: 9.5, h: 0.4, fontFace: BF, fontSize: 13, color: "BFD0F0" });
  s.addText("Оптимальная параметризация функции трат\nот средней ставки в рекламном аукционе",
    { x: 0.62, y: 2.0, w: 11.6, h: 1.7, fontFace: HF, fontSize: 33, bold: true, color: WHITE, lineSpacingMultiple: 1.02 });
  s.addText("Optimal Parameterisation of the Spending Function\nwith respect to the Average Bid in an Advertising Auction",
    { x: 0.64, y: 3.72, w: 11.6, h: 0.9, fontFace: BF, italic: true, fontSize: 15, color: "BFD0F0", lineSpacingMultiple: 1.0 });
  s.addText([{ text: "Автор:  ", options: { color: "9FB6E6", bold: true } },
    { text: "Кручинин Илья Алексеевич, группа БПМИ226, 4 курс", options: { color: WHITE } }],
    { x: 0.64, y: 5.22, w: 11.6, h: 0.4, fontFace: BF, fontSize: 15 });
  s.addText([{ text: "Руководитель:  ", options: { color: "9FB6E6", bold: true } },
    { text: "Шишигина Агата Семёновна, ведущий разработчик, ООО «Яндекс.Технологии»", options: { color: WHITE } }],
    { x: 0.64, y: 5.75, w: 11.6, h: 0.4, fontFace: BF, fontSize: 15 });
  s.addText("Факультет компьютерных наук · Прикладная математика и информатика · Москва, 2026",
    { x: 0.64, y: 6.7, w: 10.5, h: 0.35, fontFace: BF, fontSize: 11, color: "9FB6E6" });
  s.addText("1", { x: 11.7, y: 6.68, w: 0.5, h: 0.32, fontFace: BF, fontSize: 11, color: "9FB6E6", bold: true, align: "right" });
}

/* 2. РЕКЛАМА = ВЫРУЧКА (реальные числа) */
{
  const s = content("Онлайн-реклама — основа выручки технологических гигантов");
  bullets(s, [
    { t: "Реклама — крупнейший источник дохода Google, Яндекса и других интернет-компаний.", b: true, c: NAVY },
    "Подавляющее большинство показов покупается через аукционы в реальном времени (RTB).",
    "Рынок онлайн-рекламы — свыше $600 млрд в год (IAB, 2024) и продолжает расти.",
  ], CX, 1.6, 11.0, 17, 12);
  const st = [["≈ $264 млрд", "рекламная выручка Google\nза 2024 г. (≈ 75% Alphabet)"],
    ["≈ 340 млрд ₽", "выручка Яндекса от рекламы\n(Поиск и Портал, 2023)"],
    ["$600 млрд+", "объём рынка\nонлайн-рекламы в год"]];
  st.forEach((q, i) => { const x = CX + i * 3.75; card(s, x, 4.4, 3.45, 1.95, NAVY);
    s.addText(q[0], { x, y: 4.6, w: 3.45, h: 0.7, align: "center", fontFace: HF, fontSize: 24, bold: true, color: WHITE });
    s.addText(q[1], { x: x + 0.15, y: 5.35, w: 3.15, h: 0.9, align: "center", fontFace: BF, fontSize: 12.5, color: "CADCFC" }); });
}

/* 3. СТАВКА = ПЕЙСИНГ + pValue */
{
  const s = content("Из чего состоит ставка в авто-биддинге");
  s.addText([{ text: "bid", options: { color: NAVY, bold: true } }, { text: "ᵢ  =  ", options: { color: INK } },
    { text: "λ", options: { color: GREEN, bold: true } }, { text: "  ·  ", options: { color: INK } },
    { text: "pValueᵢ", options: { color: BLUE, bold: true } }],
    { x: CX, y: 1.4, w: 11.0, h: 0.7, fontFace: HF, fontSize: 30, align: "center" });
  card(s, CX, 2.5, 5.4, 3.0, MOSS, GREEN);
  s.addText("λ  —  мультипликатор ставки", { x: CX + 0.25, y: 2.65, w: 4.9, h: 0.5, fontFace: BF, fontSize: 16, bold: true, color: GREEN });
  bullets(s, ["Один общий множитель на всю кампанию.",
    "Задаётся алгоритмом автобиддинга.", "Изучен МАЛО — это и есть фокус работы."], CX + 0.25, 3.2, 4.9, 13.5, 7);
  card(s, 6.45, 2.5, 5.4, 3.0, "EAF0FA", BLUE);
  s.addText("pValue  —  ценность показа", { x: 6.7, y: 2.65, w: 4.9, h: 0.5, fontFace: BF, fontSize: 16, bold: true, color: BLUE });
  bullets(s, ["Предсказание CTR × CVR × ценности конверсии.",
    "Изучено ХОРОШО: DNN, бустинг, foundation-модели.", "Тысячи работ, сильные индустриальные системы."], 6.7, 3.2, 4.9, 13.5, 7);
  s.addText("Асимметрия внимания: предсказание ценности изучено глубоко, а сам автобиддинг — поверхностно, хотя влияние на выручку столь же велико.",
    { x: CX, y: 5.8, w: 11.0, h: 0.5, fontFace: BF, fontSize: 15, bold: true, color: NAVY, align: "center" });
}

/* 4. ПОДХОД: ЧТО ТАКОЕ S(λ) (определяем ДО разговора про ошибки) */
{
  const s = content("Подход: свести автобиддинг к предсказанию функции трат S(λ)");
  bullets(s, [
    { t: "Функция трат S(λ): средняя ставка λ → ожидаемые суточные расходы кампании.", b: true, c: NAVY },
    { t: "Декомпозиция: сначала аппроксимируем S(λ), затем нужный мультипликатор находим как λ* = S⁻¹(B) для бюджета B.", },
    "Один из самых популярных промышленных подходов к авто-биддингу — и тот, с которым автор больше всего сталкивался в Яндексе.",
    "Вся сложность задачи концентрируется в одной функции — её и нужно параметризовать точно.",
  ], CX, 1.5, 6.1, 14.5, 10);
  s.addImage({ path: A + "what_is_S.png", x: 6.95, y: 1.75, w: 5.25, h: 3.05 });
  s.addText("Чем выше ставка λ — тем больше выигранных показов и расходы; кривая монотонно растёт.",
    { x: 6.95, y: 4.85, w: 5.25, h: 0.6, fontFace: BF, fontSize: 11.5, italic: true, color: MUTED });
}

/* 5. ПОЧЕМУ КРИТИЧЕН (после того как S определена) */
{
  const s = content("Почему точность S(λ) так важна");
  bullets(s, [
    "Точность функции трат S(λ) напрямую определяет исполнение дневного бюджета.",
    "Ошибка аппроксимации S(λ) в 1% → перерасход или недоиспользование бюджета.",
    { t: "При масштабе Google/Яндекса даже несколько процентов выручки — это миллиарды.", b: true, c: NAVY },
  ], CX, 1.65, 11.0, 17, 12);
  card(s, CX, 4.35, 11.0, 1.95, MOSS, GREEN);
  s.addText("5%", { x: CX + 0.3, y: 4.7, w: 2.2, h: 1.2, align: "center", valign: "middle", fontFace: HF, fontSize: 52, bold: true, color: GREEN });
  s.addText([{ text: "улучшения алгоритма автобиддинга\n", options: { fontSize: 16, bold: true, color: NAVY } },
    { text: "≈ $13 млрд в год при рекламной выручке Google\n", options: { fontSize: 15, color: INK } },
    { text: "→ тонкая настройка алгоритма имеет прямую экономическую ценность", options: { fontSize: 13.5, italic: true, color: MUTED } }],
    { x: 3.1, y: 4.55, w: 8.4, h: 1.6, fontFace: BF, valign: "middle" });
}

/* 6. ПРОБЛЕМА, ЦЕЛЬ, ЗАДАЧИ (без forward-цитат) */
{
  const s = content("Проблема, цель и задачи работы");
  card(s, CX, 1.5, 11.0, 1.05, LIGHT, RED);
  s.addText([{ text: "Проблема.  ", options: { bold: true, color: RED } },
    { text: "Существующие подходы к авто-биддингу опираются на зависимость S(λ), но берут одну фиксированную модель и не сравнивают, какая параметризация описывает эту зависимость лучше.", options: { color: INK } }],
    { x: CX + 0.25, y: 1.58, w: 10.5, h: 0.95, fontFace: BF, fontSize: 15, valign: "middle" });
  card(s, CX, 2.75, 11.0, 1.05, MOSS, GREEN);
  s.addText([{ text: "Цель.  ", options: { bold: true, color: GREEN } },
    { text: "Систематически сравнить параметризации функции трат S(λ) и проверить, как выбор параметризации влияет на реальную выручку авто-биддинга.", options: { color: INK } }],
    { x: CX + 0.25, y: 2.83, w: 10.5, h: 0.95, fontFace: BF, fontSize: 15, valign: "middle" });
  s.addText("Задачи:", { x: CX, y: 4.0, w: 4, h: 0.4, fontFace: BF, fontSize: 16, bold: true, color: NAVY });
  bullets(s, [
    "Отобрать кандидатов на параметризацию S(λ) с теоретическим обоснованием.",
    "Сравнить их способность описывать кривую и сохранять предсказательную силу на ограниченных данных.",
    "Обобщить мета-подход: предсказывать параметры формы по рыночным признакам.",
    "Встроить лучшую модель в открытый фреймворк и измерить прирост выручки.",
  ], CX, 4.4, 11.0, 14.5, 7);
}

/* 7. КАНДИДАТЫ + ОБЪЯСНЕНИЕ GP */
{
  const s = content("Кандидаты на параметризацию S(λ)");
  const rows = [
    ["Степенная  a·λ^α", "простейшая монотонная форма, 2 параметра"],
    ["Хилла  S_max·λⁿ/(Kⁿ+λⁿ)", "выведена из функции выигрыша аукциона (Zhang et al., 2014)"],
    ["Монотонный сплайн", "непараметрическая гибкость, I-сплайны (Ramsay, 1988)"],
    ["Гауссовский процесс (GP)", "байесовская непараметрическая модель (Rasmussen, 2006)"],
  ];
  s.addTable([[{ text: "Параметризация", options: thH() }, { text: "Происхождение / источник", options: thH() }]]
    .concat(rows.map((r, j) => r.map((c, i) => ({ text: c, options: { ...td(j), ...(j === 3 ? { fill: { color: "E8F0E8" }, color: NAVY, bold: i === 0 } : {}) } })))),
    { x: CX, y: 1.55, w: 6.6, colW: [3.0, 3.6], rowH: 0.74, valign: "middle", border: { type: "solid", color: "D5DEEC", pt: 1 } });
  s.addText("От компактных параметрических форм (2–3 числа) — к гибким непараметрическим. Все монотонны по построению.",
    { x: CX, y: 4.7, w: 6.6, h: 0.7, fontFace: BF, fontSize: 12.5, italic: true, color: MUTED });
  // GP explanation box
  card(s, 7.45, 1.55, 4.75, 4.55, "F4F7FC", GREEN);
  s.addText("Что такое GP?", { x: 7.65, y: 1.68, w: 4.4, h: 0.4, fontFace: BF, fontSize: 15, bold: true, color: GREEN });
  bullets(s, [
    "Задаёт распределение над функциями через ядро (меру похожести точек).",
    "Видя наблюдения, выдаёт гладкое апостериорное среднее ПЛЮС оценку неопределённости в каждой точке.",
    "Сложность подстраивается под данные: мало точек — гладко, много — детальнее.",
    "Монотонность обеспечиваем пост-обработкой (изотоническая проекция).",
  ], 7.65, 2.15, 4.35, 12.5, 8);
}

/* 8. КАК АНАЛИЗИРУЕМ (две ступени) */
{
  const s = content("Как анализируем кандидатов: две ступени");
  card(s, CX, 1.55, 5.55, 4.5, LIGHT, BLUE);
  s.addText("Ступень 1 — подгонка кривой", { x: CX + 0.25, y: 1.68, w: 5.1, h: 0.4, fontFace: BF, fontSize: 16, bold: true, color: BLUE });
  bullets(s, [
    "Подгоняем каждую форму напрямую к истинной S(λ) (curve_fit).",
    "Меряем лосс подгонки — МОЖЕТ ли форма в принципе описать кривую.",
    "Проверяем в режиме оракула (плотные данные) и при ограниченных данных.",
  ], CX + 0.25, 2.15, 5.05, 14, 9);
  card(s, 6.45, 1.55, 5.75, 4.5, MOSS, GREEN);
  s.addText("Ступень 2 — предсказательная сила", { x: 6.7, y: 1.68, w: 5.3, h: 0.4, fontFace: BF, fontSize: 16, bold: true, color: GREEN });
  bullets(s, [
    "Обучаем мета-модель предсказывать параметры формы по рыночным признакам.",
    "Меряем, насколько форма СОХРАНЯЕТ предсказательную силу для нового рекламодателя.",
    "Это и есть путь к реальному применению — прогноз без истории ставок.",
  ], 6.7, 2.15, 5.25, 14, 9);
  s.addText("Метрика — взвешенный остаток wrRMSE с весом вокруг рабочей ставки λ_prod, где точность критична для автобиддинга.",
    { x: CX, y: 6.2, w: 11.6, h: 0.5, fontFace: BF, fontSize: 13.5, italic: true, color: MUTED });
}

/* 9. AUCTIONNET (как получены данные + downstream-симулятор) */
{
  const s = content("Данные: AuctionNet — крупномасштабный симулятор аукционов");
  bullets(s, [
    { t: "AuctionNet (Su et al., NeurIPS 2024) — открытый бенчмарк: симулятор рекламных аукционов (GSP), моделирующий реальную динамику торгов между 48 рекламодателями.", },
    { t: "Полный контрфактический доступ: для любого λ функцию S(λ) можно вычислить ТОЧНО, перебрав показы — не нужно реально ставить ставки.", b: true, c: NAVY },
    "Масштаб: 48 рекламодателей × 21 период (≈ сутки) × 48 шагов; ~50 млн записей. Каждый показ: ценность pValue, рыночная цена, ставка.",
  ], CX, 1.5, 11.0, 14, 9);
  card(s, CX, 4.2, 11.55, 2.1, LIGHT, BLUE);
  s.addText("Downstream-симулятор (как меряем выручку):", { x: CX + 0.25, y: 4.32, w: 11, h: 0.4, fontFace: BF, fontSize: 15, bold: true, color: BLUE });
  bullets(s, [
    "Проигрывается полный день реальных показов тестового периода.",
    "На каждом шаге агент выставляет ставки; симулятор по правилу аукциона определяет, какие показы выиграны (ставка ≥ рыночной цены).",
    "За выигранные показы копятся расход, клики и ценность → за день получаем Revenue, бюджет и CPC.",
  ], CX + 0.25, 4.72, 11.0, 12.5, 5);
}

/* 10. РЕЗУЛЬТАТ 1A: ПОДГОНКА + ТАБЛИЦА ЛОССОВ */
{
  const s = content("Результаты · Ступень 1: подгонка реальной кривой");
  s.addImage({ path: A + "fit_dense.png", x: CX, y: 1.55, w: 6.55, h: 3.9 });
  s.addText("Лосс подгонки (wrRMSE, режим оракула):", { x: 7.35, y: 1.6, w: 4.8, h: 0.4, fontFace: BF, fontSize: 14, bold: true, color: NAVY });
  s.addTable([[{ text: "Параметризация", options: thH() }, { text: "wrRMSE", options: thH() }]]
    .concat([["GP", "0.004"], ["Хилла", "0.044"], ["Сплайн", "0.113"], ["Степенная", "0.146"]]
      .map((r, i) => [{ text: r[0], options: td(i) }, { text: r[1], options: { ...td(i), align: "center" } }])),
    { x: 7.35, y: 2.0, w: 4.8, colW: [3.1, 1.7], rowH: 0.5, valign: "middle", border: { type: "solid", color: "D5DEEC", pt: 1 } });
  bullets(s, [
    { t: "GP, сплайн и Хилла ложатся на истинную кривую; степенная мажет.", b: true, c: GREEN },
    { t: "Хилла — лучшая компактная форма (всего 3 параметра).", c: NAVY },
  ], 7.35, 4.6, 4.85, 13, 8);
}

/* 11. РЕЗУЛЬТАТ 1B: ТРЕНД ПО ДАННЫМ */
{
  const s = content("Результаты · Ступень 1: качество при росте объёма данных");
  s.addImage({ path: A + "p1_sweep.png", x: CX, y: 1.6, w: 6.95, h: 4.06 });
  bullets(s, [
    { t: "Медианный лосс по четырём параметризациям при росте объёма данных (агрегировано по рекламодателям).", },
    { t: "GP и Хилла стабильно лучшие во всём диапазоне.", b: true, c: GREEN },
    { t: "Степенная заметно хуже — функциональная форма не подходит.", b: true, c: RED },
    { t: "Качество выходит на плато уже при ~10 точках: данных нужно немного. При очень малых данных компактная Хилла устойчивее гибких.", c: NAVY },
  ], 7.8, 1.65, 4.35, 13.5, 9);
}

/* 12. РЕЗУЛЬТАТ 1C: МЕТА + ЧТО ТАКОЕ GPMeta */
{
  const s = content("Результаты · Ступень 2: прогноз S(λ) по признакам");
  s.addImage({ path: A + "p1_meta.png", x: CX, y: 1.6, w: 6.5, h: 3.55 });
  card(s, CX, 5.3, 6.5, 1.05, MOSS, GREEN);
  s.addText([{ text: "GPMeta: ", options: { bold: true, color: GREEN } },
    { text: "CatBoost предсказывает значения S в 12 опорных точках λ по рыночным признакам, затем GP гладко интерполирует между ними.", options: { color: INK } }],
    { x: CX + 0.2, y: 5.38, w: 6.1, h: 0.95, fontFace: BF, fontSize: 12, valign: "middle" });
  bullets(s, [
    { t: "Задача: восстановить кривую нового рекламодателя по рыночным признакам, без истории его ставок.", },
    { t: "Лучшая — GPMeta(CatBoost): в 2.3 раза точнее generic-бустинга без структуры.", b: true, c: GREEN },
    { t: "Структурный приор помогает: компактная форма извлекает из ограниченных данных больше, чем «голый» бустинг.", c: NAVY },
  ], 7.25, 1.7, 4.95, 13.5, 9);
}

/* 13. ПОЧЕМУ МЕТА-ЛЕРНЕР — НЕ НЕЙРОСЕТЬ */
{
  const s = content("Почему мета-лернер — не нейросеть");
  s.addImage({ path: A + "mlp_overfit.png", x: CX, y: 1.6, w: 6.7, h: 3.9 });
  bullets(s, [
    { t: "Обучающих рекламодателей мало (30) — мета-лернер легко переобучается.", },
    { t: "Нейросеть (MLP) катастрофически переобучается: test-ошибка в 5.4× выше train и в ~6× хуже Ridge.", b: true, c: RED },
    { t: "Ridge (L2-регуляризация) почти не теряет на тесте; CatBoost — умеренно.", b: true, c: GREEN },
    { t: "Поэтому базовый регрессор — Ridge / CatBoost, а не нейросеть.", c: NAVY },
    { t: "Монотонная нейросеть как сама форма S(λ) — в дальнейшей работе.", c: MUTED },
  ], 7.55, 1.65, 4.65, 13.5, 8);
}

/* 14. BiCB — ЧТО ЭТО И ПОЧЕМУ ИДЕАЛЬНАЯ ПЛОЩАДКА */
{
  const s = content("Часть 2: проверка на реальной системе — BiCB");
  bullets(s, [
    { t: "BiCB (Alibaba, KDD 2025) — статья с открытым кодом, производственный авто-биддинг.", },
    { t: "Авторы свели задачу к предсказанию функции трат S и доказали — теоретически и эмпирически — что качество всей системы упирается ТОЛЬКО в качество предсказания S.", b: true, c: NAVY },
    { t: "Это делает BiCB идеальной площадкой: подменяем их предсказатель S на наш и напрямую меряем прирост реальной выручки.", b: true, c: GREEN },
  ], CX, 1.55, 11.0, 16, 12);
  card(s, CX, 4.35, 11.55, 1.95, LIGHT, BLUE);
  s.addText("Контролируемый эксперимент:", { x: CX + 0.25, y: 4.47, w: 11, h: 0.4, fontFace: BF, fontSize: 15, bold: true, color: BLUE });
  bullets(s, [
    "Подменяем ТОЛЬКО модуль предсказания S; всё остальное (оптимизатор, модель кликов) — без изменений.",
    "Все модели обучены на одних и тех же данных — сравниваем именно параметризацию.",
    "Прогоняем полный день на реальном тестовом периоде и меряем Revenue, бюджет, CPC.",
  ], CX + 0.25, 4.85, 11.0, 12.5, 4);
}

/* 14. BiCB РЕЗУЛЬТАТЫ (Revenue + BR + CPC) */
{
  const s = content("Часть 2: результаты — выручка, бюджет, CPC");
  s.addImage({ path: A + "p2_revenue.png", x: CX, y: 1.55, w: 6.2, h: 3.74 });
  s.addText("Подгонка кривой (лосс): бустинг чуть лучше структурных (MSE 0.32 против 0.37). Но решает не лосс, а downstream-выручка:",
    { x: CX, y: 5.4, w: 6.2, h: 1.0, fontFace: BF, fontSize: 12.5, italic: true, color: MUTED });
  // metrics table
  s.addText("Полный прогон BiCB (одни данные):", { x: 6.7, y: 1.55, w: 5.5, h: 0.4, fontFace: BF, fontSize: 14, bold: true, color: NAVY });
  s.addTable([[{ text: "Модель", options: thH() }, { text: "Revenue", options: thH() }, { text: "Бюджет (BR)", options: thH() }, { text: "CPC", options: thH() }]]
    .concat([["GPMeta", "50 798", "1.00", "1.11"], ["HillMeta", "50 855", "1.00", "1.12"],
             ["SplineMeta", "50 796", "1.00", "1.11"], ["LightGBM", "48 524", "1.00", "1.13"]]
      .map((r, i) => r.map((c, j) => ({ text: c, options: { ...td(i), align: j ? "center" : "left",
        ...(i < 3 ? { color: GREEN, bold: j === 0 } : {}) } })))),
    { x: 6.7, y: 1.95, w: 5.5, colW: [1.9, 1.4, 1.3, 0.9], rowH: 0.5, valign: "middle", border: { type: "solid", color: "D5DEEC", pt: 1 } });
  card(s, 6.7, 4.5, 5.5, 1.85, NAVY);
  s.addText([{ text: "+4.8% ценности кампании\n", options: { bold: true, color: WHITE, fontSize: 17 } },
    { text: "при ОДИНАКОВОМ бюджете (BR = 1.00) и CPC в границах. Прирост — за счёт более эффективных ставок, а не большего расхода.", options: { color: "CADCFC", fontSize: 13 } }],
    { x: 6.95, y: 4.6, w: 5.0, h: 1.65, fontFace: BF, valign: "middle" });
}

/* 15. ПОЧЕМУ ГЛАДКОСТЬ */
{
  const s = content("Часть 2: почему гладкость решает");
  s.addImage({ path: A + "smooth_clean.png", x: CX, y: 1.7, w: 6.95, h: 4.04 });
  bullets(s, [
    { t: "BiCB подбирает ставку, дифференцируя прогноз S по λ — ему нужны устойчивые градиенты.", },
    { t: "Бустинг (красный) аппроксимирует S(λ) СТУПЕНЬКАМИ: производная скачет на границах и почти всюду 0 → нестабильный подбор ставки.", b: true, c: RED },
    { t: "Гладкая форма, например Хилла (зелёный), непрерывна → устойчивые градиенты → точнее выбор ставки.", b: true, c: GREEN },
    { t: "Поэтому модель с чуть худшим лоссом подгонки выигрывает по реальной выручке.", c: NAVY },
  ], 7.75, 1.85, 4.4, 14, 12);
}

/* 16. ВЫВОДЫ */
{
  const s = content("Основные результаты и выводы");
  bullets(s, [
    { t: "Проведено первое систематическое сравнение четырёх параметризаций функции трат S(λ).", },
    { t: "Хилла — лучшая компактная форма; выбор между компактными и гибкими зависит от объёма данных.", },
    { t: "Предложен мета-подход GPMeta: прогноз S(λ) по рыночным признакам в 2.3× точнее generic-бустинга.", },
    { t: "Встраивание в открытый фреймворк BiCB даёт +4.8% ценности кампании при идентичных данных, бюджете и CPC.", },
    { t: "Ключевой вывод: гладкость (непрерывность) предсказателя трат важнее его лосса подгонки для итоговой выручки.", b: true, c: NAVY },
  ], CX, 1.7, 11.0, 15.5, 16);
}

/* 17. ДАЛЬНЕЙШАЯ РАБОТА */
{
  const s = content("Направления дальнейшей работы");
  bullets(s, [
    "Монотонная нейросеть и GP с виртуальными наблюдениями производной (Riihimäki–Vehtari).",
    "Масштабирование мета-обучения на полный набор кривых всех рекламодателей и периодов.",
    "Онлайн-обновление параметров формы по мере поступления новых наблюдений.",
    "Валидация на производственных данных индустриального масштаба.",
  ], CX, 1.85, 11.0, 16, 20);
}

/* 18. ИСТОЧНИКИ */
{
  const s = content("Список использованных источников (основные)");
  bullets(s, [
    "Yang B. et al. Lightweight Auto-Bidding based on Traffic Prediction (BiCB) // KDD 2025. — Alibaba.",
    "Dong P. et al. HALO: Hindsight-Augmented Learning for Online Auto-Bidding // arXiv 2025. — Shopee.",
    "Su K. et al. AuctionNet: A Benchmark for Decision-Making in Large-Scale Games // NeurIPS 2024.",
    "Zhang W., Yuan S., Wang J. Optimal Real-Time Bidding for Display Advertising // KDD 2014.",
    "Ramsay J. O. Monotone Regression Splines in Action // Statistical Science, 1988.",
    "Rasmussen C., Williams C. Gaussian Processes for Machine Learning. — MIT Press, 2006.",
    "He Y. et al. A Unified Solution to Constrained Bidding // KDD 2021.",
    "Interactive Advertising Bureau. Internet Advertising Revenue Report. — IAB, 2024.",
  ], CX, 1.65, 11.2, 13, 7);
}

p.writeFile({ fileName: "/tmp/deck/Kruchinin_VKR_defense.pptx" }).then(f => console.log("WROTE", f));
