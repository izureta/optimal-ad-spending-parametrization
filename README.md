# Оптимальная параметризация функции трат от средней ставки в рекламном аукционе
### Optimal Parameterisation of the Spending Function w.r.t. the Average Bid in an Advertising Auction

Выпускная квалификационная работа · НИУ ВШЭ, ФКН, ПМИ · 2026
Автор: Кручинин Илья Алексеевич · Руководитель: Шишигина А. С. (Яндекс)

---

## О чём работа

В авто-биддинге ставка раскладывается на две части: `bid = λ · pValue`. Предсказание
ценности показа `pValue` (CTR×CVR) изучено глубоко, а мультипликатор `λ`, задаваемый
алгоритмом авто-биддинга через **функцию трат** `S(λ)` (ставка → суточные расходы),
изучен гораздо хуже — хотя влияет на выручку столь же сильно.

Работа систематически сравнивает **параметризации функции `S(λ)`** и проверяет, как
выбор параметризации влияет на **реальную выручку** авто-биддинга.

Репозиторий состоит из двух частей:

| Часть | Что делает | Папка |
|---|---|---|
| **1. Параметризация** | Сравнение параметризаций `S(λ)` на датасете AuctionNet | [`part1_parametrization/`](part1_parametrization) |
| **2. BiCB-интеграция** | Downstream-валидация: подмена предсказателя `S` в открытом фреймворке BiCB | [`part2_bicb_integration/`](part2_bicb_integration) |
| Презентация | Скрипт сборки слайдов защиты | [`presentation/`](presentation) |

---

## Ключевые результаты

- **Подгонка кривой.** Гауссовский процесс почти интерполирует `S(λ)`; среди компактных
  форм лучшая — функция Хилла (wrRMSE ≈ 0.044), что согласуется с теорией функции
  выигрыша аукциона.
- **Прогноз по признакам.** Предложен мета-подход **GPMeta**: `CatBoost` предсказывает
  значения `S` в 12 опорных точках по рыночным признакам, `GP` гладко интерполирует. Он
  в **2.3×** точнее generic-бустинга без структуры.
- **Downstream (BiCB).** При подмене модуля предсказания `S` в BiCB на структурную
  параметризацию суммарная ценность кампании растёт на **+4.8%** при идентичных данных,
  бюджете и CPC-ограничениях.
- **Главный вывод.** Для итоговой выручки **гладкость (непрерывность) предсказателя
  трат важнее его точечного лосса подгонки**: бустинг даёт ступенчатый прогноз с
  разрывными градиентами, что дестабилизирует подбор ставки.

---

## Установка

```bash
pip install -r requirements.txt
```

Каждый результат презентации сопоставлен с конкретной командой в
[`REPRODUCE.md`](REPRODUCE.md).

---

## Часть 1. Параметризация `S(λ)` (AuctionNet)

Пять параметризаций с единым интерфейсом `fit / predict / weighted_relative_rmse`:

| Файл | Параметризация |
|---|---|
| `models/power_law.py` | Степенная `a·λ^α` |
| `models/hill.py` | Функция Хилла `S_max·λⁿ/(Kⁿ+λⁿ)` |
| `models/piecewise.py` | Кусочно-степенная |
| `models/bspline.py` | Монотонный `B`-сплайн (`I`-сплайны) |
| `models/gp.py` | Гауссовский процесс + изотоническая проекция |

Мета-обучение (`meta/`): базовый регрессор (`Ridge`/`CatBoost`) предсказывает параметры
формы по 22-мерному вектору рыночных признаков рекламодателя.

```bash
cd part1_parametrization
# датасет AuctionNet (autoBidding_general_track_final_data_period_7-8.zip) положить рядом
python -m tests.test_gp            # smoke-тесты GP
python experiment.py               # полный sweep по режимам данных -> results/, plots/
python meta/compare.py             # мета-сравнение (HillMeta / GPMeta / baseline)
python meta/gp_tuning.py           # гиперпоиск ядра GP (75 конфигураций)
```

Полный воспроизводимый анализ — в ноутбуке [`notebooks/analysis.ipynb`](part1_parametrization/notebooks/analysis.ipynb).

**Данные:** AuctionNet (Su et al., NeurIPS 2024) — открытый симулятор рекламных
аукционов с полным контрфактическим доступом: для любого `λ` функция `S(λ)`
вычисляется точно перебором показов.

---

## Часть 2. Downstream-валидация в BiCB

BiCB (Yang et al., KDD 2025, Alibaba) — открытый авто-биддинг, в котором авторы свели
задачу к предсказанию `S` (модуль «Time Machine») и показали, что качество системы
упирается в качество этого предсказания. Это делает BiCB идеальной площадкой: меняем
**только** предсказатель `S` на наш и меряем прирост выручки.

```bash
# 0. склонировать BiCB и положить наши файлы рядом:
git clone https://github.com/alimama-tech/BiCB
cp -r part2_bicb_integration/* BiCB/ && cd BiCB
unzip data/bidding_period_0-5.zip -d data/

# 1. сгенерировать общий обучающий набор (широкий охват α, периоды 0-4)
python gen_train_fast.py
python -c "import gen_train_fast as g; g.process_file('./data/bidding_period_5.csv','./data')"

# 2. обучить ВСЕ кандидаты на идентичных данных
python train_all.py                # -> results/models/<name>.pkl

# 3. честная offline-точность (все кандидаты, единые данные)
python eval_offline.py             # -> results/offline.csv

# 4. downstream: полный прогон бид-стратегии BiCB на реальном периоде
#    второй аргумент N — число рекламодателей (любое до размера выборки)
python eval_downstream.py GPMeta   3
python eval_downstream.py LightGBM 3
# либо все кандидаты разом:  python run_seq.py 3

# 5. графики
python make_plots.py
```

Кандидаты как «Time Machine» — в [`spending_tm/models.py`](part2_bicb_integration/spending_tm/models.py)
(`HillMeta`, `GPMeta`, `SplineMeta`, плюс бустинг-baselines `LightGBM`/`CatBoost`),
все с единым интерфейсом и кэшированием параметров для быстрого inference.

> **Контролируемость.** Все обучаемые модели обучены на одних и тех же данных; в
> пайплайне меняется только модуль предсказания `S`. Опубликованная модель BiCB
> используется как референс, не как baseline для выводов об архитектуре.

---

## Презентация

[`presentation/build.js`](presentation/build.js) — сборка слайдов защиты (Node + `pptxgenjs`),
[`presentation/gen_figs.py`](presentation/gen_figs.py) — генерация графиков. Пути к ассетам
в скриптах локальные — поправьте под свою машину.

---

## Источники

- Yang B. et al. *Lightweight Auto-Bidding based on Traffic Prediction (BiCB)* // KDD 2025.
- Dong P. et al. *HALO: Hindsight-Augmented Learning for Online Auto-Bidding* // arXiv 2025.
- Su K. et al. *AuctionNet: A Benchmark for Decision-Making in Large-Scale Games* // NeurIPS 2024.
- Zhang W., Yuan S., Wang J. *Optimal Real-Time Bidding for Display Advertising* // KDD 2014.
- Ramsay J. O. *Monotone Regression Splines in Action* // Statistical Science, 1988.
- Rasmussen C., Williams C. *Gaussian Processes for Machine Learning* // MIT Press, 2006.

## Лицензия

MIT — см. [LICENSE](LICENSE).
