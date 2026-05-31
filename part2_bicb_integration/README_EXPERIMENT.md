# Spending-function Time Machine in BiCB — controlled experiment

Перенос параметризаций функции трат $S(\lambda)$ из первой части диплома в
модуль предсказания трат («Time Machine») фреймворка BiCB (KDD 2025) и
честное контролируемое сравнение: **все кандидаты обучены на одних и тех же
данных**, оценка — на реальном тестовом периоде 5 их симулятором.

## Кандидаты (`spending_tm/models.py`)

Каждый предсказывает `log(cost+1)` как функцию мультипликатора ставки α по
контексту `(advertiser_id, budget, time_step, cpc_upper, cpc_lower, qu, ql)`:

| Кандидат | Тип | Форма |
|---|---|---|
| `LightGBM` | baseline (бустинг) | α как фича, ступенчатая |
| `CatBoost` | baseline (бустинг) | α как фича, ступенчатая |
| `HillMeta` | структурная (Part 1) | CatBoost→(K,n,Smax), Hill(α) |
| `PowerLawMeta` | структурная | CatBoost→(c,b), c·α^b |
| `PiecewisePLMeta` | структурная | CatBoost→2 сегмента |
| `SplineMeta` | структурная | CatBoost→12 анкеров, монотонная интерполяция |
| `GPMeta` | структурная | CatBoost→12 анкеров, Matern-2.5 GP-сглаживание |

Структурные дают **непрерывный** cost(α); бустинг — **кусочно-постоянный**.

## Конвейер (полностью воспроизводимый)

```bash
# 0. данные BiCB должны лежать в ./data/bidding_period_0..5.csv
#    (распаковать ./data/bidding_period_0-5.zip; модель — ./saved_model/bicb_model/)

# 1. сгенерировать ОБЩИЙ обучающий набор (широкая α-сетка, периоды 0-4)
python gen_train_fast.py
#    + период 5 как валидацию:
python -c "import gen_train_fast as g; g.process_file('./data/bidding_period_5.csv','./data')"

# 2. обучить ВСЕ кандидаты на идентичных данных
python train_all.py                       # -> results/models/<name>.pkl

# 3. честная offline-точность (все кандидаты, единые данные)
python eval_offline.py                     # -> results/offline.csv

# 4. downstream: полный прогон BiCB Algorithm 1 (на реальном периоде 5)
python eval_downstream.py GPMeta 3         # -> results/downstream_GPMeta_3adv.csv
python eval_downstream.py LightGBM 3
#    ... либо все сразу:
bash run_all_downstream.sh                 # -> results/downstream_*_3adv.csv

# 5. графики для презентации
python make_plots.py                       # -> plots/*.png
```

## Что честно, а что нет

- **Оценка** (revenue/cost/BR) — на реальных данных периода 5, их симулятором
  `env.simulate_ad_bidding`, их оптимизатором Algorithm 1. Меняется только
  cost-Time-Machine.
- **Обучение** всех наших кандидатов — на одном наборе (периоды 0-4, широкая
  α-сетка). Сравнение контролируемое: меняется только архитектура.
- Опубликованная модель BiCB (`cost_model.txt`) обучена авторами на узкой
  аугментации; в offline она показывается ТОЛЬКО как OOD-референс и не
  используется как baseline для выводов об архитектуре.

## Ключевой вопрос эксперимента

Offline бустинг точнее структурных моделей. Downstream-вопрос: переносится ли
это в выручку, или непрерывность (гладкость) cost(α) важнее точечной точности?
Ответ — в `results/downstream_*` и `plots/fig_mse_vs_revenue.png`.

## Снапшот

`snapshot_v1_gpmeta_downstream/` — первый (не полностью контролируемый)
результат, сохранён для истории; см. его `RESULT.md`.
