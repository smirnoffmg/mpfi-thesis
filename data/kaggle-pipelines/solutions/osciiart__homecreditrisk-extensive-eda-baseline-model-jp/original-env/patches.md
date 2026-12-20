# Правки ноутбука osciiart/homecreditrisk-extensive-eda-baseline-model-jp для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0).

- Ввод и вывод: `path` → `/work/`, `application_test.csv` оттуда же, посылка в `/work/out/`. Таблицы заявок —
  обучающая и отложенная части общего разбиения (только колонки `application_train.csv`); побочные таблицы
  `previous_application` и `bureau` — строки клиентов из обеих частей (как в адаптере): средние по клиенту от этого
  не меняются. При запуске на Mac префикс `/work/` заменён на каталог с этими файлами, `/work/out/` — на `seed_a/`
  и `seed_b/`.
- Пропущены ячейки разведки и графиков (6–48, 60–66), чтение `bureau_balance`, `credit_card_balance`,
  `POS_CASH_balance` и `installments_payments` (ячейки 52, 54, 56, 68: ни один признак их не использует) и важность
  признаков (ячейка 80); оставлены 2, 4, 50, 58, 70, 72, 74, 76, 78, 82, 83.
- Совместимость, без изменения логики: сняты импорты plotly, wordcloud, seaborn, matplotlib и `init_notebook_mode`
  (только графики); `dtype == 'object'` дополнено строковым типом pandas 3; `groupby(...).mean()` →
  `mean(numeric_only=True)` (старый pandas сам отбрасывал строковые колонки); `early_stopping_rounds`,
  `verbose_eval` → callbacks LightGBM 4; в LightGBM подаётся матрица без имён (LightGBM 4 не принимает JSON-символы
  в именах признаков).
- Запуск автора — без seed (умолчания LightGBM). Шумовой запуск: в `params` добавлен `'seed': 1`.
