# Правки ноутбука nicapotato/lgbm-cv-tuning-and-seed-diversification для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0).
`/work/` — рабочий каталог сверки, при запуске заменяется на путь к нему, `/work/out/` — на каталог прогона
(`seed_a`, `seed_b`).

- Ввод: `../input/train.csv`, `test.csv` → обучающая и отложенная части общего разбиения (20.10/2), с тем же
  `index_col = "ID"`. Ветка `Home is True` (локальные пути автора) не исполняется и не тронута.
- Вывод: посылка `mean_sub_ep{}_sc{}.csv` (единственная) → `/work/out/`; имя файла автора сохранено.
- Пропущены ячейки 7 и 10 (`display` таблицы результатов) и 15 (пустая).
- Сняты только графики: импорты seaborn и matplotlib, `get_ipython().magic('matplotlib inline')`,
  `from IPython.display import display` (нужен лишь пропущенным ячейкам 7 и 10), в ячейке 13 — график важности
  признаков с `plt.savefig('lgbm_importances.png')` и тепловая карта корреляций прогнозов. Таблица важности
  признаков (`all_feature_importance_df`, `cols`, `best_features`) осталась, она на прогноз не влияет.
- Совместимость, без изменения логики: `early_stopping_rounds=75`, `verbose_eval` у `lgb.cv` → callbacks
  LightGBM 4 (`lgb.early_stopping(75)`, `lgb.log_evaluation(...)`); ключи истории `'rmse-mean'`, `'rmse-stdv'` →
  `'valid rmse-mean'`, `'valid rmse-stdv'` (LightGBM 4 добавляет имя набора); `verbose_eval=200` у `lgb.train`
  снят (без валидационных наборов он ничего не печатал); `results.append({...}, ignore_index=True)` →
  `pd.concat([results, pd.DataFrame([{...}])], ignore_index=True)` (`DataFrame.append` удалён в pandas 2). Строки
  таблицы по-прежнему держат ссылку на один и тот же словарь `lgbm_params`, поэтому, как у автора, «лучшие параметры»
  ячейки 12 несут последний learning rate цикла (0,008), а из лучшей строки берётся только число раундов.
- Seed: у автора все случайные шаги уже с seed (фолды `lgb.cv` — 23, финальные модели — 27, 22, 300, 401;
  бустеры кросс-валидации — умолчания LightGBM), правок по 01.11 (a) не нужно.
- Шумовой запуск (`patches-noise.json`): в `lgbm_params` добавлен `'seed': 1` (бустеры кросс-валидации), seed фолдов
  обоих `lgb.cv` 23 → 24, `all_seeds` → `[28,23,301,402]`. Это тот же запуск, что адаптер при seed модели 1; seed 0
  адаптера совпадает с запуском автора.
