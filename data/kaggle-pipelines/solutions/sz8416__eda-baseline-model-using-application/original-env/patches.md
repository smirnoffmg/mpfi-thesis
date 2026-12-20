# Правки ноутбука sz8416/eda-baseline-model-using-application для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0).

- Ввод: `application_train.csv`, `application_test.csv` (ячейки 64 и 95) → обучающая и отложенная части общего
  разбиения (`tools/parts.py`) в `/private/tmp/sz8416/work/`.
- Вывод: `only_application_pred.csv` — в каталог `$OUT` (добавлен `import os`).
- Пропущены ячейки 5–62 (чтение побочных таблиц, которыми модель не пользуется, просмотр данных и графики) и 93
  (график важности признаков); оставлены 4, 64, 66, 67, 69, 71, 74–86, 88–91, 95.
- Совместимость, без изменения логики: `pd.set_option('future.infer_string', False)` — строки как `object`, как их
  читал pandas 2018 года (иначе `dtypes == 'object'` в `label_encoder` не находит текстовых колонок); сняты импорты
  matplotlib, seaborn и `sns.color_palette()` (только графики); из импорта ячейки 64 снят `MICEImputer` (удалён из
  scikit-learn, используется только в закомментированной ячейке 71); у `StratifiedKFold(n_splits=5, random_state=6)`
  снят `random_state` (без `shuffle` старый scikit-learn его не использовал, новый отказывается);
  `verbose_eval=100` → callback `lgb.log_evaluation(100)`, `categorical_feature` снят из вызова `lgb.train`
  (LightGBM 4 принимает его только в `Dataset`, где автор его уже передал).
- Сид (решение 01.11a): автор не задаёт seed LightGBM, а `feature_fraction` 0,8 выбирает колонки случайно;
  в `param` добавлен `'seed'` из переменной `LGB_SEED`: 0 — запуск автора, 1 — шумовой запуск.
- Потоки LightGBM — по умолчанию автора (все ядра); адаптер — `CES_N_JOBS=4`.
