# Правки ноутбука aditya1702/data-pipeline-186-features-bayes-optimized-lgb для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0),
из рабочей папки с `train_part.csv` и `test_part.csv` (tools/parts.py).

- Ввод: `../input/train.csv`, `test.csv` → `train_part.csv`, `test_part.csv` — обучающая и отложенная части
  по домохозяйствам (20.10/9); `sample_submission.csv` заменён пустой посылкой на строках отложенной части.
- Вывод: посылка в `out/Pipeline_Base_LGB.csv` (в имени файла у автора локальная оценка).
- Пропущена ячейка 4 (`train_orig.head()`, только показ).
- Совместимость, без изменения логики:
  - сняты импорты `sklearn.grid_search` (модуля больше нет), keras, xgboost, catboost, bayes_opt, seaborn,
    matplotlib — в выполняемом коде они не используются (поиск Байеса закомментирован автором);
  - `drop(..., 1)` → `drop(..., axis = 1)` (pandas 2+ не принимает ось позиционно; ячейки 5 и 12);
  - агрегаты по домохозяйству (ячейка 11) получают плоские имена `<колонка>_<статистика>` в том же порядке:
    pandas 3 не присоединяет двухуровневые колонки к плоской таблице (старый pandas делал из них кортежи
    с предупреждением), LightGBM 4 не принимает запятые и кавычки в именах признаков;
  - метрика автора (ячейка 13): `predictions.reshape(n_classes, -1)` → `predictions.T` — LightGBM 4 передаёт
    матрицу (n, классы), старый передавал плоский вектор по классам; при dart ранняя остановка в обеих
    версиях отключена, метрика на предсказания не влияет;
  - `early_stopping_rounds` → `callbacks=[lgb.early_stopping(400)]`, `verbose` из `fit_params` убран
    (LightGBM 4). `silent` оставлен: LightGBM 4 только предупреждает о неизвестном параметре.
- Шумовой запуск (`patches-noise.json`): то же плюс `random_state` LightGBM 0 → 1 и `random_state`
  `train_test_split` 0 → 1 (ячейки 12, 13).
