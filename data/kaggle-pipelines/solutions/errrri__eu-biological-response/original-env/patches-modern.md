# Правки ноутбука errrri/eu-biological-response для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, lightgbm 4.7.0).

- Ввод и вывод: `/kaggle/input/bioresponse/train.csv`, `test.csv` → обучающая и отложенная части (закомментированное
  чтение в ячейке 25 не тронуто); посылка в `/work/out/`; рядом пишутся вероятности `proba.csv`
  (`model.predict_proba`) для сверки по AUC — автор посылает метки `predict`.
- Пропущены: графики (10, 22) и всё после посылки (40–78: гистограммы, тепловые карты, KMeans, MinMax и PCA) — на
  посылку не влияют. Из ячейки 1 сняты matplotlib, seaborn и `FontProperties`; `display` — заглушка вне Jupyter.
- Совместимость: `early_stopping_rounds=100, verbose=10` в `fit` → `callbacks=[lgb.early_stopping(100),
  lgb.log_evaluation(10)]` (LightGBM 4 убрал эти аргументы).
- Шум: `random_state` в `params` 123 → 124 для второго прогона (seed фолдов 123 не тронут, как в адаптере).
  Запуск с `OMP_NUM_THREADS=2`.
- Посылку строит модель последнего фолда цикла ячейки 20 (21.10/1: другой посылки в ноутбуке нет).
