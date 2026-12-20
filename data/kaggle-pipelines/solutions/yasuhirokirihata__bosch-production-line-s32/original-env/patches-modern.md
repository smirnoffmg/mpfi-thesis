# Правки ноутбука yasuhirokirihata/bosch-production-line-s32 для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0) из рабочей
папки, где лежат `input/` и `out/`.

- Ввод: `../input/bosch-production-line-performance/{train,test}_{categorical,numeric,date}.csv.zip` → `input/*.csv`,
  собранные из общей обучающей части и отложенной (`tools/parts.py`) для тех же Id и в том же порядке; в каждом файле
  только Id и колонки, которые автор читает (`usecols` ячеек 7 и 17), в `train_numeric` ещё `Response`. `nrows=300000`
  оставлен: он покрывает все 80000 строк обучающей части.
- Вывод: посылка в `out/submission.csv`; рядом `out/proba.csv` — вероятности модели по кускам теста ячейки 17
  (список `all_proba`) для сверки по AUC.
- Пропущены ячейки 18–22 (замер времени, `sys.exit()`, график MCC) и 24 (перекодировка всего test_categorical в файл):
  на модель не влияют.
- Совместимость: сняты импорты seaborn, matplotlib и plotly (только графики); `evals_result=evals_result` →
  `callbacks=[lgbm.record_evaluation(evals_result)]` (ключ убран в LightGBM 4, запись истории модель не меняет).
- Шумовой запуск: `"seed":134` → `"seed":135`.
