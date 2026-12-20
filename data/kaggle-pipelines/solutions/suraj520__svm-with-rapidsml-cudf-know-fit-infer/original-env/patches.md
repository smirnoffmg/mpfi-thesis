# Правки ноутбука suraj520/svm-with-rapidsml-cudf-know-fit-infer для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1). `patches.json` — запуск
с seed автора, `patches-noise.json` — шумовой запуск; оба полные.

- Ввод и вывод: `/kaggle/input/forest-cover-type-prediction/train.csv`, `test.csv` → обучающая и отложенная части;
  посылка в `/work/out/`.
- Пропущены: ячейка 1 (SVG-схема из внешнего набора, только показ), 4 (установка пакетов, только `!`-команды),
  разведка и графики (9–12, 14, 18, 20, 22, 24, 42; в ячейке 20 ещё и `np.bool`, удалённый в numpy 1.24), лес на всех
  строках обучения ради графика важности признаков (44–46) — посылка его не использует; показ посылки (52).
  Из ячейки 6 сняты импорты matplotlib и seaborn.
- GPU: у Mac нет GPU и RAPIDS. cuML `LinearSVC` и `SVC` заменены одноимёнными классами scikit-learn с умолчаниями
  (те же, что в адаптере); `import cupy as cp` → `import numpy as cp` (`cp.asarray`, `cp.float32` те же);
  `cudf.DataFrame.from_pandas(...)`, `cudf.Series(...)`, `.to_pandas()` сняты — таблицы остаются pandas;
  `.to_arrow().to_numpy()` → `.to_numpy()`, `cp.asnumpy(...)` → `np.asarray(...)`. Снят импорт cuML `StandardScaler` и
  `accuracy_score`: в ячейке 6 их и так перекрывают импорты sklearn ниже, автор пользовался sklearn-версиями.
  Логика (разбиение, масштабирование, перебор ядер, выбор по `np.argmax`, дообучение на тех же 80 %) не менялась.
  Замена cuML на sklearn — не дрейф версий, а смена библиотеки; вынесена на проверку (REVIEW в `check.json`).
- Шум: автор фиксирует разбиение на обучение и валидацию `random_state=42` (ячейка 26), сами SVM детерминированы;
  шумовой запуск — `random_state=43`, остальное то же.
