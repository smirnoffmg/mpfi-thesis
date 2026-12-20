# Правки ноутбука yeonseokcho/santander-customer-satisfaction-mlpclassifier для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1); скрипт — из
`patches.json` (`tools/to_script.py`), запуск из `seed_a/` рабочего каталога, `OMP_NUM_THREADS=2`.

- Ввод: `../input/santander-customer-satisfaction/train.csv`, `test.csv` → `../train_part.csv`, `../test_part.csv`
  (обучающая и отложенная части общего разбиения, 20.10/2).
- Вывод: в посылку (ячейка 92, `submission.csv`) рядом с метками `mlp.predict` автора добавлена колонка `proba` —
  `mlp.predict_proba(test_selected_st)[:, 1]` той же модели на тех же признаках, для сверки по AUC.
- Пропущены: info, пропуски и графики missingno (4–6, 8, 41, 44, 85, 87); обучение и оценка первых двух MLP на всех
  369 колонках (20–21, 24–26, 28–33) и малой MLP (65–70) — их модели перезаписываются ячейкой 72 до посылки;
  кривая потерь, матрицы ошибок, отчёты и AUC по меткам последней MLP (73–77) — только показ. Из ячейки 1 сняты
  импорты seaborn и matplotlib (`%matplotlib inline` снимает `to_script.py`).
- Совместимость: правок не понадобилось — `apply` с обрезанными колонками, `fillna(inplace=True)` и
  `train_target[tr_idx]` работают в pandas 3 как писал автор.
- Все случайные шаги автора с seed (KFold 2309, MLP 2210); несидированных шагов нет.
- Шумовой запуск (`patches-noise.json`): `random_state=2210` MLP ячейки 72 → 2211; seed фолдов 2309 не тронут, как в
  адаптере.
