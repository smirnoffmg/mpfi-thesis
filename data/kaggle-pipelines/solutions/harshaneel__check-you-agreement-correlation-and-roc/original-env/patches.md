# Правки скрипта harshaneel/check-you-agreement-correlation-and-roc для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).
Два файла правок, каждый полный: `patches.json` — запуск с seed автора, `patches-noise.json` — шумовой запуск.

- Ввод: `../input/training.csv` → `/work/training.csv`, `../input/test.csv` → `/work/test_part.csv` (отложенная
  часть общего разбиения), `check_agreement.csv` и `check_correlation.csv` → `/work/`, `sys.path` → `/work/`
  (там лежит `evaluation.py`).
- Входные файлы автора собирает `build_inputs.py WORKDIR` из вывода `tools/parts.py`: в `training.csv` к обучающей
  части по `id` возвращены колонки только обучающей таблицы `production`, `mass`, `min_ANNmuon` (12.10/12) из
  `training.csv` Kaggle, в порядке колонок Kaggle — автор берёт признаки срезом `train.columns[1:-5]` (строка 30) и
  `min_ANNmuon` для печатаемого AUC (строки 27, 64–68); в модель они не попадают. `check_agreement.csv` и
  `check_correlation.csv` — файлы соревнования целиком. `evaluation.py` — модуль соревнования
  (github.com/yandexdataschool/flavours-of-physics-start, master), лежит здесь без изменений; на Kaggle он был в
  `../input`. Всё это нужно только печати KS, CvM и AUC, не посылке.
- Вывод: посылка в `/work/seed_a/rf_xgboost_submission.csv` (шумовой запуск — `/work/seed_b/`),
  `float_format='%.17g'`.
- Потоки: `n_jobs=-1` → `n_jobs=4` у RandomForestClassifier, в параметры xgboost добавлен `"nthread": 4`
  (три агента делят 12 ядер). Прогон на 10 000 строк: user 37,4 с при real 13,4 с; полные прогоны — user 150,9 /
  real 44,0 и 154,6 / 44,3 (отношение 3,4–3,5, вложенных пулов нет).
- Совместимость (20.10/7), после ошибки первого пробного прогона: `evaluation.roc_auc_truncated` зовёт
  `auc(fpr, tpr, reorder=True)`, scikit-learn 1.9 падает с `TypeError: got an unexpected keyword argument 'reorder'`
  (лог пробного прогона, строка `evaluation.py", line 129, in roc_auc_truncated`). После `import evaluation`
  `evaluation.auc` подменён обёрткой без `reorder`. Старый `reorder=True` сортировал точки по x (не проверено
  запуском); `fpr` из `roc_curve` уже не убывает, так что печатаемый AUC от этого не зависит. В посылку не идёт.
- Ничего не пропущено: проверки KS, CvM и AUC (строки 48–68) выполняются, как у автора.
- `"silent": 1` xgboost 3 игнорирует с предупреждением; оставлено.
- Шумовой запуск: `random_state=1` → 2 у леса и `"seed": 1` → 2 у xgboost.
