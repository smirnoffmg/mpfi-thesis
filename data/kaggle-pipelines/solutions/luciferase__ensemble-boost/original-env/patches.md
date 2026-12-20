# Правки скрипта luciferase/ensemble-boost для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1,
hep_ml 0.8.0). `patches.json` — запуск с seed автора, `patches-noise.json` — шумовой запуск; оба полные.

- Входные файлы автора строит `build_inputs.py WORK` (после `tools/parts.py`):
  - `train_full.csv` — обучающая часть с возвращёнными по `id` колонками `production`, `mass`, `min_ANNmuon`
    из `training.csv` соревнования (рамка их убирает, 12.10/12; значения соединяются как текст). `mass` нужна
    UGradientBoostingClassifier (строка 82), `min_ANNmuon` — печатаемому AUC (строка 59); посылка XGBoost,
    которая переносится, ни одной из них не пользуется.
  - `check_agreement.csv`, `check_correlation.csv` — из архивов соревнования (только печать KS).
  - `evaluation.py` — модуль метрик соревнования (`../input/evaluation.py` на Kaggle) из стартового набора
    организаторов (yandexdataschool/flavours-of-physics-start, единственный коммит b38eec2, sha256 в
    скрипте). Что копия Kaggle совпадает с ним побайтно — не проверено. Совместимость: убран аргумент
    `reorder=True` у `sklearn.metrics.auc` (удалён в scikit-learn 0.22; `fpr` из `roc_curve` и так
    упорядочен), влияет только на печать.
- Ввод: `sys.path.append('../input')` → `/work/`; `training.csv` → `/work/train_full.csv`, `test.csv` →
  `/work/test_part.csv` (отложенная часть без цели), `check_*.csv` → `/work/`.
- Вывод: `xgboost_submission.csv` → `/work/seed_a/` (шум: `/work/seed_b/`), `ub_xgboost_submission.csv` →
  `/work/ub_a/` (шум: `/work/ub_b/`), чтобы в папке сравнения лежала одна посылка XGBoost (21.10/1).
- Потоки: у RandomForestClassifier `n_jobs=-1` → `n_jobs=4`; xgboost у автора уже `nthread: 4`; hep_ml
  однопоточный.
- Совместимость, без изменения логики (каждая — по ошибке запуска):
  - `from sklearn.grid_search import GridSearchCV` → `sklearn.model_selection` (модуль удалён);
  - `from sklearn.cross_validation import *` → явный импорт `KFold, StratifiedKFold, cross_val_score,
    train_test_split` из `sklearn.model_selection` (модуль удалён; `import *` из `model_selection` падает на
    экспериментальном `HalvingGridSearchCV`; из импортированного скрипт ничего не использует, всё — в
    комментариях);
  - `class_weight = "subsample"` → `"balanced_subsample"` (новое имя того же режима; старое отвергается).
    Совпадение весов старого `"subsample"` (эвристика `"auto"`) с `"balanced_subsample"` не проверено;
    лес rf1 в переносимую посылку не входит.
- Ничего не пропущено: лес, UGradientBoosting, проверки KS и AUC выполняются, как у автора.
  xgboost 3 предупреждает, что параметр `silent` не используется; оставлен, как в адаптере.
- Шумовой запуск: `"seed": 1` → `2` в параметрах XGBoost (единственная модель посылки); seed леса (1) и
  UGradientBoosting (369) не меняются — они на посылку не влияют.
