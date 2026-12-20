# Правки скрипта phunter/gridsearchcv-with-feature-in-xgboost для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1), из рабочего
каталога с частями `tools/parts.py`.

- Ввод: `../input/training.csv`, `test.csv` → `train_part.csv`, `test_part.csv` — обучающая и отложенная части общего
  разбиения (20.10/2). В обеих частях есть `min_ANNmuon`: адаптер возвращает её в таблицу по `id` из `training.csv`, потому
  что автор строит по ней фолды поиска (`train_eval`, строки с `min_ANNmuon > 0.4`); в признаки она не входит ни у автора,
  ни у адаптера, на отложенной части её никто не читает.
- `../input/evaluation.py` → `evaluation.py` рабочего каталога: файл организаторов из репозитория
  yandexdataschool/flavours-of-physics-start (`evaluation.py`, ветка master), в Kaggle-данных соревнования его нет. Из него
  поиск берёт `roc_auc_truncated` как оценку фолдов. Совместимость: `auc(..., reorder=True)` → `auc(...)` (параметр удалён
  из scikit-learn; `fpr` из `roc_curve` и так упорядочен).
- Вывод: посылка → `out/xgboost_best_parameter_submission.csv`.
- Снято: чтение `check_agreement.csv` и `check_correlation.csv` и их `add_features`; блок проверок KS/CvM/усечённого AUC
  отключён (`test_agreement_ = False`). Это диагностика на контрольных таблицах организаторов и печать, в модель ничего не идёт.
- Совместимость, логика та же: `sklearn.cross_validation` и `sklearn.grid_search` → `sklearn.model_selection`;
  `StratifiedKFold(train_eval['signal'], n_folds=5, shuffle=True)` → `list(StratifiedKFold(n_splits=5, shuffle=True,
  random_state=0).split(train_eval, train_eval['signal']))` — как и старый объект, это позиции строк `train_eval`, которые
  поиск применяет к первым `len(train_eval)` строкам всей обучающей таблицы (ошибка автора сохранена);
  `max(clf.grid_scores_, ...)` → `clf.best_params_, clf.best_score_` (печать). `silent` xgboost 3 игнорирует с
  предупреждением — оставлен. Старый поиск усреднял оценки фолдов с весом по их размеру (`iid=True`), нынешний без весов —
  дрейф версий.
- Фолды автора перемешиваются без seed; по решению 01.11 (a) им дан seed: 0 в запуске автора (как у адаптера при seed 0).
- Шумовой запуск: `'seed': [1337]` → `[1338]` и `random_state=0` → `random_state=1` у фолдов (как у адаптера при seed 1);
  правка сделана sed по скрипту после `tools/to_script.py`.
