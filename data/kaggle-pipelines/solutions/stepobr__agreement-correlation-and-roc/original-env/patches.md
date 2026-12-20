# Правки скрипта stepobr/agreement-correlation-and-roc для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1,
hep_ml 0.8.0), из рабочего каталога с частями `tools/parts.py`.

- Ввод: `../input/training.csv`, `test.csv` → `train_part.csv`, `test_part.csv` — обучающая и отложенная части
  общего разбиения (20.10/2). В обеих частях есть `mass`: адаптер возвращает её в таблицу по `id` из
  `training.csv` для функции потерь UGradientBoostingClassifier; в признаки она не входит ни у автора, ни у адаптера.
- Вывод: посылка (строка 157: 0,4 · uGB + 0,4 · XGBoost + 0,2 · uGB) → `out/ub_rf_xgboost_submission.csv`.
- Снято: `import evaluation` (файл `../input/evaluation.py`), чтение `check_agreement.csv` и `check_correlation.csv`
  и их `add_features`, строка `train_eval` (по `min_ANNmuon`, которой нет в таблице соревнования, 12.10/12),
  блок проверок KS, CvM и усечённого AUC на обучающих строках (строки 115–154). Это диагностика на контрольных
  таблицах организаторов и печать, в посылку ничего не идёт. Случайный лес `rf1` оставлен: он обучается, как у
  автора, но в посылку не входит.
- Совместимость, логика та же: сняты `from sklearn.grid_search import GridSearchCV` и
  `from sklearn.cross_validation import *` (модули удалены из scikit-learn; из них ничего не используется,
  обращения — только в закомментированных строках). `silent` xgboost 3 игнорирует с предупреждением — оставлен.
- Шумовой запуск: `random_state=369` → `370` (UGradientBoostingClassifier), `"seed": 1` → `2` (xgboost);
  `random_state=1` леса `rf1` не менялся — лес в посылку не входит.
