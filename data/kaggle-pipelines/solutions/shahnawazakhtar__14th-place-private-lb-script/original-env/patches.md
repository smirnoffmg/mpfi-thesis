# Правки скрипта shahnawazakhtar/14th-place-private-lb-script для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).
`patches.json` — запуск с seed автора, `patches-noise.json` — шумовой запуск; каждый файл полный, пути — заглушка
`/work/`, которая один раз заменяется рабочей папкой.

- Ввод: `../input/train.csv`, `../input/test.csv` → обучающая часть и отложенная часть без цели (`/work/`);
  листинг `ls ../input` (стр. 21) смотрит в `/work/`.
- Вывод: `submission.csv` (стр. 132) → `/work/out/submission.csv`.
- Потоки: у `xgb.XGBClassifier` (стр. 123) добавлен `n_jobs=4` (имя параметра потоков в sklearn-обёртке xgboost;
  то же, что `nthread`) — разрешённая правка, общий Mac. GradientBoostingClassifier однопоточный, правки нет.
  Ограничение поставлено до первого пробного прогона.
- Совместимость, по ошибкам пробных прогонов на срезе 2000 строк:
  - `from sklearn.cross_validation import StratifiedKFold` и `cross_val_score`, `KFold` → `sklearn.model_selection`
    (модуль удалён в scikit-learn 0.20). Ошибка: `ModuleNotFoundError: No module named 'sklearn.cross_validation'`
    (лог smoke1, стр. 8 скрипта). StratifiedKFold и cross_val_score импортированы, но не используются.
  - `KFold(train.shape[0], n_folds=10)` → `KFold(n_splits=10)`, цикл `for ... in kf` → `kf.split(train)`.
    Ошибка: `TypeError: KFold.__init__() got an unexpected keyword argument 'n_folds'` (лог smoke2, стр. 118).
    Фолды те же: оба KFold без перемешивания режут строки подряд, первые n mod 10 фолдов на строку длиннее.
- Пропущенных ячеек и строк нет (скрипт).
- Шумовой запуск (`patches-noise.json`): `GradientBoostingClassifier(random_state=1729)` → 1730 в обоих раундах
  отбора (стр. 71, 104); у XGBClassifier, где автор оставил seed xgboost по умолчанию (0), добавлен `random_state=1`.
