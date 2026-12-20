# Правки ноутбука funxexcel/don-t-get-kicked-pipeline-improved для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, numpy 2.5.3).
`patches.json` — прогон с сидом автора (0), `patches-noise.json` — шумовой прогон (11); файлы отличаются
только сидами и папкой вывода.

- Ввод: `../input/DontGetKicked/training.csv`, `test.csv` → `/work/train_part.csv`, `/work/test_part.csv`
  (обучающая и отложенная части общего разбиения, `tools/parts.py`).
- Вывод: `AllSub.to_csv(...)` (ячейка 40) → `/work/seed_a/` (`/work/seed_b/` в шумовом); в тот же файл дописана
  колонка `proba` = `test_pred` из ячейки 37 (вероятность до порога 0,09 ячейки 39) для сверки по AUC.
  Колонка `IsBadBuy` (метки по порогу автора) остаётся как у автора.
- Потоки (разрешённая правка): `RandomizedSearchCV(..., n_jobs = -1)` → `n_jobs = 4` (ячейка 27); лес внутри
  остаётся с `n_jobs` по умолчанию (один поток). Проверка: user/real 2,7 на пробном прогоне (10000 строк),
  2,4 и 2,4 на полных прогонах — вложенных пулов нет.
- Сиды (01.11 a): поиск и лес у автора без сида; `RandomizedSearchCV(random_state = 0)` и
  `RandomForestClassifier(..., random_state = 0)` в прогоне автора, 11 и 11 в шумовом. Сид разбиения автора
  `train_test_split(random_state=0)` (ячейка 19) не меняется.
- Совместимость, по ошибкам первого пробного прогона (`smoke/smoke.log`):
  - `max_features = ['auto', 'sqrt']` → `['sqrt', 'sqrt']` (ячейка 25). Ошибка:
    `InvalidParameterError: The 'max_features' parameter of RandomForestClassifier must be ... a str among
    {'log2', 'sqrt'} or None. Got 'auto' instead.` (10 из 15 подгонок поиска упали, их оценка nan). По
    документации scikit-learn (Context7, `RandomForestClassifier`): «The default of `max_features` changed from
    "auto" to "sqrt"» в 1.1 — для классификатора 'auto' означало sqrt(n_features). Размер сетки тот же (400),
    поэтому `ParameterSampler` берёт те же номера кандидатов.
  - `dtype=np.float` → `dtype=float` в `gini` (ячейка 33). Ошибка: `AttributeError: module 'numpy' has no
    attribute 'float'.` (печать Gini, ячейка 35, после модели и до посылки). numpy сам называет замену
    равносильной.
- Ячейки не пропускались: `train.head()`, вывод списков и `best_estimator_` (ячейки 5, 17, 18, 29) в скрипте
  ничего не печатают; печать F1 и Gini на разбиении автора (ячейки 31–35) выполняется.
- Проверка `inplace=True`: в ноутбуке нет. Множеств и обхода хэш-упорядоченных структур нет.
