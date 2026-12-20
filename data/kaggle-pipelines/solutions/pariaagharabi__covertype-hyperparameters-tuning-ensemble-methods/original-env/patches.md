# Правки ноутбука pariaagharabi/covertype-hyperparameters-tuning-ensemble-methods для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1). `patches.json` —
запуск с seed автора (лес ячейки 168, `random_state=42`), `patches-noise.json` — шумовой запуск: то же самое
и `random_state=43` у этого леса. Других отличий между файлами нет.

- Ввод и вывод: `../input` в `ls` ячейки 6, `train.csv` и `test.csv` ячейки 7 → обучающая и отложенная части
  общего разбиения (`/work/train_part.csv`, `/work/test_part.csv`); посылка ячейки 188 → `/work/out/`.
- Пропущены ячейки, которые только показывают или рисуют и ничего не передают в посылку: 9–16, 71, 72 (показ
  таблиц), 22, 26, 27, 30–66 (графики разведки; 26 считает корреляции только для показа в 27), 68 (цикл по строкам
  ради двух графиков), 173 (важность признаков yellowbrick), 175–181 (определение и рисование кривых обучения).
  С ними сняты импорты matplotlib, seaborn, `scikitplot.plotters.plot_learning_curve` (ячейка 175 всё равно
  переопределяет имя), `mlxtend.plotting.plot_learning_curves` (нигде не используется) и yellowbrick
  `FeatureImportances` (только ячейка 173). Все подборы, кросс-валидации и обучения моделей (ячейки 92–171, 183,
  185) оставлены.
- Ограничение ядер (машина общая): `n_jobs=-1` → `n_jobs=4` у четырёх GridSearchCV (ячейки 111, 124, 137, 150),
  поставлено до первого пробного запуска; `n_jobs=2` автора не тронуты. Пробный запуск на 2000 строк после
  остальных правок шёл с `user 233.51` при `real 36.19`: KNN считает расстояния в OpenMP на всех ядрах, а joblib
  даёт каждому из четырёх рабочих процессов по `12 // 4 = 3` потока. Поэтому в ячейку 6 добавлены
  `threadpool_limits(1)` (threadpoolctl) и `parallel_config(backend="loky", inner_max_num_threads=1)` (joblib ≥ 1.3:
  вызов без `with` ставит настройку глобально, лимит потоков в рабочих процессах loky). Число потоков меняет только
  порядок счёта, не логику.
- Совместимость, каждая — по ошибке запуска (журнал пробного запуска на 2000 строк):
  - ячейка 95: `StratifiedKFold(n_splits=3, random_state=42)` → без `random_state`.
    `ValueError: Setting a random_state has no effect since shuffle is False. You should leave random_state to its
    default (None), or set shuffle=True.` (scikit-learn 0.24+). Без `shuffle` seed и прежде ничего не делал, фолды те же.
  - ячейка 103: `LogisticRegression(..., solver="liblinear", ...)` обёрнута в `OneVsRestClassifier`.
    `ValueError: The 'liblinear' solver does not support multiclass classification (n_classes >= 3). Either use
    another solver or wrap the estimator in a OneVsRestClassifier to keep applying a one-versus-rest scheme.`
    Старый liblinear сам решал многоклассовую задачу «один против остальных»; правка — то, что предлагает сообщение.
    Модель печатает оценки и в посылку не идёт.
  - ячейка 155: из `DecisionTreeClassifier(...)` убран `min_impurity_split=2`.
    `TypeError: DecisionTreeClassifier.__init__() got an unexpected keyword argument 'min_impurity_split'`
    (параметр удалён в scikit-learn 1.0). При порогах impurity до 1 (Джини) старое дерево с этим параметром, по
    документации 0.2x, не делало ни одного разбиения (не проверено запуском старой версии); теперь оно растёт до
    `max_depth=8` и `min_samples_leaf=0.4`. Дерево только печатает оценки и в посылку не идёт.
- `inplace=True` в ноутбуке есть только у `drop` целой таблицы (ячейка 70), Copy-on-Write pandas 3 его не задевает.
