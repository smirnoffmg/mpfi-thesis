# Правки ноутбука jayahn0104/ordinal-classification-tune-sklearn-skorch для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1,
torch 2.15.0, skorch 1.4.0, tune-sklearn 0.5.0, ray 2.40.0, hyperopt 0.3.0), `HOME` — каталог в `/private/tmp`
(Ray Tune пишет журналы проб в `~/ray_results`; на модель это не влияет).

- Ввод: `/kaggle/input/.../train.csv`, `test.csv` → обучающая и отложенная части общего разбиения (20.10/2).
- Вывод: `submission.csv` → `<work>/seed_a/` (`patches.json`) и `<work>/seed_b/` (`patches-noise.json`).
- Пропущены: установка пакетов и распаковка (7, 10), графики пропусков, ANOVA и выбросов (16, 22–23, 42), поиск
  случайного леса (58: лес в стек ячейки 78 не входит; строка `rf_ordinal = ...` ячейки 78 снята, объект нигде
  не используется), сравнения по CV и их графики (65, 68–70, 73, 75), CSV с результатами CV (76). На посылку
  ячейки 78 они не влияют: каждая настройка TuneSearchCV сама сеет numpy (`random_state`), сеть сеется перед
  каждым обучением (ниже).
- Совместимость, без изменения логики: plotly заменён заглушкой (только графики, пакета нет в окружении);
  `loss='log'` → `'log_loss'` (переименован в scikit-learn 1.3); tune-sklearn 0.5.0 импортирует удалённый в
  Ray 2.x `ray.tune.search.skopt` (нужен только для `search_optimization='bayesian'`) — заглушка модуля, и
  передаёт `fit_params` в `cross_validate` (теперь `params`) — обёртка; Ray запускается в локальном режиме
  (`ray.init(local_mode=True, num_cpus=1)`), чтобы пробы шли в том же процессе и видели эти заглушки: при
  `n_trials` меньше 20 стартовых точек hyperopt все конфигурации — случайные выборки с заданным seed, порядок
  проб на выбор не влияет; `from tqdm import notebook` → `import tqdm as notebook` (виджеты Jupyter не нужны); `OMP_NUM_THREADS=1` до загрузки
  torch и xgboost — у каждого своя libomp, и на macOS вместе они падают (SIGSEGV) или зависают в многопоточном режиме.
  Те же правки — в адаптере.
- Seed (решение 01.11 (a)): автор не сеет torch — начальные веса сети и порядок батчей меняются от запуска к
  запуску. Перед каждым обучением сети в `OrdinalClassifier.fit` вставлено `torch.manual_seed(config['random_state'])`;
  адаптер делает то же (`SeededNet`) с seed модели.
- Шумовой запуск: `config['random_state']` 2022 → 2023 (все seed автора: IsolationForest, модели, TuneSearchCV,
  KFold стека, логистическая регрессия, torch).
