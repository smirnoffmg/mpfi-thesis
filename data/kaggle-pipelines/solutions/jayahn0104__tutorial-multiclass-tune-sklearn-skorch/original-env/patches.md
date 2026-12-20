# Правки ноутбука jayahn0104/tutorial-multiclass-tune-sklearn-skorch для E71 (20.10/7) — ЧЕРНОВИК

Перенос остановлен по правилу двух часов (check.json, e70.status "failed"): пробный прогон оригинала на 2000 строках
не дошёл до конца подбора MLP за 12 мин. Полных прогонов не было, сверки E71 нет.

Окружение: окружение адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1, torch 2.15.0,
skorch 1.4.0, tune-sklearn 0.5.0, ray 2.40.0, hyperopt 0.3.0). Логи — в
`/private/tmp/ces-jayahn0104__tutorial-multiclass-tune-sklearn-skorch/` (сохранены, раз перенос failed).

Файлы: `patches.json` — прогон с seed автора; `patches-noise.json` — шумовой прогон (то же плюс
`config['random_state']` 2022 → 2023, seed фолдов `KFold` в ячейках 58, 62, 67 оставлен 2022, `torch.manual_seed(2023)`;
автор torch не сидирует, в прогоне автора по 05.11 (m) torch остаётся на seed по умолчанию).

- Ввод и вывод: `/kaggle/input/forest-cover-type-prediction/{train,test}.csv` → `/work/train_part.csv`,
  `/work/test_part.csv`; `best_cv_results.csv` и `subission.csv` → `/work/out/` (посылка — `submission.csv`).
- Пропущены ячейки только с графиками: 31, 54, 59, 64; из ячеек 30, 41, 43, 45, 47, 49, 52 сняты строки plotly
  (`px.histogram`/`px.parallel_coordinates`, `fig.show()`); plotly в окружении нет, на посылку графики не влияют.
- Ограничение потоков (разрешённая правка): IsolationForest `n_jobs=-1` → 4 (ячейка 28); базовые
  `RandomForestClassifier(n_jobs=4)` и `XGBClassifier(n_jobs=4)` в подборах (ячейки 45, 47); переобучения леса и
  XGBoost в ячейках 58, 62, 67 получают `n_jobs: 4` через строку лучших параметров (ячейки 45, 47).
  Проверка user/real на пробном прогоне: user 739 с при real ≈ 738 с (вложенных пулов нет).
- Окружение (ячейка 4): `os.environ['OMP_NUM_THREADS'] = '1'` до импорта torch и xgboost — на этом Mac каждая
  библиотека грузит свой libomp (segfault или зависание, прогон предыдущего агента, 05.11);
  `ray.init(local_mode=True, num_cpus=1, include_dashboard=False, _temp_dir='/private/tmp/r554')` — путь сокета Ray
  ограничен 103 байтами, под рабочим каталогом Ray не стартует (`smoke.log`: `OSError: ... AF_UNIX path length cannot
  exceed 103 bytes`).
- Совместимость (20.10/7), каждая — по ошибке прогона:
  - `tune_sklearn` 0.5.0 (последний выпуск) импортирует `ray.tune.search.skopt.SkOptSearch`, которого в Ray 2.40 нет
    (`smoke1.log`, строка 10: `ModuleNotFoundError: No module named 'ray.tune.search.skopt'`); Ray с этим модулем
    (≤ 2.10) не имеет колёс cp312 для macOS arm64 (проверено `uv pip install --dry-run`: 2.9.3, 2.10.0, 2.30.0 —
    без cp312; 2.31 и новее ставятся), а `ces env` требует Python ≥ 3.12 (mpfi, masters-scripts: сборка окружения на
    3.11 упала, `env3.log`). В ячейку 4 добавлен модуль-заглушка `ray.tune.search.skopt` с пустым классом
    `SkOptSearch`: его использует только `search_optimization='bayesian'`, автор берёт `'hyperopt'`.
  - `tune_sklearn` вызывает `cross_validate(fit_params=...)`; scikit-learn 1.6 переименовал параметр в `params`
    (`smoke2.log`, строка 121: `TypeError: got an unexpected keyword argument 'fit_params'`). В ячейку 4 добавлена
    обёртка `tune_sklearn._trainable.cross_validate`, передающая `fit_params` как `params`.
  - `SGDClassifier(loss='log')` → `'log_loss'` (ячейка 41; scikit-learn 1.3; отладочный прогон с
    `error_score='raise'`, `dbg1.log`, строка 122: `The 'loss' parameter of SGDClassifier must be ... Got 'log'
    instead`). Без отладки ошибка скрыта: все испытания дают nan и `ValueError: Couldn't obtain best config`
    (`smoke3.log`).
  - `RandomForestClassifier(max_features='auto')` → `'sqrt'` (ячейка 45; scikit-learn 1.3 убрал `'auto'`, который у
    классификатора означал `'sqrt'`; `dbg2.log`, строка 1047: `The 'max_features' parameter of RandomForestClassifier
    must be ... Got 'auto' instead`).
  - Ожидаемые, но не встреченные (прогон не дошёл): `DataFrame.append` в ячейках 58 и 62 (удалён в pandas 2),
    `tqdm.notebook` без ipywidgets — не проверено, правок нет.
- Отладочный флаг `error_score='raise'` вносился только в одноразовую копию сценария и в файлы правок не входит.
