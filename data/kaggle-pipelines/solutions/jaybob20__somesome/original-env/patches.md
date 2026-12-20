# Правки ноутбука jaybob20/somesome для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0).
`patches.json` — запуск с семенами автора, `patches-noise.json` — шумовой запуск; оба файла полные.

- Ввод: `../input/train.csv`, `test.csv` → обучающая и отложенная части по домохозяйствам (20.10/9), `/work/train_part.csv`
  и `/work/test_part.csv`.
- Вывод: `submission.csv` → `/work/seed_a/submission.csv` (шумовой запуск — `/work/seed_b/`).
- Пропущена ячейка 27 (график важности признаков). Печать разведки (ячейки 3, 7, 9, 22) оставлена: на модель не влияет.
- Совместимость, без изменения логики:
  - сняты импорты seaborn и matplotlib и вызовы `sns.set`, `sns.set_palette` (только оформление графиков; пакетов в окружении нет);
  - `pd.set_option('future.infer_string', False)` — строки как `object`, как их читал pandas 2018 года;
  - `early_stopping_rounds=50, verbose=100` в `fit` → `callbacks=[lgb.early_stopping(50), lgb.log_evaluation(100)]` (LightGBM 4
    убрал эти аргументы `fit`; ошибка `TypeError: LGBMClassifier.fit() got an unexpected keyword argument 'early_stopping_rounds'`);
  - `metric='None'` → `metric='multi_logloss'`. Автор не передаёт `eval_metric`. В LightGBM 2.1.0–2.1.2 у
    `LGBMClassifier.fit` по умолчанию `eval_metric="logloss"`, для числа классов больше двух он становится `"multi_logloss"`
    и записывается поверх `params['metric']` (`sklearn.py`: `params['metric'] = eval_metric`; прочитано в исходниках sdist
    2.1.0, 2.1.1, 2.1.2 с PyPI, не запускалось), так что фолды автора останавливались по multi_logloss отложенного фолда.
    В LightGBM 4 умолчания `eval_metric` нет, `'None'` остаётся, и ранняя остановка падает:
    `ValueError: For early stopping, at least one dataset and eval metric is required for evaluation`. Версия LightGBM
    ядра не записана (в метаданных ноутбука Python 3.6.6, лето 2018); в 2.2.0 (18.09.2018) умолчание `eval_metric` уже `None` —
    не проверено, что ядро шло на 2.1.x. Та же правка в адаптере.
  - `silent=True` LightGBM 4 не знает и пропускает; в 2.1 он только глушил журнал (`verbose=0`), модель не меняет. Не правится.
- Семена: автор оставляет `random_state=None` (семена LightGBM по умолчанию, `feature_fraction_seed` 2 и др.) — в запуске
  автора так и оставлено; шумовой запуск: `random_state=None` → `random_state=1`. Семя фолдов 2018 не меняется. `n_jobs=4`
  стоит у автора.
