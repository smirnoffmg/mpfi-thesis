# Правки скрипта sjoly123/2-ridge-2-lgbm-modified-top-100 для E71

- Ввод: `../input/train.tsv` и `../input/test.tsv` заменены на обучающую часть и отложенную часть без цели в TSV;
  в отложенной части `train_id` переименован в `test_id`, как в тестовом файле соревнования.
- Вывод: файл посылки пишется в `/work/out/`.
- Окружение: Docker x86, Python 3.6, numpy 1.14.0, scipy 1.0.0, pandas 0.22.0, scikit-learn 0.19.1,
  LightGBM 2.1.0, Cython 0.27.3 (для `pyximport`), joblib 0.11 — версии до конца соревнования (февраль 2018).
- Шумовой запуск: seed моделей заменены (LightGBM `data_random_seed` 1→11 и 2→12, Ridge `random_state`
  101→102, у Ridge `sag` задан `random_state=7`, у автора он не задан), больше ничего.
