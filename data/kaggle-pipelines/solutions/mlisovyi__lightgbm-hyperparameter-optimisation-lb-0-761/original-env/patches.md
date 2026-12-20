# Правки ноутбука mlisovyi/lightgbm-hyperparameter-optimisation-lb-0-761 для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0).

- Ввод: `PATH` → `/private/tmp/mlisovyi/work/`, `application_train.csv`, `application_test.csv` → обучающая и
  отложенная части общего разбиения (`tools/parts.py`).
- Вывод: `submission.csv` — в каталог `$OUT`.
- Пропущены ячейки 31–33 и 37 (подбор `scale_pos_weight` сеткой: только печать, итоговая модель берёт вес 1 по
  умолчанию) и 41 (график важности признаков); случайный поиск (ячейка 28) автор закомментировал сам.
- Совместимость, без изменения логики: `pd.set_option('future.infer_string', False)` — строки как `object`, как их
  читал pandas 2018 года (иначе `col_type != object` в `reduce_mem_usage` не находит текстовых колонок); снят
  `keep_date_col=True` (удалён в pandas 3; при `parse_dates=True` без индекса он ничего не делал); сняты импорты
  matplotlib, seaborn и `plt.xkcd()` (только графики); `early_stopping_rounds` и `verbose` из `fit_params` → callbacks
  LightGBM 4 `early_stopping(30)`, `log_evaluation(100)` в вызове `fit` ячейки 39; в LightGBM подаётся матрица без
  имён (`to_numpy(dtype=float)`: LightGBM 4 не принимает JSON-символы в именах признаков, «Spouse, partner»).
  `silent=True` оставлен: LightGBM 4 только предупреждает о неизвестном параметре.
- Шумовой запуск (`patches-noise.json`): `random_state=314` модели → `1`; разбиение 80/20 (`random_state=314`) то же.
