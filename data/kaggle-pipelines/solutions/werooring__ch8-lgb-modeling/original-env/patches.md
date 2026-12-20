# Правки ноутбука werooring/ch8-lgb-modeling для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0,
bayesian-optimization 3.4.0). `patches.json` — запуск с seed автора, `patches-noise.json` — шумовой запуск;
оба файла полные, пути через заглушку `/work/`.

- Ввод (ячейка 2): `train.csv`, `test.csv` → `/work/train_part.csv` и `/work/test_part.csv` (обучающая и
  отложенная части общего разбиения, `index_col='id'` как у автора); `sample_submission.csv` для отложенной
  части нет, вместо него `pd.DataFrame(index=test.index)` — та же таблица с индексом `id` в порядке test.
- Вывод (ячейка 41): посылка в `/work/seed_a/submission.csv` (шумовой запуск — `/work/seed_b/`),
  `float_format='%.17g'`, чтобы вероятности читались без потери знаков.
- Ограничение потоков: в `fixed_params` (ячейка 26) добавлено `'num_threads': 4` (разрешённая правка; на Mac
  работают три агента). Проверка пула: дымовой прогон 10 000 строк — real 8,02 с, user 11,69 с (1,46);
  полный прогон — real 64,55 с, user 130,53 с (2,0): вложенных пулов нет.
- Пропущены ячейки 12 и 14: только показывают `mix_ind` и список имён счётчиков, в посылку ничего не дают.
- Совместимость (20.10/7), после ошибки первого дымового прогона, строка 17 его журнала:
  `TypeError: train() got an unexpected keyword argument 'early_stopping_rounds'` (LightGBM 4 убрал
  `early_stopping_rounds` и `verbose_eval` из `lgb.train`). В ячейке 28 →
  `callbacks=[lgb.early_stopping(300, verbose=False)]`, в ячейке 38 →
  `callbacks=[lgb.early_stopping(300), lgb.log_evaluation(100)]`. Остановка по-прежнему по обеим метрикам
  (binary_logloss по умолчанию и gini автора), `predict` берёт лучшую итерацию — поведение текущего LightGBM.
- Шумовой запуск: `BayesianOptimization(..., random_state=0)` → 1, `'random_state': 1991` бустера → 1992
  (отображение «seed автора + s», как в адаптере). Разбиение поиска (`random_state=0`, ячейка 24) и фолды
  (`random_state=1991`, ячейка 38) автор зафиксировал сам — они не меняются.
- Других правок нет: `inplace=True` в ноутбуке не встречается; предупреждений pandas в журналах нет.
