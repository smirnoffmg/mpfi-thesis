# Правки скрипта devinanzelmo/xgboost-benchmark-0-38019 для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).

- Ввод: `../input/train.csv`, `test.csv` → `/work/train_part.csv`, `/work/test_part.csv` (обучающая и отложенная
  части общего разбиения 20.10/2; `Id` — первая колонка, как в train.csv соревнования, `index_col=0` автора её и берёт).
- Вывод: `xgboost_benchmark.csv` → `/work/out/xgboost_benchmark.csv`.
- Ограничение потоков: `params["nthread"] = 4` (допустимая правка совместимости; машину делят другие прогоны).
  Смоук-прогон на 10000 строках: real 1,95 с, user 1,66 с — вложенных пулов нет.
- Правок совместимости нет: в прогонах только предупреждения, без ошибок — `reg:linear is now deprecated in favor of
  reg:squarederror` (цель работает как reg:squarederror), `Parameters: { "silent" } are not used`, `Pass evals as
  keyword args` (FutureWarning). Срез `labels[offset:]` у Series с целочисленным индексом `Id` в pandas 3.0.6
  позиционный (проверено пробой: `s[2:]` даёт позиции 2…), как у автора. Ячеек не пропущено.
- Seed: автор полагается на seed xgboost по умолчанию (0); прогон автора его не трогает (05.11 m).
  Шумовой прогон (`patches-noise.json`): `params["seed"] = 1`.
