# Правки скрипта kirubakumaresh/nominal-ordinal-syndrome для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).
`patches.json` — прогон автора, `patches-noise.json` — шумовой прогон; оба полные, пути через `/work/`.

- Ввод: `../input/train.csv`, `test.csv` (`index_col=0`, Id) → `/work/train_part.csv`, `/work/test_part.csv` —
  обучающая и отложенная части общего разбиения (20.10/2); первая колонка у обеих — Id, как у Kaggle.
- Вывод: посылка `xgboost_benchmark_kk.csv` → `/work/out/xgboost_benchmark_kk.csv`.
- Потоки: в `params` функции `xgboost_pred` добавлено `params["nthread"] = 4` (разрешённая правка: машину
  делят три агента). user/real по `/usr/bin/time -p`: 1,15 на прогоне на 10000 строк и 1,15 на полном прогоне —
  вложенных пулов нет.
- Совместимость: не понадобилась. xgboost 3.4.1 принимает `reg:linear` (предупреждение «deprecated in favor of
  reg:squarederror»), список пар параметров и позиционный `evals` (FutureWarning); `silent` не используется
  (предупреждение). Ошибок в прогонах не было, ни одна вычислительная строка не снята и не пропущена.
- `inplace=True` в скрипте — только `drop` колонок фрейма (строки 72, 78–86), не `fillna` на выбранной колонке;
  поведение pandas 3 Copy-on-Write его не меняет.
- Seed: автор seed не задаёт, все четыре бустера идут с seed xgboost по умолчанию (0); прогон автора оставляет
  умолчание (05.11 m). Шумовой прогон: `params["seed"] = 1` в той же функции (все четыре бустера).
- Скрипт — .py, ячеек нет; `tools/to_script.py` применяет замены к файлу целиком.
