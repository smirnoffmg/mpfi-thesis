# Правки ноутбука omarelgabry/prudential-insurance-risk-predictions для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).

- Ввод: `../input/train.csv`, `test.csv` (ячейка 2) → обучающая и отложенная части общего разбиения
  (`train_part.csv`, `test_part.csv`). Вывод — `prudential.csv` в каталог из первого аргумента скрипта
  (`OUT = sys.argv[1]`), колонка `Response`.
- Пропущены ячейки 3–4 (печать `info` и график распределения `Response`); на модель и посылку они не влияют.
- Совместимость, без изменения логики: сняты импорты matplotlib и seaborn (только графики) и
  `from sklearn import cross_validation` (модуль удалён из scikit-learn, нигде не используется);
  `pd.set_option('future.infer_string', False)` — строки как `object`, как их читал pandas автора (иначе проверка
  `dtype == 'object'` ячейки 5 не находит `Product_Info_2`); четыре строки `df[f].fillna(..., inplace=True)`
  (ячейка 6) → `df[f] = df[f].fillna(...)`: в pandas 3 (copy-on-write) цепочечный `inplace` таблицу не меняет, старый
  pandas заполнял пропуски в ней.
- Seed: автор seed не задаёт (xgboost по умолчанию 0); шумовой запуск (`patches-noise.json`) добавляет в `params`
  `"seed": 1`. В настройках автора нет случайных шагов (ни subsample, ни colsample), поэтому оба запуска совпадают.
