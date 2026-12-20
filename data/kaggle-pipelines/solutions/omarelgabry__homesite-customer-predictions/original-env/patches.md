# Правки ноутбука omarelgabry/homesite-customer-predictions для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).
Два файла правок, каждый полный: `patches.json` — запуск автора (seed xgboost по умолчанию, 0),
`patches-noise.json` — шумовой запуск (то же плюс `"seed": 1` в `params`). Пути — заглушка `/work/`.

- Ввод: `../input/train.csv`, `../input/test.csv` → `/work/train_part.csv`, `/work/test_part.csv` (обучающая и
  отложенная части общего разбиения, 20.10/2).
- Вывод: `homesite.csv` → `/work/out/homesite.csv`, с `float_format='%.17g'` (вероятности без потери знаков).
- Пропущены ячейки 2 (`info()`, только печать) и 5–7 (графики `countplot`; ничего из них не идёт в посылку);
  вместе с ними снят импорт matplotlib и seaborn и `sns.set_style` (ячейка 0). `homesite_df.head()` ячейки 1 оставлен
  (в скрипте ничего не делает). Неиспользуемые импорты других моделей sklearn оставлены.
- Потоки: в `params` ячейки 11 добавлен `"nthread": 4` (разрешённая правка, на результат hist не влияет).
  Вложенных пулов нет: user/real полного запуска 4,74/3,83 с.
- Совместимость (20.10/7): `pd.set_option('future.infer_string', False)` после `import pandas as pd` — строки как
  `object`, как их читал pandas автора. Ошибка, которая её потребовала (дымовой прогон на 10000 строк):
  `TypeError: Invalid value '-1' for dtype 'str'. Value should be a string or missing value, got 'int' instead.`
  в `homesite_df.fillna(-1, inplace=True)` (ячейка 8). Без правки ячейка 9 к тому же пропустила бы строковые
  колонки (`dtype=='object'` ложно для `str`).
- Seed (05.11 m): автор полагается на seed xgboost по умолчанию (0) — запуск автора его сохраняет; шумовой запуск —
  `"seed": 1`. Подвыборок нет (subsample и colsample по умолчанию 1), поэтому seed ничего не меняет: оба запуска
  совпадают до последнего бита.
