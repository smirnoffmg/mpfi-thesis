# Правки ноутбука thoengb/predict-insurance-claims-severity-xgboost для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, xgboost 3.4.1).
`patches.json` — прогон с seed автора, `patches-noise.json` — шумовой прогон; файлы отличаются одной строкой `'seed': 1`.

- Ввод и вывод: `/kaggle/input/allstate-claims-severity/train.csv`, `test.csv` → обучающая и отложенная части
  (`/work/train_part.csv`, `/work/test_part.csv`); `sample_submission.csv` → колонка `id` отложенной части (автор
  берёт из файла только индекс и пишет в него `loss`); посылка `Result.csv` в `/work/out/`.
- Пропущена ячейка 12 (`sns.distplot` целевой переменной), из ячейки 0 сняты импорты seaborn и matplotlib: на модель
  не влияют. Ячейки перекрёстной проверки и сеток (27–30, 32–33, 35) оставлены: `xgb.cv` копирует `params`, итог
  сеток автор перебивает вручную в ячейках 31, 34, 36.
- Магия ноутбука: строка `    %time ` внутри цикла ячейки 35 (с отступом, `to_script.py` её не снимает) удалена.
- Совместимость (ошибка в пробном прогоне): `select_dtypes(np.object)` → `select_dtypes(object)` в ячейках 17 и 39
  (в numpy 2 псевдонима `np.object` нет; pandas 3 по `object` по-прежнему выбирает колонки str).
- Потоки: в `params` ячейки 23 добавлен `'nthread': 4` (у автора не задан); адаптер запускается с `CES_N_JOBS=4`.
- Шум: у автора seed бустера не задан (по умолчанию 0); в `patches-noise.json` в `params` добавлен `'seed': 1`.
  `random_state=43` разбиения ячейки 19 и `seed` в `xgb.cv` не меняются.
