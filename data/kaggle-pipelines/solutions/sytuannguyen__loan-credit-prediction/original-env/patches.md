# Правки ноутбука sytuannguyen/loan-credit-prediction для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0).

- Ввод и вывод: `/kaggle/input/GiveMeSomeCredit/cs-training.csv`, `cs-test.csv` → обучающая и отложенная части
  (`/work/train_part.csv`, `/work/test_part.csv`); вместо `sampleEntry.csv` таблица посылки собирается из колонки
  `Unnamed: 0` отложенной части (у нас нет файла-образца на эти строки, как в jagadeesh06); посылка в `/work/out/`.
- Пропущена ячейка 0 (разведка, печать сводок и гистограмма возраста; её таблица `df` дальше не используется).
- Совместимость: `early_stopping_rounds=100, verbose_eval=10` → `callbacks=[lgb.early_stopping(100),
  lgb.log_evaluation(10)]` (LightGBM 4).
- Шумовой запуск: `StratifiedKFold(..., random_state=42)` → 43. Других seed у автора нет; LightGBM работает со своими
  seed по умолчанию, как у автора.
- `/work/` при запуске на Mac подставляется путём рабочей папки.
