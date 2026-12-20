# Правки ноутбука alisonhawke/dsci-598-data-visualisations для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1), рабочая папка —
папка частей `tools/parts.py`.

- Ввод и вывод: `/kaggle/input/forest-cover-type-prediction/train.csv`, `test.csv` (ячейка 3, строками, как у
  автора) и `../input/forest-cover-type-prediction/train.csv` (ячейка 30) → `train_part.csv`, `test_part.csv`
  (обучающая и отложенная части); посылка в `out/submission.csv`.
- Пропущены ячейки только с печатью и графиками, посылка их не использует: 19 (корреляции; `df.corr()` по
  строковой таблице), 21, 31, 34, 37, 39 (графики), 49, 51, 52 (важности признаков по примесям и перестановкам —
  считаются на уже обученном лесе, лес не переобучается). Строка `%%time` ячейки 46 снимается `tools/to_script.py`.
- Совместимость: из ячейки 2 сняты импорты matplotlib, seaborn и plotly — их нет в окружении адаптера,
  в оставленных ячейках они не используются.
- Seed (решение пользователя 01.11 (а)): автор не задаёт seed лесу. Запуск автора `seed_a` —
  `patches-modern-seed0.json` (`RandomForestClassifier(..., random_state=0)`), сравнивается с адаптером на seed 0;
  шумовой запуск `seed_b` — `patches-modern-seed1.json` (`random_state=1`). Других отличий между файлами нет.
