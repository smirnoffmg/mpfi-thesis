# Правки ноутбука kishoreb4/extratrees для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1), из рабочей папки E71:
пути ввода относительные.

- Ввод: `../input/train.csv`, `test.csv` → `train_part.csv`, `test_part.csv` (обучающая и отложенная части общего
  разбиения).
- Вывод: посылка `extra_trees.csv` в папку из переменной окружения `E71_OUT`.
- Совместимость, без изменения логики: `pd.set_option('future.infer_string', False)` — строки как `object`, как их
  читал pandas автора (иначе проверка `dtype == 'O'` не узнаёт текстовые колонки и они не факторизуются);
  `DataFrame.iteritems` → `items` (удалён в pandas 2).
- Шум: автор не задаёт `random_state` лесу, два запуска ноутбука уже различаются (`patches-modern.json`).
  Для сверки с адаптером при заданном seed — `patches-modern-seeded.json`: то же плюс
  `random_state=int(os.environ['E71_SEED'])` в `ExtraTreesClassifier`.
