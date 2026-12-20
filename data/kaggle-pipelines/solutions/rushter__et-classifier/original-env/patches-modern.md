# Правки скрипта rushter/et-classifier для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1), из рабочей папки E71:
пути ввода относительные.

- Ввод: `../input/train.csv`, `test.csv` → `train_part.csv`, `test_part.csv` (обучающая и отложенная части общего
  разбиения).
- Вывод: посылка `extra_trees.csv` в папку из переменной окружения `E71_OUT`.
- Совместимость, без изменения логики: `pd.set_option('future.infer_string', False)` — строки как `object`, как их
  читал pandas автора (иначе проверка `dtype == 'O'` не узнаёт текстовые колонки и они не факторизуются);
  `pd.rolling_apply(vals, 2, f)` → `vals.rolling(2).apply(f, raw=True)` (функция удалена из pandas; `raw=True` подаёт
  окно массивом, как старый `rolling_apply`, так что `x[1] - x[0]` берёт позиции, а не метки индекса);
  `DataFrame.iteritems` → `items` (удалён в pandas 2).
- Seed (решение пользователя 01.11, а): автор не задаёт `random_state` лесу; добавлено
  `random_state=int(os.environ['E71_SEED'])` в `ExtraTreesClassifier`. Запуск автора — seed 0, шумовой — seed 1.
  `n_jobs = -1` автора не тронут.
