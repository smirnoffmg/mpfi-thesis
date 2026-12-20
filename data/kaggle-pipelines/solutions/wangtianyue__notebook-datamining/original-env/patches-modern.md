# Правки ноутбука wangtianyue/notebook-datamining для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, LightGBM 4.7.0).

- Ввод и вывод: `/kaggle/input/GiveMeSomeCredit/cs-training.csv`, `cs-test.csv` → обучающая и отложенная части
  (`/work/train_part.csv`, `/work/test_part.csv`, с колонкой `Unnamed: 0`); посылка в `/work/out/submission.csv`.
- Пропущены ячейки только с графиками и печатью: 16 (countplot), 22, 23, 25, 30, 33, 36, 38, 40, 42 (доли цели по
  корзинам признака, ящики и плотности; в 30 и 42 остальное — закомментированные заполнения). В ячейках 19 и 27
  снят только вызов `fea_label_association(fea_name)` (график): присваивание `fea_name` нужно ячейкам 20 и 28.
- Совместимость: сняты импорты matplotlib и seaborn (только графики; функции ячейки 17 определяются, но не
  вызываются); `verbose=100, early_stopping_rounds=35` в `fit` → `callbacks=[lgb.early_stopping(35),
  lgb.log_evaluation(100)]` (LightGBM 4 убрал эти аргументы `fit`).
- Seed (решение 01.11 (a)): автор не задаёт `random_state` LightGBM; при `colsample_bytree=0.95` выбор признаков для
  дерева случаен (стоят seed LightGBM по умолчанию). В запуске автора обеим `LGBMClassifier` (ячейки 48 и 54)
  добавлен `random_state=0`, в шумовом — `random_state=1`. `KFold(random_state=2021)` автора не меняется.
- Запуск буквально без `random_state` (seed LightGBM по умолчанию) тоже сделан: ROC AUC 0,86422, расхождение с
  адаптером на seed 0 — 0,0072 при пороге 0,0064 (того же порядка, что шум seed).
- `/work/` при запуске на Mac подставляется путём рабочей папки.
