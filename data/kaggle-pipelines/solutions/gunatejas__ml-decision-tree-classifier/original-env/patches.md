# Правки ноутбука gunatejas/ml-decision-tree-classifier для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, numpy 2.5.3, pandas 3.0.6, scikit-learn 1.9.1).

- Ввод: `../input/loan-default-prediction/train_v2.csv.zip` и `test_v2.csv.zip` (ячейка 1) → обучающая и отложенная
  части общего разбиения (`tools/parts.py`, `train_part.csv` и `test_part.csv`).
- Вывод: ячейка 19 пишет `decision_Tree_loan_prediction.csv` в `seed_a/` (запуск автора) или `seed_b/` (шумовой
  запуск) рабочей папки; колонка `loss` — предсказанный класс 0/1 в порядке строк `test_part.csv`.
- Совместимость, без изменения логики: сняты импорты matplotlib и seaborn (в коде не используются);
  `train.corr()` → `train.corr(numeric_only=True)` (ячейка 5; pandas 2+ не отбрасывает сам текстовые колонки
  огромных целых, старый pandas отбрасывал); `.astype(np.bool)` → `.astype(bool)` (ячейка 5; `np.bool` удалён в
  numpy 1.24).
- Поведение автора, ломающееся на нашей отложенной части (02.11 (e)): ячейка 8 удаляет `f5` из float64-колонок
  теста. В тесте Kaggle у `f5` были пропуски и колонка была float; в общей отложенной части пропусков нет,
  read_csv читает её как int64, в float64-колонки она не попадает, и `drop('f5')` падает с KeyError. Правка:
  `drop('f5', axis = 1, errors='ignore')`. В адаптере то же: тест получает признаки обучающей части, а они совпадают
  с float64-колонками теста (f5 и в обучающей части int64, признаком не бывает).
- Seed (01.11 (a)): автор не задаёт seed дерева (ячейка 12). Запуск автора (`patches.json`):
  `DecisionTreeClassifier(random_state=0)`; шумовой запуск (`patches-noise.json`): `random_state=1`. Разбиение
  автора `train_test_split(..., random_state=15)` не трогается, как и в адаптере.
