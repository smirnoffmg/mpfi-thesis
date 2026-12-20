# Правки ноутбука dparas01/forest-cover-prediction для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, imbalanced-learn 0.14.2).

- Ввод и вывод: `/kaggle/input/forest-cover-type-prediction/train.csv`, `test.csv` → обучающая и отложенная части;
  посылка в `/work/out/`.
- Пропущены ячейки только с графиками (1 — импорт matplotlib и seaborn, 13 — `distplot`, 26 — `countplot`):
  на модель не влияют, а `distplot` в нынешнем seaborn удалён.
- Шум: автор не задаёт seed ни SMOTE, ни лесу, два запуска одного ноутбука уже различаются. Третий запуск с
  `SMOTE(random_state=0)` и `RandomForestClassifier(random_state=0)` сравнён с адаптером на сиде 0.
