# Правки скрипта nikeshbajaj/tuning-svm-with-gini-score для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1).

- Ввод и вывод: `../input/train.csv`, `test.csv` → обучающая и отложенная части общего разбиения
  (`/private/tmp/nikesh-svm/work/train_part.csv`, `test_part.csv`, рабочий каталог сверки); посылка
  `Benchmark_SVM.csv` → `/private/tmp/nikesh-svm/work/seed_a/` (шумовой запуск — `seed_b/`). Колонка `Id`
  остаётся признаком, как у автора (CSV читается без индекса).
- Совместимость, без изменения логики: `sklearn.cross_validation` → `sklearn.model_selection` (модуль удалён в
  scikit-learn 0.20); `gamma=0.0` → `gamma='auto'`: scikit-learn 2015 года понимал ноль как 1/n_features
  (`svm/base.py` версии 0.16: `if (self.kernel in ['poly', 'rbf']) and (self.gamma == 0): self._gamma = 1.0 / X.shape[1]`),
  сегодня это `'auto'`, а `gamma=0.0` берётся буквально (ядро из одних единиц).
- Решение 01.11 (a): несеянный `train_test_split` (строка 70) получил `random_state=0` в авторском запуске и
  `random_state=1` в шумовом. Разбиение питает только печать двух Gini; модель посылки автор переобучает на всех
  обучающих строках (строка 86), так что на предсказания оно не влияет.
- Пропусков нет: скрипт выполняется целиком.
- Шум (`patches-noise.json`): у SVR нет случайного шага (libsvm берёт случайные числа только для оценок
  вероятности), меняется только seed разбиения валидационной печати.
