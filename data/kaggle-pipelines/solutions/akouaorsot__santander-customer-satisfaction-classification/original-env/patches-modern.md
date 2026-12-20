# Правки ноутбука akouaorsot/santander-customer-satisfaction-classification для E71 (20.10/7)

Оригинал запускается в окружении адаптера (Python 3.12, pandas 3.0.6, scikit-learn 1.9.1, imbalanced-learn 0.14.2),
из рабочего каталога, где `tools/parts.py` записал части.

- Ввод: `/kaggle/input/santander-customer-satisfaction/train.csv`, `test.csv` → `train_part.csv`, `test_part.csv`
  (обучающая и отложенная части общего разбиения, 20.10/2).
- Вывод: посылка (ячейка 25, вероятности `predict_proba[:, 1]`) пишется в `seed_<SEED>/submission.csv`.
- Пропущены ячейка 7 (круговая диаграмма) и ячейки 19–20 (сравнение моделей кросс-валидацией, только печать; на
  итоговую модель не влияют, когда её шаги получили свои seed).
- Seed (решение 01.11 a): автор задаёт только `random.seed(1234)` модуля `random`, которым ничто не пользуется;
  RandomOverSampler, RandomUnderSampler и RandomForestClassifier берут случайность из глобального генератора numpy.
  Им добавлен `random_state=SEED`, `SEED = 0` в запуске автора; SMOTE и NearMiss внутри `class_imbalance` оставлены
  как есть — их результат только печатается и выбрасывается.
- Совместимость: сняты импорты matplotlib, seaborn (с `sns.set`) и category_encoders (только графики, кодировщик нигде не
  используется; в окружении адаптера их нет); `data.drop(columns=['TARGET'], axis=1)` → без `axis=1` (pandas 3 не
  принимает `columns=` вместе с `axis=`; старый pandas принимал, смысл тот же).
- Шумовой запуск: `SEED = 0` → `SEED = 1`, больше ничего.
