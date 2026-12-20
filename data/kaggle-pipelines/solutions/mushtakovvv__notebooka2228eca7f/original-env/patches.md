# Правки ноутбука mushtakovvv/notebooka2228eca7f для E71

- Ввод: `train.csv.zip` и `test.csv.zip` из `/kaggle/input` заменены на обучающую часть и отложенную часть
  без цели (`parts.py`).
- Пропущены ячейки 32–47 (сеть на torch и её выводы): посылка бустинга от них не зависит; вместе с ними снят
  импорт torch в ячейке 3, больше нигде он не используется.
- Окружение: то же, что у адаптера (Python 3.12, scikit-learn 1.9.1, pandas 3.0.6) — ноутбук 2026 года,
  путь `/kaggle/input/competitions/...` нового формата Kaggle.
- Шумовой запуск: `random_state=42 + fold` → `random_state=43 + fold`, больше ничего.
