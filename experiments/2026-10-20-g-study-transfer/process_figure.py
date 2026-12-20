"""E70: the path of a Kaggle solution from the stratum to the G-study, as a figure for the vault.

Drawn after Communication Patterns (short phrases, details in the text beside the
diagram, PDF 46 and 48; labelled one-way arrows, PDF 71) and Tufte's chartjunk chapter
(no ink that tells nothing, PDF 102): plain boxes, left to right, the arrows say what
passes along them.
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle

OUT = Path(sys.argv[1])

STEPS = ["26 соревнований\nKaggle", "Случайный выбор\nрешения", "Перевод кода\nавтора в sklearn\nPipeline",
         "Проверка,\nчто Pipeline\nверен", "Прогон CES\nна сервере", "Надёжность\nCES"]
PASSED = ["15 из 26", "ноутбук", "Pipeline", "Pipeline", "текучесть\nпредсказаний"]

WIDTH, HEIGHT, GAP = 3.8, 1.1, 3.0
INK = "#222222"
MARGIN = 0.25  # clear space between a label and its box, in axis units

fig, ax = plt.subplots(figsize=(20, 3.4))
ax.set_xlim(-0.1, len(STEPS) * (WIDTH + GAP) - GAP + 0.1)
ax.set_ylim(-1.1, 1.7)
ax.axis("off")

lefts = [i * (WIDTH + GAP) for i in range(len(STEPS))]
fits = []
for left, step in zip(lefts, STEPS):
    ax.add_patch(Rectangle((left, 0), WIDTH, HEIGHT, fill=False, edgecolor=INK, linewidth=1.2))
    label = ax.text(left + WIDTH / 2, HEIGHT / 2, step, ha="center", va="center", fontsize=10)
    fits.append((label, left, left + WIDTH))

for left, label in zip(lefts, PASSED):
    start, end = left + WIDTH, left + WIDTH + GAP
    ax.add_patch(FancyArrowPatch((start, HEIGHT / 2), (end, HEIGHT / 2), arrowstyle="-|>",
                                 mutation_scale=13, color=INK, linewidth=1.1))
    text = ax.text((start + end) / 2, HEIGHT / 2 + 0.08, label, ha="center", va="bottom", fontsize=9)
    fits.append((text, start, end))

# The one way back: a solution that fails the check gives way to the next one of its competition.
check, draw = lefts[3], lefts[1]
ax.add_patch(FancyArrowPatch((check + WIDTH / 2, 0), (draw + WIDTH / 2, 0),
                             connectionstyle="arc3,rad=-0.25", arrowstyle="-|>", mutation_scale=13,
                             color=INK, linewidth=1.0, linestyle="--"))
ax.text((check + draw + WIDTH) / 2, -0.8, "проверка не пройдена, берётся следующее решение того же соревнования",
        ha="center", va="top", fontsize=9)

ax.text(0, 1.55, "Как решение с Kaggle попадает в оценку надёжности CES (шаг 5 протокола v2)",
        ha="left", va="center", fontsize=12)

# Every label must sit inside its box or its gap; a check instead of eyeballing each render.
renderer = fig.canvas.get_renderer()
for text, low, high in fits:
    box = text.get_window_extent(renderer).transformed(ax.transData.inverted())
    assert low + MARGIN < box.x0 and box.x1 < high - MARGIN, f"{text.get_text()!r} spills out of [{low:.2f}, {high:.2f}]"

fig.savefig(OUT, dpi=160, bbox_inches="tight", facecolor="white")
print(OUT)
