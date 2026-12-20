"""Figures for the NIR 3 slides answering the commission's remarks of 19.11.2026.

Usage (from the repository root):
    uv run --no-project --with numpy,pandas,matplotlib,scipy python -I scripts/nir3_figures.py

Reads E57 (synthetic dose ladder), E75 (row-share ladder on Kaggle pipelines) and the E72
G-study numbers from the experiment log; writes PNGs to build/nir3-figures/. No new statistics:
the heatmap recomputes E57's own Spearman ρ between doses for all pairs of doses.

E75 is read from experiments/2026-10-30-dose-ladder/by_pipeline.csv, which export_by_pipeline.py
wrote from the run queue with E75's own loader; the queue and the stored predictions are not
published.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
EXPERIMENTS = ROOT / "experiments"
OUT = ROOT / "build" / "nir3-figures"

BLUE, ORANGE, GREY = "#3A5BC7", "#C0661A", "#B8BDC7"
# Physical size on the slide (16 × 9 cm page), so 8 pt here is 8 pt on screen.
SIZE = (5.4, 2.6)
E57_DOSES = ["0.01", "0.03", "0.1", "0.3", "1.0"]
E57_LABELS = ["0,01σ", "0,03σ", "0,1σ", "0,3σ", "1σ"]
E75_SHARES = ["0.01", "0.1", "0.3", "0.5"]

# E72, protocol variant (a failed run counts as 1): variance components of CES.
E72_COMPONENTS = [
    ("соревнование", 18.0),
    ("решение\nвнутри соревнования", 12.7),
    ("повторный\nзапуск", 0.03),
]
# Pilot (finger-tapping): accuracy before and after noise in one column, churn 111 of 832.
PILOT_ACCURACY = (0.667, 0.671)
PILOT_CHANGED, PILOT_TOTAL = 111, 832
# Bhatia et al. 2023 (arXiv:2311.12019): SATD share of comments, non-ML vs ML, p. 19;
# share of ML SATD in data pre-processing and model building, p. 33.
BHATIA_SATD_SHARE = (0.93, 1.87)
BHATIA_STAGE_SHARE = (47, 25)
SAMPLE = ROOT / "data" / "frame" / "sample.csv"
SOLUTIONS = ROOT / "data" / "solutions" / "solutions.csv"
DOMAIN_LABELS = {
    "финансы и страхование": "финансы",
    "наука и инженерия": "наука и инженерия",
    "торговля и маркетинг": "торговля",
    "общество и госуправление": "общество",
    "транспорт и логистика": "транспорт",
    "медицина и биология": "медицина",
    "ИТ и интернет": "ИТ",
    "прочее": "прочее",
}
TASK_LABELS = {
    "binary": "бинарная\nклассификация",
    "regression": "регрессия",
    "multiclass": "многоклассовая",
    "ordinal": "порядковая",
}


def comma(digits: int) -> FuncFormatter:
    return FuncFormatter(lambda v, _: f"{v:.{digits}f}".replace(".", ","))


def style() -> None:
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#888",
            "axes.titlesize": 9,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
        }
    )


def save(fig: plt.Figure, caption: str, name: str) -> None:
    fig.text(0.01, 0.005, caption, fontsize=6.5, color="#555")
    fig.tight_layout(rect=(0, 0.05 + 0.035 * caption.count("\n"), 1, 1), pad=0.4)
    fig.savefig(OUT / name, dpi=220, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def noise_synthetic() -> None:
    table = pd.read_csv(EXPERIMENTS / "2026-09-26-dose-response-hill" / "table_curve.csv")
    x = [float(d) for d in E57_DOSES]
    fig, (curve, heat) = plt.subplots(1, 2, figsize=SIZE, gridspec_kw={"width_ratios": [1.25, 1]})
    for _, row in table.iterrows():
        curve.plot(x, row[E57_DOSES].to_numpy(float), color=GREY, lw=0.8, alpha=0.6)
    curve.plot(
        x,
        table[E57_DOSES].median().to_numpy(),
        color=BLUE,
        lw=2.2,
        marker="o",
        ms=4.5,
        label="медиана 96 вариантов",
    )
    curve.set_xscale("log")
    curve.set_xticks(x)
    curve.set_xticklabels(E57_LABELS)
    curve.yaxis.set_major_formatter(comma(2))
    curve.set_ylabel("доля сменившихся ответов")
    curve.set_xlabel("уровень гауссова шума")
    curve.grid(axis="y", color="#e6e6e6", lw=0.6)
    curve.legend(frameon=False, loc="upper left")
    curve.set_title("Доля сменившихся ответов\nрастёт с уровнем шума")

    rho = [[float(spearmanr(table[a], table[b]).statistic) for b in E57_DOSES] for a in E57_DOSES]
    heat.imshow(rho, cmap="Blues", vmin=0, vmax=1)
    heat.set_xticks(range(5))
    heat.set_xticklabels(E57_LABELS, fontsize=7)
    heat.set_yticks(range(5))
    heat.set_yticklabels(E57_LABELS, fontsize=7)
    for spine in heat.spines.values():
        spine.set_visible(False)
    for i, line in enumerate(rho):
        for j, value in enumerate(line):
            heat.text(
                j,
                i,
                f"{value:.2f}".replace(".", ","),
                ha="center",
                va="center",
                fontsize=7,
                color="white" if value > 0.6 else "#222",
            )
    heat.set_title("Сходство порядка\nмежду уровнями")
    save(
        fig,
        "Корреляция рангов Спирмена между уровнями. 96 синтетических вариантов одного пайплайна.",
        "noise_synthetic.png",
    )


def e75_by_pipeline() -> dict[str, pd.DataFrame]:
    flat = pd.read_csv(
        EXPERIMENTS / "2026-10-30-dose-ladder" / "by_pipeline.csv", dtype={"share": str}
    )
    return {
        kind: rows.pivot(index="slug", columns="share", values="c")[E75_SHARES]
        for kind, rows in flat.groupby("type")
    }


def noise_real() -> None:
    tables = e75_by_pipeline()
    panels = [
        ("sentinel", "Заглушка в колонке", "0,984"),
        ("column_swap", "Перестановка двух колонок", "0,993"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=SIZE, sharey=True)
    for ax, (kind, name, rho) in zip(axes, panels, strict=True):
        ranks = tables[kind].rank(ascending=False)
        top = set(ranks["0.1"].nsmallest(5).index)
        for slug, row in ranks.iterrows():
            marked = slug in top
            ax.plot(
                range(4),
                row.to_numpy(),
                color=BLUE if marked else GREY,
                lw=1.8 if marked else 0.9,
                marker="o",
                ms=4 if marked else 2.5,
                zorder=3 if marked else 2,
            )
        ax.invert_yaxis()
        ax.set_xticks(range(4))
        ax.set_xticklabels(["0,01", "0,1", "0,3", "0,5"])
        ax.set_xlabel("доля испорченных строк")
        ax.set_title(f"{name}\nρ с порядком по всем долям = {rho}")
    axes[0].set_ylabel("место по хрупкости (1 = самый хрупкий)")
    axes[0].set_yticks([1, 5, 10, 15, 19])
    save(
        fig,
        "19 решений Kaggle. Синим отмечены пять самых хрупких при доле 0,1.",
        "noise_real.png",
    )


def results() -> None:
    fig, (acc, churn, var) = plt.subplots(
        1, 3, figsize=SIZE, gridspec_kw={"width_ratios": [1, 1, 1.35]}
    )
    acc.bar([0, 1], PILOT_ACCURACY, color=[GREY, BLUE], width=0.6)
    acc.set_xticks([0, 1])
    acc.set_xticklabels(["без\nшума", "с\nшумом"])
    acc.set_ylim(0, 1)
    acc.yaxis.set_major_formatter(comma(1))
    for i, v in enumerate(PILOT_ACCURACY):
        acc.text(i, v + 0.02, f"{v:.3f}".replace(".", ","), ha="center")
    acc.set_title("Точность почти\nне изменилась")

    same = PILOT_TOTAL - PILOT_CHANGED
    churn.bar([0, 1], [same, PILOT_CHANGED], color=[GREY, BLUE], width=0.6)
    churn.set_xticks([0, 1])
    churn.set_xticklabels(["тот же", "сменился"])
    churn.set_ylabel(f"ответов из {PILOT_TOTAL}")
    churn.text(0, same + 12, str(same), ha="center")
    churn.text(1, PILOT_CHANGED + 12, f"{PILOT_CHANGED} (13 %)", ha="center")
    churn.set_title("А ответы сменились\nу 13 % примеров")

    ys = [2, 1, 0]
    var.barh(ys, [v for _, v in E72_COMPONENTS], color=[GREY, BLUE, ORANGE], height=0.6)
    var.set_yticks(ys)
    var.set_yticklabels([n for n, _ in E72_COMPONENTS], fontsize=7)
    for y, (_, v) in zip(ys, E72_COMPONENTS, strict=True):
        var.text(v + 0.4, y, f"{v:g}".replace(".", ","), va="center")
    var.set_xlim(0, 22)
    var.set_xlabel("дисперсия CES")
    var.set_title("CES различает решения,\nповторы почти не влияют")
    save(
        fig,
        "Слева пробный запуск, шум в одном столбце. "
        "Справа 20 решений Kaggle, по 5 повторных запусков.",
        "results.png",
    )


def actuality() -> None:
    fig, (share, stage) = plt.subplots(
        2, 1, figsize=(3.3, 2.9), gridspec_kw={"height_ratios": [1, 1]}
    )
    share.barh([1, 0], BHATIA_SATD_SHARE, color=[GREY, BLUE], height=0.6)
    share.set_yticks([1, 0])
    share.set_yticklabels(["обычный код", "ML-код"])
    share.set_xlim(0, 2.4)
    share.set_xticks([])
    share.spines["bottom"].set_visible(False)
    for y, v in zip([1, 0], BHATIA_SATD_SHARE, strict=True):
        share.text(v + 0.05, y, f"{v:.2f} %".replace(".", ","), va="center")
    share.set_title("В ML-коде признаний\nдолга вдвое больше")

    stage.barh([1, 0], BHATIA_STAGE_SHARE, color=[GREY, BLUE], height=0.6)
    stage.set_yticks([1, 0])
    stage.set_yticklabels(["построение модели", "подготовка данных"])
    stage.set_xlim(0, 60)
    stage.set_xticks([])
    stage.spines["bottom"].set_visible(False)
    stage.text(47 + 1.2, 1, "47 %", va="center")
    stage.text(25 + 1.2, 0, "≈25 %", va="center")
    stage.set_title("Четверть долга\nв подготовке данных")
    save(fig, "Bhatia et al., 2023, с. 19 и 33.", "actuality.png")


def sample() -> None:
    comps = pd.read_csv(SAMPLE).query("data_verdict == 'include'")
    sols = pd.read_csv(SOLUTIONS)
    fig, ((dom, task), (size, code)) = plt.subplots(
        2, 2, figsize=(5.4, 2.9), layout="constrained", height_ratios=[1.4, 1]
    )
    fig.get_layout_engine().set(hspace=0.12, wspace=0.06)
    for ax, counts, labels in (
        (dom, comps["domain"].value_counts(), DOMAIN_LABELS),
        (task, comps["task"].value_counts(), TASK_LABELS),
    ):
        ys = range(len(counts))[::-1]
        ax.barh(list(ys), counts.to_numpy(), color=BLUE, height=0.65)
        ax.set_yticks(list(ys))
        ax.set_yticklabels([labels[k] for k in counts.index], fontsize=7)
        for y, v in zip(ys, counts.to_numpy(), strict=True):
            ax.text(v + 0.2, y, str(v), va="center", fontsize=7)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
    dom.set_title("26 соревнований по областям")
    task.set_title("Тип задачи")

    size.scatter(comps["rows"], [0] * len(comps), color=BLUE, s=22, alpha=0.7)
    size.set_xscale("log")
    size.set_yticks([])
    size.spines["left"].set_visible(False)
    size.set_xlabel("строк в обучающих данных", fontsize=7)
    size.set_ylim(-0.3, 1)
    size.set_xticks([1e4, 1e6])
    size.set_xticklabels(["10 тыс.", "1 млн"])
    size.set_title("От 3 тыс. до 55 млн строк данных")

    code.hist(sols["loc"], bins=[10 * 1.5**k for k in range(16)], color=BLUE)
    code.set_xscale("log")
    code.set_xlim(10, 2000)
    code.set_xticks([10, 100, 1000])
    code.set_xticklabels(["10", "100", "1000"])
    code.set_xlabel("строк кода в решении", fontsize=7)
    code.set_yticks([])
    code.spines["left"].set_visible(False)
    code.set_title(f"{len(sols)} решение, медиана {int(sols['loc'].median())} строк")
    for ax in (size, code):
        ax.tick_params(labelsize=7)
    # Own caption and save: tight_layout in save() breaks this 2 × 2 grid.
    fig.supxlabel(
        "Снимок Meta Kaggle от 11.10.2026. Публичные решения на Python, до 30 на соревнование, "
        "одно на автора, без копий.",
        x=0.01,
        ha="left",
        fontsize=6.5,
        color="#555",
    )
    fig.savefig(OUT / "sample.png", dpi=220, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    style()
    noise_synthetic()
    noise_real()
    results()
    actuality()
    sample()


if __name__ == "__main__":
    main()
