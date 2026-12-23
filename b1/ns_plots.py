"""Plot matched changes and the stability of step times in the NS experiment."""

from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator

from ns import SEEDS

INK, GRAY, GRID = "#142f48", "#466075", "#dce6ec"
COLORS = {3: "#00776e", 5: "#516687", 7: "#bf5427"}


def format_number(x, _):
    return f"{x:g}".replace(".", ",").replace("-", "−")


def style(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6, colors=GRAY, labelsize=10)
    ax.set_axisbelow(True)


def comparison(out, pairs):
    fig = Figure(figsize=(10.8, 3.8), dpi=160)
    fig.subplots_adjust(left=.085, right=.95, top=.69, bottom=.22, wspace=.28)
    fig.text(.04, .87, "Что изменилось относительно пяти итераций", color=INK,
             fontsize=17, weight="bold")
    panels = [(3, "delta_loss", "3 итерации  /  разность финального loss", 5),
              (7, "delta_ms", "7 итераций  /  разность времени шага, мс", 2)]
    for ax, (ns, key, title, digits) in zip(fig.subplots(1, 2), panels):
        style(ax)
        ax.set_title(title, fontsize=11, loc="left", color=INK, pad=12, weight="bold")
        ax.axvline(0, color=GRAY, lw=1.1)
        vals = [r[key] for r in pairs if r["ns"] == ns]
        limit = max(max(map(abs, vals)), 10 ** -digits)
        ax.set_xlim(min(0, *vals) - .75 * limit, max(0, *vals) + .58 * limit)
        ax.set_ylim(3.55, .45)
        ax.set_xticks([])
        ax.set_yticks(SEEDS, [f"Сид {s}" for s in SEEDS])
        ax.grid(axis="y", color=GRID)
        for seed, x in zip(SEEDS, vals):
            ax.plot([0, x], [seed, seed], color=COLORS[ns], lw=3, solid_capstyle="round")
            ax.scatter([x], [seed], s=56, color=COLORS[ns], zorder=3)
            label = f"{x:+.{digits}f}".replace(".", ",").replace("-", "−") if x else "0"
            ax.annotate(label, (x, seed), (9 if x >= 0 else -9, 0), textcoords="offset points",
                        ha="left" if x >= 0 else "right", va="center", color=INK, fontsize=10)
    fig.text(.04, .07, "15M   /   1 700 шагов   /   Справа от нуля — больший loss или более долгий шаг.",
             color=GRAY, fontsize=10)
    fig.savefig(out / "paired.png")


def history_plot(out, traces):
    fig = Figure(figsize=(11.2, 6.7), dpi=160)
    axes = fig.subplots(2, 3, sharex=True, sharey="row")
    fig.subplots_adjust(left=.105, right=.965, top=.79, bottom=.20, wspace=.14, hspace=.29)
    fig.text(.04, .915, "Как менялись loss и время шага", color=INK, fontsize=17, weight="bold")
    fig.legend([Line2D([], [], lw=2.5, color=COLORS[k], ls="--" if k == 5 else "-")
                for k in COLORS], ["3 итерации", "5 (база)", "7 итераций"],
               frameon=False, loc="upper right", bbox_to_anchor=(.975, .966),
               labelcolor=INK, ncol=3, columnspacing=1.35, fontsize=10)
    for col, seed in enumerate(SEEDS):
        top, bottom = axes[:, col]
        top.set_title(f"Сид {seed}", loc="left", color=INK, pad=10, weight="bold", fontsize=11)
        for ax in (top, bottom):
            style(ax)
            ax.grid(axis="y", color=GRID)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.yaxis.set_major_formatter(FuncFormatter(format_number))
            ax.set_xticks([0, 500, 1000, 1500])
            ax.set_xlim(0, 1720)
        base = traces[5, seed]
        top.axhline(0, color=COLORS[5], lw=1.5, ls="--")
        for ns in COLORS:
            points = traces[ns, seed]
            x = [r["step"] for r in points]
            if ns != 5:
                delta = [p["val_loss"] - b["val_loss"] for p, b in zip(points, base, strict=True)]
                top.plot(x, delta, color=COLORS[ns], lw=1.65)
                top.scatter(x[-1], delta[-1], color=COLORS[ns], s=18, zorder=3)
            bottom.plot(x, [r["mean_s"] for r in points], color=COLORS[ns],
                        ls="--" if ns == 5 else "-", lw=1.75)
    axes[0, 0].set_ylabel("Val loss минус база", labelpad=8, color=INK)
    axes[1, 0].set_ylabel("Время шага, с", labelpad=8, color=INK)
    axes[1, 1].set_xlabel("Шаг обучения", labelpad=8, color=INK)
    fig.text(.04, .05, "Loss измерен каждые 50 шагов. Время усреднено между замерами, "
             "в первом отрезке учтены шаги 11–50.", color=GRAY, fontsize=10)
    fig.savefig(out / "history.png")
