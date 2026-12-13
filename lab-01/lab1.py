"""Лабораторная работа № 1. Численное дифференцирование."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


x0 = 2.0
n = np.arange(1, 22)
h = 2.0 / 2**n

# Логарифм должен быть определён и в самой левой точке пятой схемы.
if not np.isfinite(x0) or x0 - 3 * h.max() <= -3:
    raise ValueError("Для этой сетки нужна конечная точка x0 > 0.")


# В каждой строке задаём название, функцию и её аналитическую производную.
functions = [
    (r"\sin(x^2)", lambda x: np.sin(x**2), lambda x: 2*x*np.cos(x**2)),
    (r"\cos(\sin x)", lambda x: np.cos(np.sin(x)),
     lambda x: -np.sin(np.sin(x))*np.cos(x)),
    (r"e^{\sin(\cos x)}", lambda x: np.exp(np.sin(np.cos(x))),
     lambda x: -np.exp(np.sin(np.cos(x)))*np.cos(np.cos(x))*np.sin(x)),
    (r"\ln(x+3)", lambda x: np.log(x+3), lambda x: 1/(x+3)),
    (r"\sqrt{x+3}", lambda x: np.sqrt(x+3), lambda x: 1/(2*np.sqrt(x+3))),
]


def derivatives(f, x, h):
    """Пять формул в порядке из условия. Шаг h может быть массивом."""
    left, middle, right = f(x - h), f(x), f(x + h)
    d1 = (right - middle) / h
    d2 = (middle - left) / h
    d3 = (right - left) / (2*h)

    # Центральные разности с удвоенным и утроенным шагом.
    c2 = (f(x + 2*h) - f(x - 2*h)) / (4*h)
    c3 = (f(x + 3*h) - f(x - 3*h)) / (6*h)
    d4 = (4*d3 - c2) / 3
    d5 = 3/2*d3 - 3/5*c2 + 1/10*c3
    return np.array([d1, d2, d3, d4, d5])


# Индексы массива соответствуют функции, формуле и шагу.
errors = np.array([np.abs(derivatives(f, x0, h) - df(x0))
                   for name, f, df in functions])


def print_orders(errors):
    """Сравним ошибки при h = 1/128 и h = 1/256 для первой функции."""
    ratio = errors[0, :, 7] / errors[0, :, 8]
    print("Схема    E(h)/E(h/2)    Порядок")
    for j, r in enumerate(ratio, start=1):
        print(f"  D{j}       {r:7.3f}       {np.log2(r):5.3f}")


def print_minima(errors):
    """Минимум каждой схемы на исследованной сетке."""
    print("              D1             D2             D3             D4             D5")
    print("        n   ошибка     n   ошибка     n   ошибка     n   ошибка     n   ошибка")
    for i, table in enumerate(errors, start=1):
        print(f"f{i}  ", end="")
        for row in table:
            k = row.argmin()
            print(f"   {n[k]:2d}  {row[k]:.2e}", end="")
        print()


def plot_errors(name, table):
    """Одна функция на рисунке, одна кривая для каждой схемы."""
    fig, ax = plt.subplots(figsize=(10, 5.7))
    fig.subplots_adjust(left=0.105, right=0.967, top=0.775, bottom=0.15)
    fig.text(0.055, 0.905, rf"$f(x) = {name}$", fontsize=20, color="#152e48")
    fig.text(0.965, 0.91, rf"$x_0 = {x0:g}$", ha="right", fontsize=15, color="#38526d")

    # Односторонние схемы почти совпадают. Разносим их маркеры по разным узлам.
    styles = [
        ("Правая",     "#75acf0", "-",  "o", 3.6),
        ("Левая",      "#173b78", "--", "s", 1.6),
        ("Центральная", "#c05614", "-",  "^", 2.0),
        ("4-й порядок","#008473", "-",  "D", 2.0),
        ("6-й порядок","#933b93", "-",  "v", 1.9),
    ]
    for j, (label, color, line, marker, width) in enumerate(styles):
        # log(0) не определён. В таблице сами значения остаются без изменений.
        y = np.where(table[j] > 0, table[j], np.nan)
        ax.plot(h, y, color=color, ls=line, lw=width, marker=marker, ms=5.5,
                markevery=(j % 2, 2), label=rf"$D_{j+1}$  {label}")

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    # Общие пределы по вертикали упрощают сравнение пяти рисунков.
    positive = errors[errors > 0]
    if positive.size:
        ax.set_ylim(10.0**np.floor(np.log10(positive.min())),
                    10.0**np.ceil(np.log10(positive.max())))
    ax.set_xlim(1.25, h[-1] / 1.25)
    ax.set_xticks(h[::2], ["1"] + [rf"$2^{{-{k}}}$" for k in range(2, 21, 2)])
    ax.set_xlabel("Шаг $h$  (уменьшается вправо)", fontsize=12)
    ax.set_ylabel("Абсолютная погрешность", fontsize=12)
    ax.grid(color="#dce4ec", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#9aabba")
    ax.tick_params(colors="#30475f", labelsize=10.5, pad=5, length=3)
    fig.legend(loc="upper center", bbox_to_anchor=(0.51, 0.886), ncol=5,
               handlelength=2.5, columnspacing=1.5, handletextpad=0.5,
               frameon=False, fontsize=10.5)
    return fig


if __name__ == "__main__":
    print_orders(errors)
    print_minima(errors)
    folder = Path(__file__).resolve().parent / "plots"
    folder.mkdir(exist_ok=True)
    for i, ((name, f, df), table) in enumerate(zip(functions, errors), start=1):
        fig = plot_errors(name, table)
        fig.savefig(folder / f"fig_{i}.png", dpi=220)
    plt.show()
