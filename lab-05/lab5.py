import csv
from math import factorial, fsum, pi, sqrt
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


X = np.arange(9) / 4
Y = np.array([1.000000, 0.989616, 0.958851, 0.908852, 0.841471,
              0.759188, 0.664997, 0.562278, 0.454649])


def trapezoid(y, h):
    return h * ((y[0] + y[-1]) / 2 + np.sum(y[1:-1]))


def simpson(y, h):
    if len(y) < 3 or len(y) % 2 == 0:
        raise ValueError("Для формулы Симпсона нужно чётное число интервалов")
    return h * (y[0] + y[-1] + 4*np.sum(y[1:-1:2]) + 2*np.sum(y[2:-1:2])) / 3


def runge(fine, coarse, order):
    return (fine - coarse) / (2**order - 1)


def table_results():
    h = X[1] - X[0]
    coarse = trapezoid(Y[::2], 2*h)
    fine = trapezoid(Y, h)
    correction = runge(fine, coarse, 2)
    s = simpson(Y, h)
    assert abs(fine + correction - s) < 1e-14
    return [("Левые прямоугольники", h * sum(Y[:-1])),
            ("Правые прямоугольники", h * sum(Y[1:])),
            ("Средние прямоугольники, шаг 0.5", 2*h * sum(Y[1::2])),
            ("Трапеции, шаг 0.5", coarse),
            ("Трапеции, шаг 0.25", fine),
            ("Поправка Рунге", correction),
            ("Трапеции с поправкой", fine + correction),
            ("Симпсон, шаг 0.25", s)]


def rectangles(f, a, b, n, position="middle"):
    shift = {"left": 0, "middle": 0.5, "right": 1}[position]
    h = (b-a) / n
    return h * np.sum(f(a + (np.arange(n) + shift)*h))


def gauss_rule(m):
    if m == 2:
        t = 1 / sqrt(3)
        return np.array([-t, t]), np.ones(2)
    if m == 3:
        t = sqrt(3/5)
        return np.array([-t, 0, t]), np.array([5, 8, 5]) / 9
    if m == 4:
        u = sqrt((3 - 2*sqrt(6/5))/7)
        v = sqrt((3 + 2*sqrt(6/5))/7)
        p = (18 + sqrt(30)) / 36
        q = (18 - sqrt(30)) / 36
        return np.array([-v, -u, u, v]), np.array([q, p, p, q])
    raise ValueError("Число узлов Гаусса должно быть 2, 3 или 4")


def gauss(f, a, b, n, m):
    nodes, weights = gauss_rule(m)
    h = (b-a) / n
    centers = a + (np.arange(n) + 0.5)*h
    points = centers[:, None] + h*nodes/2
    return h/2 * np.sum(f(points) @ weights)


def integrate(f, a, b, n, method):
    if n < 1:
        raise ValueError("Число интервалов должно быть положительным")
    if method in ("left", "right", "middle"):
        return rectangles(f, a, b, n, method)
    if method in ("G2", "G3", "G4"):
        return gauss(f, a, b, n, int(method[1]))
    rule = {"T": trapezoid, "S": simpson}[method]
    return rule(f(np.linspace(a, b, n+1)), (b-a)/n)


def check_rules():
    for m in (2, 3, 4):
        for k in range(2*m):
            value = gauss(lambda x: x**k, 0, 1, 1, m)
            assert abs(value - 1/(k+1)) < 1e-14
    assert abs(integrate(lambda x: x**3, 0, 1, 4, "S") - 0.25) < 1e-14


def sinc(x):
    return np.sinc(x / pi)


def sinc_integral():
    return fsum((-1)**k * 2**(2*k+1) / ((2*k+1)*factorial(2*k+1)) for k in range(13))


def smooth_results():
    assert np.array_equal(np.round(sinc(X), 6), Y)
    exact = sinc_integral()
    rows = []
    for n in 2**np.arange(1, 9):
        for method in ("left", "right", "middle", "T", "S", "G2", "G3", "G4"):
            value = integrate(sinc, 0, 2, n, method)
            rows.append((n, method, value, abs(value-exact)))
    return rows


def singular(x):
    return 1 / ((1+x)*np.sqrt(x))


def regular(t):
    return 2 / (1+t*t)


def singular_results():
    rows = []
    for n in 2**np.arange(0, 11):
        for form, f in [("Исходный", singular), ("Замена", regular)]:
            for method in ("middle", "G2"):
                value = integrate(f, 0, 1, n, method)
                rows.append((n, form, method, value, abs(value-pi/2)))
    return rows


def wave(x):
    return np.sin(100*x) / (1+x)


def wave_reference(terms=10):
    z = 100j
    value = sum(factorial(k)*(np.exp(z)/2**(k+1) - 1)/z**(k+1)
                for k in range(terms))
    return value.imag


def wave_results():
    ref = wave_reference()
    rows = []
    for n in 2**np.arange(3, 11):
        for method in ("S", "G4"):
            value = integrate(wave, 0, 1, n, method)
            rows.append((n, method, value, abs(value-ref)))
    return rows


def monte_carlo(f, a, b, n, rng):
    values = (b-a) * f(rng.uniform(a, b, size=n))
    return values.mean(), values.std(ddof=1) / sqrt(n)


def mc_results(seed=406):
    rng = np.random.default_rng(seed)
    rows = []
    for n in (100, 1000, 10000, 100000, 1000000):
        val, se = monte_carlo(regular, 0, 1, n, rng)
        rows.append((n, val, abs(val-pi/2), se, val-1.96*se, val+1.96*se))
    return rows


def mc_rms(repeats=100, seed=407):
    rng = np.random.default_rng(seed)
    sigma = sqrt(1 + pi/2 - pi**2/4)
    rows = []
    for n in (100, 300, 1000, 3000, 10000, 30000, 100000):
        errors = [monte_carlo(regular, 0, 1, n, rng)[0] - pi/2 for _ in range(repeats)]
        rows.append((n, np.sqrt(np.mean(np.square(errors))), sigma/sqrt(n)))
    return rows


def save_csv(folder, name, headers, rows):
    with (folder / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(headers)
        writer.writerows(rows)


def print_rows(headers, rows):
    print("   ".join(headers))
    for row in rows:
        print("   ".join(f"{v:.12g}" if isinstance(v, float) else str(v) for v in row))


def save_plot(folder, name, fig, ax, xlabel, ylabel, columns):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_axisbelow(True)
    ax.grid(color="#dce3e9", linewidth=0.75)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=columns,
              frameon=False, handlelength=2.1, columnspacing=1.5, fontsize=10)
    fig.savefig(folder / (name + ".pdf"))
    fig.savefig(folder / (name + ".png"), dpi=180)


def axes():
    plt.rcParams["pdf.fonttype"] = 42
    fig, ax = plt.subplots(figsize=(8.6, 4.2))
    fig.subplots_adjust(left=0.12, right=0.97, bottom=0.16, top=0.80)
    return fig, ax


def plot_smooth(folder, rows):
    fig, ax = axes()
    labels = ["Средние прямоугольники", "Трапеции", "Симпсон", "Гаусс, 2 узла",
              "Гаусс, 3 узла", "Гаусс, 4 узла"]
    colors = ["#006e60", "#cd5800", "#115aa3", "#9d336f", "#5941b1", "#394656"]
    for method, label, color, marker in zip(("middle", "T", "S", "G2", "G3", "G4"),
                                             labels, colors, "os^vDP"):
        points = [(n, e) for n, key, _, e in rows if key == method and e > 5e-16]
        ax.loglog(*zip(*points), marker=marker, color=color, label=label, markersize=5)
    ns = 2**np.arange(1, 9)
    ax.set_xticks(ns, ns)
    ax.minorticks_off()
    save_plot(folder, "smooth", fig, ax, "Число интервалов n", "Абсолютная ошибка", 3)


def plot_singular(folder, rows):
    fig, ax = axes()
    for form, dash, note in [("Исходный", "--", "без замены"), ("Замена", "-", "после замены")]:
        for method, name, color, marker in [("middle", "Прямоугольники", "#115aa3", "o"),
                                             ("G2", "Гаусс, 2 узла", "#ae3f16", "s")]:
            points = [(n, e) for n, f, key, _, e in rows
                      if f == form and key == method and e > 1e-14]
            ax.loglog(*zip(*points), color=color, ls=dash, marker=marker,
                      markersize=4.5, label=name + " " + note)
    ax.axhline(1e-4, color="#596274", lw=1.2, ls=":")
    ax.text(0.98, 1.65e-4, r"$\varepsilon=10^{-4}$", ha="right",
            transform=ax.get_yaxis_transform(), color="#394656")
    ns = 2**np.arange(11)
    ax.set_xticks(ns, ns)
    ax.minorticks_off()
    save_plot(folder, "singular", fig, ax, "Число интервалов n", "Абсолютная ошибка", 2)


def plot_wave(folder):
    fig, ax = axes()
    x = np.linspace(0, 1, 3001)
    nodes = np.linspace(0, 1, 17)
    ax.plot(x, wave(x), color="#115aa3", lw=1.7, label=r"$\sin(100x)/(1+x)$")
    ax.plot(nodes, wave(nodes), "o--", color="#ae3f16", markersize=4.5,
            label="Значения в узлах при n = 16")
    ax.axhline(0, color="#495265", lw=0.8, zorder=0)
    ax.set_xlim(0, 1)
    save_plot(folder, "wave", fig, ax, "x", "Значение функции", 2)


def plot_mc(folder, rows):
    fig, ax = axes()
    n, rms, theory = np.array(rows).T
    ax.loglog(n, theory, "--", color="#ae3f16", lw=2, label=r"$\sigma/\sqrt{N}$")
    ax.loglog(n, rms, "o-", color="#115aa3", lw=1.3, label="По 100 независимым выборкам")
    save_plot(folder, "monte_carlo", fig, ax, "Объём выборки N",
              "Среднеквадратичная ошибка", 2)


def main():
    folder = Path(__file__).resolve().parent / "results"
    folder.mkdir(exist_ok=True)
    check_rules()
    tab, smooth = table_results(), smooth_results()
    special, waves = singular_results(), wave_results()
    mc, rms = mc_results(), mc_rms()
    save_csv(folder, "nodes", ["x", "f(x)"], zip(X, Y))
    save_csv(folder, "table", ["Метод", "Значение"], tab)
    headers = ["n", "Метод", "Интеграл", "Ошибка"]
    save_csv(folder, "smooth", headers, smooth)
    save_csv(folder, "singular", ["n", "Вид", *headers[1:]], special)
    save_csv(folder, "wave", headers, waves)
    save_csv(folder, "monte_carlo", ["N", "Интеграл", "Ошибка", "SE", "Нижняя", "Верхняя"], mc)
    save_csv(folder, "rmse", ["N", "СКО по 100 сериям", "Теория"], rms)
    print_rows(["VII.9.5а"], tab)
    print_rows(["Аналитическая функция, n = 8"], [r for r in smooth if r[0] == 8])
    print_rows(["VII.9.8а, n = 2"], [r for r in special if r[0] == 2])
    print_rows(["VII.9.10а"], waves)
    print_rows(["Монте-Карло", "N, оценка, ошибка, SE, границы интервала"], mc)
    plot_smooth(folder, smooth)
    plot_singular(folder, special)
    plot_wave(folder)
    plot_mc(folder, rms)
    plt.show()


if __name__ == "__main__":
    main()
