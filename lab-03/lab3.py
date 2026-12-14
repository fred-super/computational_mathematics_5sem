import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import matplotlib.pyplot as plt
import numpy as np
from numpy import arctan, cos, exp, log, sin, sqrt
from numpy.linalg import norm, solve

TOL = 1e-10
LIMIT = 2000


@dataclass
class Problem:
    name: str
    interval: tuple
    F: Callable
    J: Callable
    phi: Callable
    lift: Callable
    component: int

    def reduced(self, t):
        return self.F(self.lift(t))[self.component]


def scalar(name, interval, f, df, phi):
    return Problem(name, interval, lambda z: np.array([f(z[0])]),
                   lambda z: np.array([[df(z[0])]]),
                   lambda z: np.array([phi(z[0])]), lambda t: np.array([t]), 0)


def f_d(x):
    return arctan(x - 1) + 2*x


def f_i(x):
    return x**2 - exp(x)/5


def system4(z):
    x, y = z
    return np.array([cos(x - 1) + y - 0.5, x - cos(y) - 3])


def jacobian4(z):
    x, y = z
    return np.array([[-sin(x - 1), 1], [1, sin(y)]])


def b(x):
    return 0.5 - cos(x - 1)


def system6(z):
    x, y = z
    return np.array([(x - 1.4)**2 - (y - 0.6)**2 - 1,
                     4.2*x**2 + 8.8*y**2 - 1.42])


def jacobian6(z):
    x, y = z
    return np.array([[2*(x - 1.4), -2*(y - 0.6)], [8.4*x, 17.6*y]])


def g(y):
    return 1.4 - sqrt(1 + (y - 0.6)**2)


def branch6(interval, sign):
    def phi(z):
        x, y = z
        return np.array([g(y), sign * sqrt((1.42 - 4.2*x*x)/8.8)])

    name = "6б−" if sign < 0 else "6б+"
    return Problem(name, interval, system6, jacobian6, phi,
                   lambda y: np.array([g(y), y]), 1)


def problems():
    def df_i(x):
        return 2*x - exp(x)/5

    return [
        scalar("3д", (0, 0.5), f_d, lambda x: 2 + 1/(1+(x-1)**2),
               lambda x: -arctan(x-1)/2),
        scalar("3и₁", (-0.5, -0.3), f_i, df_i, lambda x: -exp(x/2)/sqrt(5)),
        scalar("3и₂", (0.5, 0.7), f_i, df_i, lambda x: exp(x/2)/sqrt(5)),
        scalar("3и₃", (4.5, 5), f_i, df_i, lambda x: log(5*x*x)),
        Problem("4в", (3.25, 3.5), system4, jacobian4,
                lambda z: np.array([3 + cos(z[1]), b(z[0])]),
                lambda x: np.array([x, b(x)]), 1),
        branch6((-0.41, -0.39), -1),
        branch6((0.3, 0.33), 1),
    ]


def residual(p, z):
    return norm(p.F(z), np.inf)


def bisect(p, tol):
    left, right = p.interval
    fl, fr = p.reduced(left), p.reduced(right)
    if fl * fr > 0:
        raise ValueError("На концах отрезка должны быть разные знаки")
    if fl == 0 or fr == 0:
        return [p.lift(left if fl == 0 else right)]
    path = []
    for _ in range(LIMIT):
        mid = (left + right) / 2
        z = p.lift(mid)
        path.append(z)
        if residual(p, z) <= tol:
            return path
        fm = p.reduced(mid)
        if fl * fm < 0:
            right = mid
        else:
            left, fl = mid, fm
    raise ArithmeticError("Бисекция не достигла точности")


def variational_step(p, z):
    f = p.F(z)
    grad = p.J(z).T @ f
    energy = f @ f / 2
    step = 1.0
    for _ in range(60):
        candidate = z - step * grad
        trial = p.F(candidate)
        if trial @ trial / 2 <= energy - 0.1 * step * (grad @ grad):
            return candidate
        step *= 0.5
    raise ArithmeticError("Не удалось подобрать шаг спуска")


def iterate(p, method, tol):
    z = p.lift(sum(p.interval) / 2)
    path = [z]
    if method == "Модифицированный Ньютон":
        J0 = p.J(z)
    for k in range(LIMIT + 1):
        if residual(p, z) <= tol:
            return path
        if k == LIMIT:
            break
        if method == "Простая итерация":
            z = p.phi(z)
        elif method == "Ньютон":
            z = z - solve(p.J(z), p.F(z))
        elif method == "Модифицированный Ньютон":
            z = z - solve(J0, p.F(z))
        elif method == "Вариационный метод":
            z = variational_step(p, z)
        else:
            raise ValueError(method)
        if not np.isfinite(z).all():
            raise ArithmeticError("Некорректное приближение")
        path.append(z)
    raise ArithmeticError(f"{p.name}, {method}: достигнут предел итераций")


METHODS = ["Бисекция", "Простая итерация", "Ньютон",
           "Модифицированный Ньютон", "Вариационный метод"]


def calculate(tasks, tol=TOL):
    results = {}
    for p in tasks:
        results[p.name] = {METHODS[0]: bisect(p, tol)}
        for method in METHODS[1:]:
            results[p.name][method] = iterate(p, method, tol)
    return results


def display_results(tasks, results):
    for p in tasks:
        print(p.name)
        for method, path in results[p.name].items():
            answer = " ".join(f"{v: .11f}" for v in path[-1])
            print(f"{method:25} k={len(path)-1:3}   {answer:30}  R={residual(p, path[-1]):.3e}")


def save_tables(tasks, results, folder):
    folder.mkdir(exist_ok=True, parents=True)
    with (folder / "solutions.csv").open("w", encoding="utf-8-sig", newline="") as out, \
         (folder / "iterations.csv").open("w", encoding="utf-8-sig", newline="") as log_file:
        summary, history = csv.writer(out), csv.writer(log_file)
        columns = ["Задача", "Метод", "k", "x", "y", "Невязка"]
        summary.writerow(columns)
        history.writerow(columns)
        for p in tasks:
            for method, path in results[p.name].items():
                for k, z in enumerate(path):
                    row = [p.name, method, k, z[0], z[1] if len(z) == 2 else "", residual(p, z)]
                    history.writerow(row)
                summary.writerow(row)


def format_axes(ax, xlabel, ylabel):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(color="#dce3e9", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def roots_figure(tasks, results):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.1), layout="constrained")
    for ax, func, bounds, subset, title in [
        (axes[0], f_d, (-0.5, 1), tasks[:1], r"3д. $\arctan(x-1)+2x$"),
        (axes[1], f_i, (-1, 5), tasks[1:4], r"3и. $x^2-e^x/5$"),
    ]:
        xx = np.linspace(*bounds, 800)
        ax.axhline(0, color="#677583", lw=1)
        ax.plot(xx, func(xx), color="#175e9e", lw=2)
        for p in subset:
            x = results[p.name]["Ньютон"][-1][0]
            ax.axvspan(*p.interval, color="#219283", alpha=0.13)
            ax.scatter(x, 0, color="#b83d1a", zorder=3)
            ax.annotate(f"{x:.4f}", (x, 0), xytext=((-23 if x > 4 else 0), -19),
                        textcoords="offset points", ha="center", fontsize=10)
        ax.set_title(title, fontsize=13)
        format_axes(ax, "$x$", "$f(x)$")
    return fig


def curves_figure(tasks, results):
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.7), layout="constrained")
    xx = np.linspace(2, 4.1, 500)
    yy = np.linspace(-0.2, 1.65, 500)
    left.plot(xx, b(xx), lw=2, color="#185598", label=r"$y=0.5-\cos(x-1)$")
    left.plot(3 + cos(yy), yy, lw=2, color="#c34e18", label=r"$x=3+\cos y$")
    left.set_title("IV.12.4 (в)")
    theta = np.linspace(0, 2*np.pi, 700)
    right.plot(sqrt(1.42/4.2)*cos(theta), sqrt(1.42/8.8)*sin(theta),
               lw=2, color="#185598", label="Эллипс")
    yy = np.linspace(-0.53, 0.53, 500)
    right.plot(g(yy), yy, lw=2, color="#c34e18", label="Гипербола")
    right.set_title("IV.12.6 (б)")
    for ax, subset in [(left, tasks[4:5]), (right, tasks[5:])]:
        for p in subset:
            x, y = results[p.name]["Ньютон"][-1]
            ax.scatter(x, y, color="#101c2c", zorder=4, s=35)
            ax.annotate(p.name, (x, y), xytext=(14, -5 if y > 0 else 10),
                        textcoords="offset points")
        format_axes(ax, "$x$", "$y$")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), frameon=False, ncol=2)
    return fig


def convergence_figure(tasks, results):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5))
    styles = [("#1464a0", "o"), ("#c34b16", "s"), ("#097767", "D"),
              ("#80379a", "^"), ("#60682a", "v")]
    for ax, p in zip(axes.flat, [tasks[0], tasks[3], tasks[4], tasks[6]]):
        for (method, path), (color, marker) in zip(results[p.name].items(), styles):
            y = [max(1e-14, residual(p, z)) for z in path]
            ax.semilogy(y, marker=marker, markevery=max(1, len(y)//12), ms=4,
                        lw=1.5, color=color, label=method)
        ax.axhline(TOL, lw=1, color="#555555", ls=":")
        ax.set_ylim(2e-15, 3)
        ax.set_title(p.name, loc="left")
        format_axes(ax, "Итерация $k$", "$R_k$")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center",
               ncol=3, frameon=False, fontsize=10.5)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    return fig


def save_figures(tasks, results, folder):
    folder.mkdir(exist_ok=True, parents=True)
    plt.rcParams["pdf.fonttype"] = 42
    for name, plot in [("roots", roots_figure), ("curves", curves_figure),
                       ("convergence", convergence_figure)]:
        fig = plot(tasks, results)
        fig.savefig(folder / (name + ".pdf"))
        fig.savefig(folder / (name + ".png"), dpi=180)


def main():
    tasks = problems()
    results = calculate(tasks)
    display_results(tasks, results)
    folder = Path(__file__).resolve().parent / "results"
    save_tables(tasks, results, folder)
    save_figures(tasks, results, folder)
    plt.show()


if __name__ == "__main__":
    main()
