"""Лабораторная работа № 2. Решение СЛАУ девятью методами."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator
from numpy.linalg import norm


def variant_c():
    """Вариант «с» задачи II.10.5, система из пункта «д» при a = 30."""
    i = np.arange(1, 101)
    distance = np.abs(i[:, None] - i[None, :])
    A = (distance <= 4).astype(float)
    np.fill_diagonal(A, 30)
    return A, i.astype(float)


def read_system(path):
    """Текстовый файл с расширенной матрицей [A | f], без строки размера."""
    data = np.loadtxt(path, ndmin=2, encoding="utf-8-sig")
    n, m = data.shape
    if n == 0 or m != n + 1 or not np.isfinite(data).all():
        raise ValueError("Ожидается n строк по n+1 конечных чисел.")
    return data[:, :-1].copy(), data[:, -1].copy()


def substitution(T, b, lower):
    """Прямая или обратная подстановка в треугольной системе."""
    x = np.zeros_like(b)
    n = len(b)
    indices = range(n) if lower else range(n - 1, -1, -1)
    for i in indices:
        if T[i, i] == 0:
            raise ArithmeticError("Нулевой диагональный элемент")
        x[i] = (b[i] - T[i] @ x) / T[i, i]
    return x


def gauss(A, f):
    M = np.column_stack((A, f))
    n = len(f)
    for j in range(n):
        pivot = j + np.argmax(np.abs(M[j:, j]))
        if M[pivot, j] == 0:
            raise ArithmeticError("Вырожденная матрица")
        M[[j, pivot]] = M[[pivot, j]]
        factors = M[j+1:, j] / M[j, j]
        M[j+1:, j:] -= factors[:, None] * M[j, j:]
    return substitution(M[:, :-1], M[:, -1], lower=False)


def lu(A, f):
    # Алгоритм Дулитла без перестановок строк.
    n = len(f)
    L, U = np.eye(n), np.zeros_like(A)
    for j in range(n):
        U[j, j:] = A[j, j:] - L[j, :j] @ U[:j, j:]
        if U[j, j] == 0:
            raise ArithmeticError("LU без перестановок неприменимо")
        L[j+1:, j] = (A[j+1:, j] - L[j+1:, :j] @ U[:j, j]) / U[j, j]
    y = substitution(L, f, lower=True)
    return substitution(U, y, lower=False)


# Итерационные методы выдают очередное приближение после каждого шага.
def jacobi(A, f):
    x = np.zeros_like(f)
    while True:
        x = x + (f - A @ x) / A.diagonal()
        yield x


def relaxation(A, f, omega):
    # При omega = 1 эта же формула задаёт метод Зейделя.
    x = np.zeros_like(f)
    while True:
        for i in range(len(f)):
            x[i] += omega * (f[i] - A[i] @ x) / A[i, i]
        yield x


def steepest_descent(A, f):
    x = np.zeros_like(f)
    while True:
        r = f - A @ x
        alpha = (r @ r) / (r @ (A @ r))
        x = x + alpha * r
        yield x


def minimal_residual(A, f):
    x = np.zeros_like(f)
    while True:
        r = f - A @ x
        v = A @ r
        alpha = (v @ r) / (v @ v)
        if alpha == 0:
            raise ArithmeticError("Нулевой шаг метода минимальных невязок")
        x = x + alpha * r
        yield x


def conjugate_gradient(A, f):
    x = np.zeros_like(f)
    r = f.copy()
    p = r.copy()
    while True:
        v = A @ p
        alpha = (r @ r) / (p @ v)
        x = x + alpha * p
        yield x
        r_new = r - alpha * v
        beta = (r_new @ r_new) / (r @ r)
        p = r_new + beta * p
        r = r_new


def bicgstab(A, f, tol):
    x = np.zeros_like(f)
    r = f.copy()
    shadow = r.copy()
    p = r.copy()
    rho = shadow @ r
    while True:
        v = A @ p
        if rho == 0 or shadow @ v == 0:
            raise ArithmeticError("Срыв BiCGSTAB при вычислении шага")
        alpha = rho / (shadow @ v)
        s = r - alpha * v
        half = x + alpha * p
        # При решении на первом подшаге стабилизация уже не нужна.
        if norm(s) <= tol and norm(f - A @ half) <= tol:
            yield half
            return
        t = A @ s
        if t @ t == 0 or t @ s == 0:
            raise ArithmeticError("Срыв стабилизации BiCGSTAB")
        w = (t @ s) / (t @ t)
        x = half + w * s
        yield x
        r = s - w * t
        rho_new = shadow @ r
        beta = (rho_new / rho) * (alpha / w)
        p = r + beta * (p - w * v)
        rho = rho_new


def iterate(steps, A, f, tol, limit):
    history = [norm(f)]
    if history[0] <= tol:
        return np.zeros_like(f), history
    for x in steps:
        # Контролируем истинную невязку, включая методы с рекуррентной r.
        error = norm(f - A @ x)
        if not np.isfinite(error):
            raise ArithmeticError("Невязка вышла за пределы числового диапазона")
        history.append(error)
        if error <= tol:
            return x, history
        if len(history) - 1 >= limit:
            break
    raise ArithmeticError(f"За {limit} итераций точность не достигнута")


def solve_all(A, f, tol=1e-10, omega=1.1, limit=10000):
    A, f = np.asarray(A, dtype=float), np.asarray(f, dtype=float)
    if f.ndim != 1 or f.size == 0 or A.shape != (f.size, f.size):
        raise ValueError("Проверьте размеры A и f.")
    if not np.isfinite(A).all() or not np.isfinite(f).all():
        raise ValueError("Все коэффициенты должны быть конечными.")
    if not (0 < tol < np.inf and 0 < omega < 2 and limit >= 1):
        raise ValueError("Нужны tol > 0, 0 < omega < 2, limit >= 1.")
    spd = np.array_equal(A, A.T) and np.linalg.eigvalsh(A)[0] > 0
    direct = {"Гаусс": gauss, "LU": lu}
    iterative = {
        "Якоби": jacobi(A, f),
        "Зейдель": relaxation(A, f, 1),
        "SOR": relaxation(A, f, omega),
        "Градиентный спуск": steepest_descent(A, f),
        "Минимальные невязки": minimal_residual(A, f),
        "Сопряжённые градиенты": conjugate_gradient(A, f),
        "BiCGSTAB": bicgstab(A, f, tol),
    }
    solutions, histories, failures = {}, {}, {}
    for name in [*direct, *iterative]:
        try:
            with np.errstate(over="raise", divide="raise", invalid="raise"):
                if name in direct:
                    solutions[name] = direct[name](A, f)
                else:
                    if name in ("Якоби", "Зейдель", "SOR") and 0 in A.diagonal():
                        raise ArithmeticError("Есть нуль на диагонали")
                    if name in ("Градиентный спуск", "Сопряжённые градиенты") and not spd:
                        raise ArithmeticError("Нужна симметричная положительно определённая матрица")
                    solutions[name], histories[name] = iterate(iterative[name], A, f, tol, limit)
        except ArithmeticError as exc:
            failures[name] = str(exc)
    return solutions, histories, failures


def summary(A, f, results):
    solutions, histories, failures = results
    print(f"{'Метод':24} {'Шаги':>6}     ||f - Ax||₂")
    for name, x in solutions.items():
        k = len(histories[name]) - 1 if name in histories else "—"
        print(f"{name:24} {k:>6}     {norm(f-A@x):.5e}")
    for name, reason in failures.items():
        print(f"{name:24} {reason}")


def plot_history(histories, tol, omega):
    plt.rcParams["pdf.fonttype"] = 42
    groups = [
        [("Якоби", "#1555a4", "o"), ("Зейдель", "#00816e", "s"), ("SOR", "#c35113", "^")],
        [("Градиентный спуск", "#2050a7", "o"), ("Минимальные невязки", "#c44817", "s"),
         ("Сопряжённые градиенты", "#00816e", "^"), ("BiCGSTAB", "#853599", "D")],
    ]
    for number, group in enumerate(groups, 1):
        fig, ax = plt.subplots(figsize=(8.6, 4.65), layout="constrained")
        ax.set_yscale("log")
        ax.axhline(tol, color="#555555", lw=1, ls=":")
        for name, color, marker in group:
            if name not in histories:
                continue
            y = np.array(histories[name])
            label = f"SOR (ω = {omega:g})" if name == "SOR" else name
            # При точном нуле показываем отдельную отметку под порогом.
            zeros = np.flatnonzero(y == 0)
            if zeros.size:
                ax.scatter(zeros, np.full(zeros.size, tol/10), color=color, marker="x")
                label += " (× = 0)"
            dashed = name == "Минимальные невязки"
            every = (int(dashed), 2) if name in ("Градиентный спуск", "Минимальные невязки") else 1
            ax.plot(np.where(y > 0, y, np.nan), color=color, marker=marker,
                    ls="--" if dashed else "-", lw=1.8, ms=5.5, markevery=every,
                    markerfacecolor="white" if dashed else color, label=label)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=12, integer=True))
        ax.set_xlabel("Номер итерации $k$", fontsize=12)
        ax.set_ylabel(r"Норма невязки $\|f-Ax^{(k)}\|_2$", fontsize=12)
        ax.grid(True, color="#dfe4ea", lw=0.7)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc="lower left", bbox_to_anchor=(0, 1.01, 1, 0.1),
                      mode="expand", ncol=3 if number == 1 else 2, frameon=False, fontsize=11)
        yield number, fig


def export(folder, results, tol, omega):
    solutions, histories, failures = results
    folder.mkdir(exist_ok=True, parents=True)
    for filename, rows, start in [("solutions.csv", solutions, 1), ("residuals.csv", histories, 0)]:
        with (folder / filename).open("w", newline="", encoding="utf-8-sig") as file:
            table = csv.writer(file)
            table.writerow(["i" if start else "k", *rows])
            for i in range(max(map(len, rows.values()), default=0)):
                table.writerow([i + start, *(v[i] if i < len(v) else "" for v in rows.values())])
    for number, fig in plot_history(histories, tol, omega):
        fig.savefig(folder / f"residuals_{number}.pdf")
        fig.savefig(folder / f"residuals_{number}.png", dpi=200)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", type=Path, help="Файл с расширенной матрицей [A | f]")
    parser.add_argument("--tol", type=float, default=1e-10)
    parser.add_argument("--omega", type=float, default=1.1)
    parser.add_argument("--limit", type=int, default=10000)
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--show", action="store_true", help="Открыть графики на экране")
    args = parser.parse_args()
    try:
        A, f = read_system(args.system) if args.system else variant_c()
        results = solve_all(A, f, args.tol, args.omega, args.limit)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    summary(A, f, results)
    export(args.out, results, args.tol, args.omega)
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
