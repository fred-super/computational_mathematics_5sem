import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


YEARS = np.arange(1910, 2010, 10)
POPULATION = np.array([
    92_228_496, 106_021_537, 123_202_624, 132_164_569, 151_325_798,
    179_323_175, 203_211_926, 226_545_805, 248_709_873, 281_421_906
], dtype=float)
TARGET = 2010
ACTUAL = 308_745_538
T = (YEARS - YEARS[0]) / 10
TARGET_T = (TARGET - YEARS[0]) / 10


def divided_differences(x, y):
    coef = np.array(y, dtype=float, copy=True)
    for k in range(1, len(x)):
        coef[k:] = (coef[k:] - coef[k-1:-1]) / (x[k:] - x[:-k])
    return coef


def newton(x, coef, t):
    value = np.full_like(t, coef[-1], dtype=float)
    for k in range(len(coef) - 2, -1, -1):
        value = coef[k] + (t - x[k]) * value
    return value


def thomas(lower, diag, upper, rhs):
    n = len(diag)
    if n == 0 or len(rhs) != n or len(lower) != n-1 or len(upper) != n-1:
        raise ValueError("Несогласованные размеры трёхдиагональной системы")
    b = np.array(diag, dtype=float, copy=True)
    d = np.array(rhs, dtype=float, copy=True)

    for i in range(1, n):
        if b[i-1] == 0:
            raise ArithmeticError("Нулевой ведущий элемент при прогонке")
        factor = lower[i-1] / b[i-1]
        b[i] -= factor * upper[i-1]
        d[i] -= factor * d[i-1]

    if b[-1] == 0:
        raise ArithmeticError("Нулевой последний элемент при прогонке")
    z = np.empty(n)
    z[-1] = d[-1] / b[-1]
    for i in range(n-2, -1, -1):
        z[i] = (d[i] - upper[i] * z[i+1]) / b[i]
    return z


def spline_moments(x, y, slopes=None):
    h = np.diff(x)
    if len(h) == 0 or np.any(h <= 0):
        raise ValueError("Нужны как минимум два возрастающих узла")
    delta = np.diff(y) / h
    lower, upper = h.copy().astype(float), h.copy().astype(float)
    diag = np.ones(len(x))
    rhs = np.zeros(len(x))
    diag[1:-1] = 2 * (h[:-1] + h[1:])
    rhs[1:-1] = 6 * np.diff(delta)
    if slopes is None:
        upper[0] = lower[-1] = 0
    else:
        diag[0], diag[-1] = 2*h[0], 2*h[-1]
        rhs[0] = 6 * (delta[0] - slopes[0])
        rhs[-1] = 6 * (slopes[1] - delta[-1])
    return thomas(lower, diag, upper, rhs)


def spline(x, y, moments, t):
    i = np.clip(np.searchsorted(x, t, side="right") - 1, 0, len(x)-2)
    h = x[i+1] - x[i]
    u = (t - x[i]) / h
    v = 1 - u
    correction = (v**3 - v)*moments[i] + (u**3 - u)*moments[i+1]
    return v*y[i] + u*y[i+1] + h**2 * correction / 6


def least_squares(x, y, degree):
    center = np.mean(x)
    design = np.vander(x - center, degree + 1, increasing=True)
    Q, R = np.linalg.qr(design, mode="reduced")
    projection = Q.T @ y
    coef = np.zeros(degree+1)
    for i in range(degree, -1, -1):
        coef[i] = (projection[i] - R[i, i+1:] @ coef[i+1:]) / R[i, i]
    return center, coef


def polynomial(model, t):
    center, coef = model
    value = np.zeros_like(t, dtype=float)
    for c in coef[::-1]:
        value = value * (t - center) + c
    return value


def validate_degrees(x, y):
    errors = []
    for stop in range(5, len(x)):
        predictions = [polynomial(least_squares(x[:stop], y[:stop], m), x[stop])
                       for m in (1, 2, 3)]
        errors.append(np.abs(np.array(predictions) - y[stop]))
    return np.array(errors)


def fit_models(x, y):
    errors = validate_degrees(x, y)
    degree = int(np.argmin(errors.mean(axis=0))) + 1
    return divided_differences(x, y), spline_moments(x, y), least_squares(x, y, degree)


def predictions(models, t):
    coef, moments, model = models
    return {
        "Ньютон": newton(T, coef, t),
        "Кубический сплайн": spline(T, POPULATION, moments, t),
        f"МНК, степень {len(model[1])-1}": polynomial(model, t),
    }


def alternative_predictions():
    delta = np.diff(POPULATION) / np.diff(T)
    clamped = spline_moments(T, POPULATION, (delta[0], delta[-1]))
    return {
        "Сплайн с заданными наклонами": spline(T, POPULATION, clamped, TARGET_T),
        "МНК, степень 3": polynomial(least_squares(T, POPULATION, 3), TARGET_T),
    }


def comparison(estimates):
    return [(label, float(p), abs(float(p)-ACTUAL), 100*abs(float(p)-ACTUAL)/ACTUAL)
            for label, p in estimates.items()]


def display(rows):
    print(f"{'Метод':31} {'Прогноз':>12} {'Абс. ошибка':>13} {'Ошибка, %':>11}")
    for label, value, error, percent in rows:
        print(f"{label:31} {value:12.0f} {error:13.0f} {percent:11.4f}")


def save_csv(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        writer.writerows(rows)


def save_tables(folder, models):
    folder.mkdir(exist_ok=True, parents=True)
    coef, moments, model = models
    save_csv(folder / "nodes.csv", ["Год", "Население", "Разделённая разность", "Момент"],
             zip(YEARS, POPULATION.astype(int), coef, moments))
    columns = ["Метод", "Прогноз", "Абсолютная ошибка", "Относительная ошибка, %"]
    save_csv(folder / "forecast.csv", columns, comparison(predictions(models, TARGET_T)))
    save_csv(folder / "alternatives.csv", columns, comparison(alternative_predictions()))
    errors = validate_degrees(T, POPULATION)
    rows = [[year, *values] for year, values in zip(YEARS[5:], errors)]
    rows.append(["Средняя абсолютная ошибка", *errors.mean(axis=0)])
    save_csv(folder / "validation.csv", ["Год", "Степень 1", "Степень 2", "Степень 3"], rows)


def plot_population(models, zoom=False):
    fig, ax = plt.subplots(figsize=(9, 4.65))
    fig.subplots_adjust(left=0.1, right=0.97, bottom=0.15, top=0.83)
    start = 1980 if zoom else 1910
    dates = np.linspace(start, TARGET, 1001)
    estimates = predictions(models, (dates - YEARS[0]) / 10)
    colors = ["#ae3f16", "#115aa3", "#00816d"]
    ax.axvspan(2000, TARGET, color="#eaeff5", zorder=0)
    for (label, values), color in zip(estimates.items(), colors):
        if zoom and label == "Ньютон":
            continue
        ax.plot(dates, values/1e6, color=color, lw=2.2, label=label,
                ls="--" if label.startswith("МНК") else "-")
        ax.scatter(TARGET, values[-1]/1e6, color=color, s=35, zorder=5)
        if zoom or label == "Ньютон":
            ax.annotate(f"{values[-1]/1e6:.2f}".replace(".", ","),
                        (TARGET, values[-1]/1e6), xytext=(8, 6 if zoom and label.startswith("Куб") else -3),
                        textcoords="offset points", color=color, fontsize=10)
    ax.scatter(YEARS, POPULATION/1e6, s=27, c="#1d2534", zorder=4, label="Переписи")
    ax.scatter(TARGET, ACTUAL/1e6, color="#70288b", marker="D", s=45, zorder=6, label="Факт 2010")
    if zoom:
        ax.annotate("308,75", (TARGET, ACTUAL/1e6), xytext=(8, -9),
                    textcoords="offset points", color="#70288b", fontsize=10)
    ax.set_xlim(start - (0.5 if zoom else 2), 2013 if zoom else 2020)
    ax.set_ylim((210, 327) if zoom else (50, 900))
    ax.set_xticks(np.arange(start, TARGET+1, 5 if zoom else 10))
    ax.set_xlabel("Год", fontsize=11)
    ax.set_ylabel("Население, млн человек", fontsize=11)
    ax.grid(color="#dce3e9", lw=0.7)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.025), ncol=5,
              frameon=False, handlelength=2.1, columnspacing=1.3, fontsize=10)
    return fig


def save_figures(folder, models):
    folder.mkdir(exist_ok=True, parents=True)
    plt.rcParams["pdf.fonttype"] = 42
    for filename, zoom in [("population", False), ("detail", True)]:
        fig = plot_population(models, zoom)
        fig.savefig(folder / (filename + ".pdf"))
        fig.savefig(folder / (filename + ".png"), dpi=200)


def main():
    models = fit_models(T, POPULATION)
    print("Контрольное значение за 2010 год", ACTUAL)
    display(comparison(predictions(models, TARGET_T)))
    print("\nДополнительное сравнение")
    display(comparison(alternative_predictions()))
    folder = Path(__file__).resolve().parent / "results"
    save_tables(folder, models)
    save_figures(folder, models)
    plt.show()


if __name__ == "__main__":
    main()
