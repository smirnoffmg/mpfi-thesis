"""Пороги и мощность H1 в шкале наблюдаемой частной ρ Спирмена (z Фишера, Lakens 2017).

Модель протокола v2: ковариаты — 25 дамми соревнований и ранг log LOC (k = 26).
SE(z) = sqrt(c / (n - 3 - k)); c = 1 (Пирсон), c = 1,06 (Bonett, Wright 2000 для Спирмена).
"""
import numpy as np
from scipy.stats import norm

Z = norm.ppf(0.95)  # односторонний α = 0,05


def se(n, k, c):
    return np.sqrt(c / (n - 3 - k))


def bound(rel):
    return 0.3 * np.sqrt(rel)


def zones(n, k, c, rel):
    s = se(n, k, c)
    sig = np.tanh(Z * s)
    inf = np.tanh(np.arctanh(bound(rel)) - Z * s)
    return sig, inf


def power_vs_zero(n, k, c, rho_true, rel):
    s = se(n, k, c)
    return norm.cdf(np.arctanh(rho_true * np.sqrt(rel)) / s - Z)


def power_inferiority(n, k, c, rho_true, rel):
    s = se(n, k, c)
    obs = rho_true * np.sqrt(rel)
    return norm.cdf((np.arctanh(bound(rel)) - np.arctanh(obs)) / s - Z)


def sampling_range(n, k, rho):
    s = se(n, k, 1.0)
    z = np.arctanh(rho)
    return np.tanh(z - 1.96 * s), np.tanh(z + 1.96 * s)


def flag_sim(rho_s, share=0.2, n=2_000_000, seed=0):
    rng = np.random.default_rng(seed)
    r = 2 * np.sin(np.pi * rho_s / 6)
    x = rng.standard_normal(n)
    y = r * x + np.sqrt(1 - r * r) * rng.standard_normal(n)
    fx, fy = x > np.quantile(x, 1 - share), y > np.quantile(y, 1 - share)
    prec = (fx & fy).sum() / fx.sum()
    i, j = rng.integers(0, n, 1_000_000), rng.integers(0, n, 1_000_000)
    pair = np.mean(np.sign(x[i] - x[j]) == np.sign(y[i] - y[j]))
    return prec, pair


if __name__ == "__main__":
    n, k = 456, 26
    print("== Зоны вывода, n = 456, k = 26 ==")
    for rel in (1.0, 0.8, 0.6):
        for c, name in ((1.0, "Пирсон"), (1.06, "Bonett–Wright")):
            sig, inf = zones(n, k, c, rel)
            print(f"rel {rel}: граница {bound(rel):.3f}; {name}: значимо при ρ̂ > {sig:.3f}; "
                  f"«меньше границы» отвергает при ρ̂ < {inf:.3f}")
    print("== Разброс наблюдаемой ρ при истинной 0,3 (95 %) ==")
    for nn, kk in ((456, 26), (260, 26), (20, 0)):
        lo, hi = sampling_range(nn, kk, 0.3)
        print(f"n {nn}, k {kk}: [{lo:.2f}; {hi:.2f}]")
    print("== Мощность теста против нуля, истинная ρ = 0,3 ==")
    for nn, kk in ((260, 26), (260, 32), (456, 26)):
        row = ", ".join(f"rel {rel}: {power_vs_zero(nn, kk, 1.0, 0.3, rel):.3f}" for rel in (1.0, 0.8, 0.6))
        print(f"n {nn}, k {kk}: {row}")
    print("== Мощность при истинной ρ = 0,2, n = 456 ==")
    print(", ".join(f"rel {rel}: {power_vs_zero(456, 26, 1.0, 0.2, rel):.3f}" for rel in (1.0, 0.8, 0.6)))
    print("== Мощность теста «меньше границы», n = 456, rel 0,8 ==")
    for rt in (0.0, 0.1, 0.15):
        print(f"истинная ρ {rt}: {power_inferiority(456, 26, 1.0, rt, 0.8):.3f}")
    print("== Флажок «верхние 20 %» (двумерное нормальное, 2 млн точек, seed 0) ==")
    for rs in (0.0, 0.3, 0.5, 0.7):
        prec, pair = flag_sim(rs)
        print(f"ρ_S {rs}: верно помечено {prec:.3f}, ложных тревог {1 - prec:.3f}, пара упорядочена верно {pair:.3f}")
