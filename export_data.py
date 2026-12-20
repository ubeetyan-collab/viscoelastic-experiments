# -*- coding: utf-8 -*-
"""Экспорт результатов вычислительного эксперимента в CSV (для репозитория).

Запуск: python experiment/export_data.py
Результат: experiment/data/*.csv
"""
import os
import sys
import csv
import numpy as np
from scipy.integrate import solve_ivp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import viscoelastic_experiments as ve  # noqa: E402

DATA = os.path.join(HERE, "data")
os.makedirs(DATA, exist_ok=True)


def write_csv(name, header, rows):
    path = os.path.join(DATA, name)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for row in rows:
            w.writerow(["%.10g" % v if isinstance(v, (float, np.floating)) else v for v in row])
    print("saved:", path)


def export_creep_relaxation():
    E, eta = 2.0, 4.0
    tau = eta / E
    t = np.linspace(0, 5 * tau, 251)
    J, G, _ = ve.classical_models(E, eta, t)
    J0, G0 = 1.0 / E, E
    header = ["t_over_tau"] + ["J_" + k.replace(" ", "") for k in J] + ["G_" + k.replace(" ", "") for k in G]
    rows = []
    for i in range(t.size):
        rows.append([t[i] / tau] + [J[k][i] / J0 for k in J] + [G[k][i] / G0 for k in G])
    write_csv("creep_relaxation.csv", header, rows)


def export_pipe():
    a, b, c = 0.10, 0.15, 0.20
    mu0, muinf, tau = 1.0e9, 0.4e9, 10.0
    nu1 = nu2 = 0.3
    mu2 = 1.0e9
    p0 = 10.0e6
    prob = ve.TwoLayer(a, b, c, mu0, muinf, tau, nu1, mu2, nu2, p0)

    # история в точках a, b, c
    t = np.linspace(1e-3 * tau, 12 * tau, 121)
    r = np.array([a, b, c])
    u, sr, st = prob.time_fields(t, r)
    rows = []
    for i in range(t.size):
        rows.append([t[i] / tau, u[i, 0] * 1e3, u[i, 1] * 1e3, -sr[i, 1] / p0,
                     st[i, 0] / p0, st[i, 1] / p0, st[i, 2] / p0])
    write_csv("pipe_history.csv",
              ["t_over_tau", "u_a_mm", "u_b_mm", "minus_sigma_r_b_over_p0",
               "sigma_theta_a_over_p0", "sigma_theta_b_over_p0", "sigma_theta_c_over_p0"], rows)

    # профили по радиусу в характерные моменты времени
    rr = np.linspace(a, c, 101)
    times = np.array([1e-3, 1.0, 3.0, 10.0]) * tau
    u, sr, st = prob.time_fields(times, rr)
    rows = []
    for i in range(times.size):
        for j in range(rr.size):
            rows.append([times[i] / tau, rr[j] / a, u[i, j] * 1e3, sr[i, j] / p0, st[i, j] / p0])
    write_csv("pipe_fields.csv",
              ["t_over_tau", "r_over_a", "u_mm", "sigma_r_over_p0", "sigma_theta_over_p0"], rows)


def export_oscillator():
    m, k, G1, u0 = 1.0, 100.0, 2.0, 1.0
    w0 = np.sqrt(k / m)
    t = np.linspace(0, 4.0, 2001)
    rows = []
    sols = {}
    for tau in (0.02, 0.2, 2.0):
        def rhs(t_, y, tau=tau):
            u, v, h = y
            return [v, -(k * u + G1 * h) / m, -h / tau + v]
        sol = solve_ivp(rhs, (0, t[-1]), [u0, 0.0, 0.0], t_eval=t, rtol=1e-10, atol=1e-12)
        sols[tau] = sol.y[0]
        wt = w0 * tau
        c_eff = G1 * tau / (1 + wt ** 2)
        dk = G1 * wt ** 2 / (1 + wt ** 2)
        zeta = c_eff / (2 * np.sqrt((k + dk) * m))
        w = np.sqrt((k + dk) / m)
        wd = w * np.sqrt(1 - zeta ** 2)
        sols[("eff", tau)] = u0 * np.exp(-zeta * w * t) * (np.cos(wd * t) + zeta * w / wd * np.sin(wd * t))
    for i in range(t.size):
        rows.append([t[i], sols[0.02][i], sols[0.2][i], sols[2.0][i],
                     sols[("eff", 0.02)][i], sols[("eff", 0.2)][i], sols[("eff", 2.0)][i]])
    write_csv("oscillator.csv",
              ["t_s", "u_tau_0.02", "u_tau_0.2", "u_tau_2.0",
               "u_eff_tau_0.02", "u_eff_tau_0.2", "u_eff_tau_2.0"], rows)


if __name__ == "__main__":
    export_creep_relaxation()
    export_pipe()
    export_oscillator()
