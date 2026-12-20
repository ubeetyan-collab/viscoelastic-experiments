# -*- coding: utf-8 -*-
"""
Вычислительные эксперименты по теме «Прикладные задачи вязкоупругости».

Эксперимент 1. Ползучесть и релаксация классических реологических моделей
              (Максвелл, Кельвин–Фойгт, Зенер, Бюргерс) и их дробных аналогов.
Эксперимент 2. Двухслойная толстостенная труба под внутренним давлением:
              принцип соответствия + численное обращение преобразования Лапласа
              методом фиксированного контура Талбота.
Эксперимент 3. Затухающие колебания осциллятора с наследственным демпфированием
              (экспоненциальное ядро, рекуррентное обновление).

Запуск:  python experiment/viscoelastic_experiments.py
Результаты: experiment/figures/*.pdf, *.png и experiment/results.txt
"""
import os
import sys
import numpy as np
from scipy import integrate, special
from scipy.integrate import solve_ivp

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linestyle": ":",
    "legend.fontsize": 8.5,
    "axes.labelsize": 10,
    "axes.titlesize": 10,
    "savefig.bbox": "tight",
})

LINES = []


def log(s=""):
    print(s)
    LINES.append(s)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=200)
    plt.close(fig)


# ----------------------------------------------------------------------------
# Функция Миттаг–Леффлера E_alpha(-x), 0 < alpha <= 1, x >= 0
# (интегральное представление, устойчивое при любых x)
# ----------------------------------------------------------------------------
def mittag_leffler_neg(x, alpha):
    """E_alpha(-x) для 0 < alpha <= 1, x >= 0.

    При x < 0.5 — ряд E_alpha(-x) = sum_k (-x)^k / Gamma(alpha k + 1);
    при x >= 0.5 — интегральное представление
        E_alpha(-x) = (sin(pi alpha)/pi) * int_0^inf exp(-x^(1/alpha) u) u^(alpha-1) /
                      (u^(2 alpha) + 2 cos(pi alpha) u^alpha + 1) du,
    которое заменами u = v^(1/alpha) на [0,1] и u = 1/s на [1,inf)
    сводится к двум гладким интегралам на [0,1].
    """
    x = np.atleast_1d(np.asarray(x, float))
    if alpha >= 1.0 - 1e-12:
        return np.exp(-x)
    c = np.sin(np.pi * alpha) / np.pi
    ca = np.cos(np.pi * alpha)
    res = np.empty_like(x)
    for i, xi in enumerate(x):
        if xi <= 0.0:
            res[i] = 1.0
            continue
        if xi < 0.5:
            s = 0.0
            for kk in range(40):
                s += (-xi) ** kk / special.gamma(alpha * kk + 1.0)
            res[i] = s
            continue
        kap = xi ** (1.0 / alpha)
        f1 = lambda v: np.exp(-kap * v ** (1.0 / alpha)) / (v * v + 2 * ca * v + 1.0)
        f2 = lambda s: (np.exp(-kap / s) * s ** (alpha - 1.0)
                        / (s ** (2 * alpha) + 2 * ca * s ** alpha + 1.0))
        v1, _ = integrate.quad(f1, 0.0, 1.0, limit=100)
        v2, _ = integrate.quad(f2, 0.0, 1.0, limit=100)
        res[i] = c * (v1 / alpha + v2)
    return res


def mittag_leffler_neg_alt(x, alpha):
    """Другое интегральное представление (для взаимной сверки при x >= 0.5):
    E_alpha(-x) = (x sin(pi alpha)/pi) int_0^inf t^(alpha-1) e^-t /
                  (t^(2 alpha) + 2 x cos(pi alpha) t^alpha + x^2) dt."""
    x = np.atleast_1d(np.asarray(x, float))
    c = np.sin(np.pi * alpha) / np.pi
    res = np.empty_like(x)
    for i, xi in enumerate(x):
        f = lambda t: (c * xi * np.exp(-t) * t ** (alpha - 1)
                       / (t ** (2 * alpha) + 2 * xi * np.cos(np.pi * alpha) * t ** alpha + xi ** 2))
        v1, _ = integrate.quad(f, 0.0, 1.0, limit=200)
        v2, _ = integrate.quad(f, 1.0, np.inf, limit=200)
        res[i] = v1 + v2
    return res


def check_mittag_leffler():
    log("Проверка функции Миттаг–Леффлера E_alpha(-x):")
    x = np.logspace(-3, 2, 40)
    e_half = np.max(np.abs(mittag_leffler_neg(x, 0.5) - special.erfcx(x)))
    log(f"  alpha = 1/2: макс. |E_1/2(-x) - e^(x^2) erfc(x)| = {e_half:.2e}")
    xs = np.linspace(0.0, 0.5, 30)
    xm = np.linspace(0.5, 10.0, 30)
    xl = np.logspace(1, 2, 40)
    for al in (0.3, 0.7):
        ser = np.zeros_like(xs)
        for kk in range(40):
            ser += (-xs) ** kk / special.gamma(al * kk + 1)
        e_ser = np.max(np.abs(mittag_leffler_neg(xs, al) - ser))
        e_alt = np.max(np.abs(mittag_leffler_neg(xm, al) - mittag_leffler_neg_alt(xm, al)))
        asym = np.zeros_like(xl)
        for kk in range(1, 9):
            asym += (-1) ** (kk + 1) * xl ** (-kk) / special.gamma(1 - al * kk)
        e_as = np.max(np.abs(mittag_leffler_neg(xl, al) - asym))
        log(f"  alpha = {al}: расхождение с рядом (x <= 0.5) {e_ser:.2e}, "
            f"с другим интегральным представлением (0.5 <= x <= 10) {e_alt:.2e}, "
            f"с асимптотикой (x >= 10) {e_as:.2e}")


# ----------------------------------------------------------------------------
# Численное обращение преобразования Лапласа (фиксированный контур Талбота)
# ----------------------------------------------------------------------------
def talbot_nodes(M):
    """Узлы и веса контура Талбота: f(t) ~ (2/(5t)) * sum_k wt_k * Im[exp(d_k) w_k F(d_k/t)]."""
    k = np.arange(M)
    theta = k * np.pi / M
    r = 2.0 * M / 5.0
    delta = np.empty(M, complex)
    w = np.empty(M, complex)
    wt = np.ones(M)
    for i in range(1, M):
        th = theta[i]
        delta[i] = r * th * (1.0 / np.tan(th) + 1j)
        w[i] = (1.0 / np.tan(th) - th / np.sin(th) ** 2) + 1j
    delta[0] = r
    w[0] = 1j
    wt[0] = 0.5
    return delta, w, wt


def talbot_invert(F, t, M=24):
    """F(s) -> f(t). F принимает комплексный массив s той же формы, что и t."""
    t = np.atleast_1d(np.asarray(t, float))
    delta, w, wt = talbot_nodes(M)
    S = delta[:, None] / t[None, :]
    FS = F(S)
    coef = wt * np.exp(delta) * w
    val = np.imag(coef[:, None] * FS).sum(axis=0)
    return (2.0 / (5.0 * t)) * val


def check_talbot():
    log("Проверка обращения Лапласа (метод Талбота, M = 24):")
    t = np.array([0.1, 1.0, 5.0, 20.0])
    tests = [
        ("1/s^2 -> t", lambda s: 1.0 / s ** 2, t),
        ("1/(s+1) -> e^-t", lambda s: 1.0 / (s + 1.0), np.exp(-t)),
        ("1/(s(s+1)) -> 1-e^-t", lambda s: 1.0 / (s * (s + 1.0)), 1 - np.exp(-t)),
        ("1/(s(s+2)^2) -> (1-(1+2t)e^-2t)/4",
         lambda s: 1.0 / (s * (s + 2.0) ** 2), (1 - (1 + 2 * t) * np.exp(-2 * t)) / 4),
        ("1/(s+3)^3 -> t^2 e^-3t/2", lambda s: 1.0 / (s + 3.0) ** 3, t ** 2 * np.exp(-3 * t) / 2),
    ]
    for name, F, exact in tests:
        err = np.max(np.abs(talbot_invert(F, t) - exact))
        log(f"  {name:<34} макс. погрешность {err:.2e}")
    ts = np.array([0.1, 1.0, 2.0])
    err = np.max(np.abs(talbot_invert(lambda s: 1.0 / (s ** 2 + 1.0), ts) - np.sin(ts)))
    log(f"  1/(s^2+1) -> sin t (t <= 2)        макс. погрешность {err:.2e}")
    log("  (полюса ±i должны лежать внутри контура: |Im s|*t < pi*M/5)")


# ----------------------------------------------------------------------------
# Эксперимент 1. Классические и дробные модели
# ----------------------------------------------------------------------------
def classical_models(E, eta, t):
    """Замкнутые выражения для J(t), G(t) и образы Карсона J*(s) четырёх моделей.

    Максвелл: пружина E последовательно с демпфером eta.
    Кельвин–Фойгт: пружина E параллельно демпферу eta.
    Зенер: пружина E последовательно с элементом Кельвина–Фойгта (E, eta).
    Бюргерс: элемент Максвелла (E, eta) последовательно с элементом Кельвина–Фойгта (2E, eta).
    """
    tau = eta / E
    a_, b_ = 2 - np.sqrt(2), 2 + np.sqrt(2)
    J = {
        "Максвелл": 1 / E + t / eta,
        "Кельвин–Фойгт": (1 / E) * (1 - np.exp(-t / tau)),
        "Зенер": (1 / E) * (2 - np.exp(-t / tau)),
        "Бюргерс": 1 / E + t / eta + (1 / (2 * E)) * (1 - np.exp(-2 * E * t / eta)),
    }
    G = {
        "Максвелл": E * np.exp(-t / tau),
        "Кельвин–Фойгт": E * np.ones_like(t),
        "Зенер": (E / 2) * (1 + np.exp(-2 * t / tau)),
        "Бюргерс": (E / 2) * (np.exp(-a_ * t / tau) + np.exp(-b_ * t / tau)),
    }
    Jstar = {
        "Максвелл": lambda s: 1 / E + 1 / (eta * s),
        "Кельвин–Фойгт": lambda s: 1 / (E + eta * s),
        "Зенер": lambda s: 1 / E + 1 / (E * (1 + tau * s)),
        "Бюргерс": lambda s: 1 / E + 1 / (eta * s) + 1 / (2 * E + eta * s),
    }
    return J, G, Jstar


def trap_conv(G, J, h):
    """Интеграл свёртки int_0^t G(t-s) J(s) ds по формуле трапеций."""
    n = len(G)
    out = np.zeros(n)
    for i in range(1, n):
        s = np.dot(G[i - 1:0:-1], J[1:i]) if i > 1 else 0.0
        out[i] = h * (0.5 * G[i] * J[0] + s + 0.5 * G[0] * J[i])
    return out


def experiment_1():
    log("=" * 78)
    log("ЭКСПЕРИМЕНТ 1. Ползучесть и релаксация реологических моделей")
    log("=" * 78)
    E, eta = 2.0, 4.0          # ГПа, ГПа*с
    tau = eta / E
    log(f"Параметры: E = {E} ГПа, eta = {eta} ГПа*с, время релаксации tau = eta/E = {tau} с")
    log("Модель Зенера: пружина E последовательно с элементом Кельвина–Фойгта (E, eta).")
    log("Модель Бюргерса: элемент Максвелла (E, eta) последовательно с элементом Кельвина–Фойгта (2E, eta).")
    t = np.linspace(0, 5 * tau, 600)
    J, G, Jstar = classical_models(E, eta, t)
    J0 = 1.0 / E
    log("")
    log("Ползучесть J(t)/J(0) и релаксация G(t)/G(0) при t = tau и t = 5tau:")
    log(f"{'модель':<18}{'J(tau)/J0':>12}{'J(5tau)/J0':>12}{'G(tau)/G0':>12}{'G(5tau)/G0':>12}")
    for name in J:
        log(f"{name:<18}{J[name][120] / J0:>12.4f}{J[name][-1] / J0:>12.4f}"
            f"{G[name][120] / E:>12.4f}{G[name][-1] / E:>12.4f}")

    # сверка замкнутых формул с численным обращением образов J*(s) и G*(s) = 1/J*(s)
    tt = np.array([0.5 * tau, tau, 3 * tau])
    Jtt, Gtt, _ = classical_models(E, eta, tt)
    log("")
    log("Сверка замкнутых формул J(t), G(t) с обращением Лапласа образов J*(s), G*(s) = 1/J*(s):")
    for name in J:
        j_num = talbot_invert(lambda s_, f=Jstar[name]: f(s_) / s_, tt)
        s = f"  {name:<18} макс. |J - J_num| = {np.max(np.abs(Jtt[name] - j_num)):.2e}"
        if name != "Кельвин–Фойгт":
            g_num = talbot_invert(lambda s_, f=Jstar[name]: 1.0 / (f(s_) * s_), tt)
            s += f", макс. |G - G_num| = {np.max(np.abs(Gtt[name] - g_num)):.2e}"
        else:
            s += " (G = E постоянно)"
        log(s)

    # сверка J и G через свёртку: int_0^t G(t-s) J(s) ds = t
    h = t[1] - t[0]
    log(f"Свёртка int_0^t G(t-s) J(s) ds = t (формула трапеций, шаг h = {h:.4f} с):")
    for name in ("Максвелл", "Зенер", "Бюргерс"):
        conv = trap_conv(G[name], J[name], h)
        log(f"  {name:<18} макс. |G*J - t| = {np.max(np.abs(conv - t)):.2e}")

    fig, ax = plt.subplots(1, 2, figsize=(9.0, 3.0))
    for name in J:
        ax[0].plot(t / tau, J[name] / J0, label=name)
        ax[1].plot(t / tau, G[name] / E, label=name)
    ax[0].set_xlabel(r"$t/\tau$")
    ax[0].set_ylabel(r"$\varepsilon(t)/\varepsilon_0$")
    ax[0].set_title("(а) ползучесть при $\\sigma=\\sigma_0$")
    ax[1].set_xlabel(r"$t/\tau$")
    ax[1].set_ylabel(r"$\sigma(t)/\sigma_0$")
    ax[1].set_title("(б) релаксация при $\\varepsilon=\\varepsilon_0$")
    ax[1].set_ylim(0, 2.1)
    for a in ax:
        a.legend(loc="best")
    fig.tight_layout()
    save(fig, "fig1_models")

    # --- дробные аналоги -----------------------------------------------------
    log("")
    log("Дробные аналоги (spring-pot: sigma = eta * D^alpha eps):")
    alphas = [0.3, 0.5, 0.7, 1.0]
    x = np.logspace(-2, 2, 240)          # t/tau
    fig, ax = plt.subplots(1, 2, figsize=(9.0, 3.4))
    maxerr = 0.0
    for al in alphas:
        # дробный Максвелл: J/J0 = 1 + (t/tau)^alpha / Gamma(1+alpha)
        jm = 1 + x ** al / special.gamma(1 + al)
        # дробный Кельвин–Фойгт: J/J0 = 1 - E_alpha(-(t/tau)^alpha)
        jkv = 1 - mittag_leffler_neg(x ** al, al)
        ax[0].plot(x, jm, label=fr"$\alpha={al}$")
        ax[1].plot(x, jkv, label=fr"$\alpha={al}$")
        if al == 1.0:
            maxerr = max(maxerr, np.max(np.abs(jm - (1 + x))),
                         np.max(np.abs(jkv - (1 - np.exp(-x)))))
    for a, ttl in zip(ax, ["(а) дробный Максвелл", "(б) дробный Кельвин–Фойгт"]):
        a.set_xscale("log")
        a.set_xlabel(r"$t/\tau$")
        a.set_ylabel(r"$J(t)/J(0)$")
        a.set_title(ttl)
        a.legend(loc="best")
    fig.tight_layout()
    save(fig, "fig2_fractional")
    log(f"Проверка: при alpha = 1 дробные формулы совпадают с классическими, "
        f"макс. расхождение {maxerr:.2e}")
    check_mittag_leffler()
    return t, J, G


# ----------------------------------------------------------------------------
# Эксперимент 2. Двухслойная труба
# ----------------------------------------------------------------------------
class TwoLayer:
    """Плоская деформация, осесимметрия. Слой 1: a <= r <= b (вязкоупругий),
    слой 2: b <= r <= c (mu2 — число или функция s -> Carson-образ).
    Нагрузка: sigma_r(a,t) = -p0*H(t), sigma_r(c,t) = 0."""

    def __init__(self, a, b, c, mu0, muinf, tau, nu1, mu2, nu2, p0):
        self.a, self.b, self.c = a, b, c
        self.mu0, self.muinf, self.tau = mu0, muinf, tau
        self.nu1, self.mu2, self.nu2, self.p0 = nu1, mu2, nu2, p0

    # Carson-образ сдвигового модуля слоя 1 (стандартное линейное тело)
    def mu1_star(self, s):
        return self.muinf + (self.mu0 - self.muinf) * s / (s + 1.0 / self.tau)

    def system(self, s):
        s = np.atleast_1d(np.asarray(s, complex)).reshape(-1)
        a, b, c = self.a, self.b, self.c
        mu1 = self.mu1_star(s)
        lam1 = 2 * self.nu1 * mu1 / (1 - 2 * self.nu1)
        mu2 = self.mu2(s) if callable(self.mu2) else self.mu2 * np.ones_like(s)
        lam2 = 2 * self.nu2 * mu2 / (1 - 2 * self.nu2)
        p = self.p0 / s
        n = s.size
        A = np.zeros((n, 4, 4), complex)
        rhs = np.zeros((n, 4), complex)
        A[:, 0, 0] = 2 * (lam1 + mu1); A[:, 0, 1] = -2 * mu1 / a ** 2; rhs[:, 0] = -p
        A[:, 1, 2] = 2 * (lam2 + mu2); A[:, 1, 3] = -2 * mu2 / c ** 2
        A[:, 2, 0] = b; A[:, 2, 1] = 1 / b; A[:, 2, 2] = -b; A[:, 2, 3] = -1 / b
        A[:, 3, 0] = 2 * (lam1 + mu1); A[:, 3, 1] = -2 * mu1 / b ** 2
        A[:, 3, 2] = -2 * (lam2 + mu2); A[:, 3, 3] = 2 * mu2 / b ** 2
        x = np.linalg.solve(A, rhs[..., None])[..., 0]
        return x[:, 0], x[:, 1], x[:, 2], x[:, 3], lam1, mu1, lam2, mu2

    def laplace_fields(self, s, r, layer=None):
        """Образы u, sigma_r, sigma_theta в точках r для массива s."""
        s = np.asarray(s, complex).reshape(-1)
        r = np.atleast_1d(np.asarray(r, float))
        A1, B1, A2, B2, lam1, mu1, lam2, mu2 = self.system(s)
        u = np.empty((s.size, r.size), complex)
        sr = np.empty_like(u)
        st = np.empty_like(u)
        inner = (r <= self.b) if layer is None else np.full(r.shape, layer == 1)
        for mask, AA, BB, lam, mu in ((inner, A1, B1, lam1, mu1), (~inner, A2, B2, lam2, mu2)):
            rr = r[mask]
            if rr.size == 0:
                continue
            u[:, mask] = AA[:, None] * rr + BB[:, None] / rr
            sr[:, mask] = 2 * (lam + mu)[:, None] * AA[:, None] - 2 * mu[:, None] * BB[:, None] / rr ** 2
            st[:, mask] = 2 * (lam + mu)[:, None] * AA[:, None] + 2 * mu[:, None] * BB[:, None] / rr ** 2
        return u, sr, st

    def time_fields(self, t, r, M=24, layer=None):
        t = np.atleast_1d(np.asarray(t, float))
        r = np.atleast_1d(np.asarray(r, float))
        delta, w, wt = talbot_nodes(M)
        S = (delta[:, None] / t[None, :]).reshape(-1)
        u, sr, st = self.laplace_fields(S, r, layer=layer)
        coef = wt * np.exp(delta) * w
        out = []
        for f in (u, sr, st):
            f = f.reshape(delta.size, t.size, r.size)
            val = np.imag(coef[:, None, None] * f).sum(axis=0)
            out.append((2.0 / (5.0 * t))[:, None] * val)
        return out  # u, sigma_r, sigma_theta  (nt, nr)


def elastic_two_layer(a, b, c, mu1, nu1, mu2, nu2, p0, r):
    """Прямое упругое решение (для проверки пределов t->0 и t->inf)."""
    lam1 = 2 * nu1 * mu1 / (1 - 2 * nu1)
    lam2 = 2 * nu2 * mu2 / (1 - 2 * nu2)
    A = np.array([
        [2 * (lam1 + mu1), -2 * mu1 / a ** 2, 0, 0],
        [0, 0, 2 * (lam2 + mu2), -2 * mu2 / c ** 2],
        [b, 1 / b, -b, -1 / b],
        [2 * (lam1 + mu1), -2 * mu1 / b ** 2, -2 * (lam2 + mu2), 2 * mu2 / b ** 2],
    ], float)
    rhs = np.array([-p0, 0, 0, 0], float)
    A1, B1, A2, B2 = np.linalg.solve(A, rhs)
    r = np.atleast_1d(r)
    u = np.empty_like(r); sr = np.empty_like(r); st = np.empty_like(r)
    inner = r <= b
    for mask, AA, BB, lam, mu in ((inner, A1, B1, lam1, mu1), (~inner, A2, B2, lam2, mu2)):
        rr = r[mask]
        u[mask] = AA * rr + BB / rr
        sr[mask] = 2 * (lam + mu) * AA - 2 * mu * BB / rr ** 2
        st[mask] = 2 * (lam + mu) * AA + 2 * mu * BB / rr ** 2
    return u, sr, st


def schematic(a, b, c, path):
    """Схема поперечного сечения двухслойной трубы."""
    fig, ax = plt.subplots(figsize=(3.2, 3.2))
    th = np.linspace(0, 2 * np.pi, 300)
    ax.fill(c * np.cos(th), c * np.sin(th), color="#d9e3f0")
    ax.fill(b * np.cos(th), b * np.sin(th), color="#f4c7a1")
    ax.fill(a * np.cos(th), a * np.sin(th), color="white")
    for rad, lab, ang in ((a, "$a$", 40), (b, "$b$", 40), (c, "$c$", 40)):
        ax.annotate(lab, xy=(rad * np.cos(np.deg2rad(ang)), rad * np.sin(np.deg2rad(ang))),
                    xytext=((rad + 0.012) * np.cos(np.deg2rad(ang)),
                            (rad + 0.012) * np.sin(np.deg2rad(ang))), fontsize=11)
    for ang in (0, 90, 180, 270):
        ca, sa = np.cos(np.deg2rad(ang)), np.sin(np.deg2rad(ang))
        ax.annotate("", xy=(a * ca, a * sa), xytext=((a - 0.045) * ca, (a - 0.045) * sa),
                    arrowprops=dict(arrowstyle="->", lw=1.2, color="k"))
    ax.text(0, 0, "$p_0$", ha="center", va="center", fontsize=11)
    ax.text(0, -c - 0.03, "вязкоупругий слой $a\\leq r\\leq b$", ha="center", fontsize=8)
    ax.text(0, -c - 0.055, "упругий слой $b\\leq r\\leq c$", ha="center", fontsize=8)
    ax.set_aspect("equal")
    ax.set_xlim(-c - 0.02, c + 0.02); ax.set_ylim(-c - 0.07, c + 0.02)
    ax.axis("off")
    fig.savefig(path + ".pdf", bbox_inches="tight")
    fig.savefig(path + ".png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def experiment_2():
    log("")
    log("=" * 78)
    log("ЭКСПЕРИМЕНТ 2. Двухслойная толстостенная труба под внутренним давлением")
    log("=" * 78)
    a, b, c = 0.10, 0.15, 0.20            # м
    mu0, muinf, tau = 1.0e9, 0.4e9, 10.0  # Па, Па, с
    nu1 = nu2 = 0.3
    mu2 = 1.0e9
    p0 = 10.0e6                           # Па
    prob = TwoLayer(a, b, c, mu0, muinf, tau, nu1, mu2, nu2, p0)
    log(f"Геометрия: a = {a} м, b = {b} м, c = {c} м")
    log(f"Слой 1 (вязкоупругий, стандартное линейное тело): mu0 = {mu0/1e9} ГПа, "
        f"mu_inf = {muinf/1e9} ГПа, tau = {tau} с, nu = {nu1}")
    log(f"Слой 2 (упругий): mu2 = {mu2/1e9} ГПа, nu = {nu2}")
    log(f"Внутреннее давление p0 = {p0/1e6} МПа (ступенька), наружная поверхность свободна.")
    log("Коэффициент Пуассона слоёв постоянен: lambda = 2*nu*mu/(1-2*nu).")

    # --- проверка 1: предельные случаи --------------------------------------
    r = np.array([a, b, c])
    u, sr, st = prob.time_fields(np.array([1e-3 * tau]), r)
    u_e, sr_e, st_e = elastic_two_layer(a, b, c, mu0, nu1, mu2, nu2, p0, r)
    err0 = max(np.max(np.abs(u[0] - u_e)) / np.max(np.abs(u_e)),
               np.max(np.abs(sr[0] - sr_e)) / p0, np.max(np.abs(st[0] - st_e)) / p0)
    log("")
    log(f"Проверка t -> 0 (t = 1e-3 tau): макс. относительное отклонение от упругого решения "
        f"с mu1 = mu0: {err0:.2e}")
    u, sr, st = prob.time_fields(np.array([40 * tau]), r)
    u_e, sr_e, st_e = elastic_two_layer(a, b, c, muinf, nu1, mu2, nu2, p0, r)
    errinf = max(np.max(np.abs(u[0] - u_e)) / np.max(np.abs(u_e)),
                 np.max(np.abs(sr[0] - sr_e)) / p0, np.max(np.abs(st[0] - st_e)) / p0)
    log(f"Проверка t -> inf (t = 40 tau): макс. относительное отклонение от упругого решения "
        f"с mu1 = mu_inf: {errinf:.2e}")

    # --- проверка 2: отсутствие релаксации -----------------------------------
    prob_0 = TwoLayer(a, b, c, mu0, mu0, tau, nu1, mu2, nu2, p0)
    u, sr, st = prob_0.time_fields(np.array([tau, 7 * tau]), r)
    u_e, sr_e, st_e = elastic_two_layer(a, b, c, mu0, nu1, mu2, nu2, p0, r)
    err_n = max(np.max(np.abs(u[1] - u_e)) / np.max(np.abs(u_e)),
                np.max(np.abs(st[1] - st_e)) / p0)
    log(f"Проверка (mu_inf = mu0, релаксации нет): решение не зависит от времени, "
        f"отклонение {err_n:.2e}")

    # --- проверка 3: однородная вязкоупругая труба ---------------------------
    prob_h = TwoLayer(a, b, c, mu0, muinf, tau, nu1, prob.mu1_star, nu2, p0)
    tt = np.linspace(0.01 * tau, 10 * tau, 60)
    uh, srh, sth = prob_h.time_fields(tt, np.array([b]))
    tau_r = tau * mu0 / muinf            # время запаздывания (ползучести)
    analytic = 1 + (mu0 / muinf - 1) * (1 - np.exp(-tt / tau_r))
    u_el_h = elastic_two_layer(a, b, c, mu0, nu1, mu0, nu2, p0, np.array([b]))[0][0]
    err_h = np.max(np.abs(uh[:, 0] - u_el_h * analytic)) / abs(u_el_h)
    err_s = np.max(np.abs(sth[:, 0] - sth[0, 0])) / p0
    log(f"Проверка (однородная вязкоупругая труба): u(b,t) против u_упр(b)*J(t)/J(0), "
        f"J(t)/J(0) = 1 + (mu0/mu_inf - 1)(1 - exp(-t/tau')), tau' = tau*mu0/mu_inf = {tau_r:.1f} с: "
        f"макс. относительное отклонение {err_h:.2e}")
    log(f"  напряжения в однородной трубе не зависят от времени: макс. изменение sigma_theta {err_s:.2e}")

    # --- сходимость по числу узлов Талбота -----------------------------------
    log("")
    log("Сходимость по числу узлов контура Талбота (u(b, t = tau), мм):")
    for M in (8, 12, 16, 20, 24, 32):
        uu, _, _ = prob.time_fields(np.array([tau]), np.array([b]), M=M)
        log(f"  M = {M:2d}: {uu[0, 0]*1e3:.10f}")

    # --- основные результаты --------------------------------------------------
    t = np.linspace(1e-3 * tau, 12 * tau, 240)
    rr = np.linspace(a, c, 401)
    u, sr, st = prob.time_fields(t, rr)
    log("")
    log("Значения в характерные моменты времени (t/tau = 0, 1, 3, 10, 12):")
    log(f"{'t/tau':>6}{'u(a), мм':>11}{'u(b), мм':>11}{'sig_r(b)/p0':>13}"
        f"{'sig_th(a)/p0':>14}{'sig_th(b-)/p0':>15}{'sig_th(b+)/p0':>15}{'sig_th(c)/p0':>14}")
    ib = int(np.argmin(np.abs(rr - b)))
    ibm = ib - 1                      # последняя точка внутреннего слоя
    u_a, u_b = u[:, 0], u[:, ib]
    srb = sr[:, ib]
    sta, stbm, stbp, stc = st[:, 0], st[:, ibm], st[:, ib], st[:, -1]
    for idx in (0, 20, 60, 200, 239):
        log(f"{t[idx]/tau:>6.2f}{u_a[idx]*1e3:>11.4f}{u_b[idx]*1e3:>11.4f}{srb[idx]/p0:>13.4f}"
            f"{sta[idx]/p0:>14.4f}{stbm[idx]/p0:>15.4f}{stbp[idx]/p0:>15.4f}{stc[idx]/p0:>14.4f}")
    log(f"Пределы: u(a) {u_a[0]*1e3:.4f} -> {u_a[-1]*1e3:.4f} мм "
        f"(рост в {u_a[-1]/u_a[0]:.3f} раза); sigma_theta(c) {stc[0]/p0:.4f} -> {stc[-1]/p0:.4f} p0; "
        f"давление на границе слоёв {(-srb[0])/p0:.4f} -> {(-srb[-1])/p0:.4f} p0")

    # --- рисунки ---------------------------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(9.0, 3.0))
    for tt_ in (1e-3, 1.0, 3.0, 10.0):
        idx = int(np.argmin(np.abs(t - tt_ * tau)))
        lab = "$t=0$" if tt_ < 0.01 else f"$t={tt_:g}\\tau$"
        ax[0].plot(rr / a, st[idx] / p0, label=lab)
    ax[0].axvline(b / a, color="k", ls="--", lw=0.8)
    ax[0].text(b / a + 0.03, 1.55, "граница слоёв", fontsize=8)
    ax[0].set_xlabel(r"$r/a$")
    ax[0].set_ylabel(r"$\sigma_\theta/p_0$")
    ax[0].set_title("(а) окружное напряжение")
    ax[0].legend(loc="upper right")

    ax[1].plot(t / tau, u_a / u_a[0], label=r"$u(a,t)/u(a,0)$")
    ax[1].plot(t / tau, (-srb) / (-srb[0]), ls="--", label=r"$-\sigma_r(b,t)/(-\sigma_r(b,0))$")
    ax[1].plot(t / tau, stc / stc[0], label=r"$\sigma_\theta(c,t)/\sigma_\theta(c,0)$")
    ax[1].plot(t / tau, sta / sta[0], label=r"$\sigma_\theta(a,t)/\sigma_\theta(a,0)$")
    ax[1].set_xlabel(r"$t/\tau$")
    ax[1].set_ylabel("относительное изменение")
    ax[1].set_title("(б) перераспределение во времени")
    ax[1].legend(loc="best")
    fig.tight_layout()
    save(fig, "fig3_cylinder")

    fig, ax = plt.subplots(1, 2, figsize=(9.0, 3.4))
    for tt_ in (1e-3, 1.0, 3.0, 10.0):
        idx = int(np.argmin(np.abs(t - tt_ * tau)))
        lab = "$t=0$" if tt_ < 0.01 else f"$t={tt_:g}\\tau$"
        ax[0].plot(rr / a, sr[idx] / p0, label=lab)
        ax[1].plot(rr / a, u[idx] * 1e3, label=lab)
    for a_ in ax:
        a_.axvline(b / a, color="k", ls="--", lw=0.8)
    ax[0].set_xlabel(r"$r/a$"); ax[0].set_ylabel(r"$\sigma_r/p_0$")
    ax[0].set_title("(а) радиальное напряжение")
    ax[1].set_xlabel(r"$r/a$"); ax[1].set_ylabel("$u$, мм")
    ax[1].set_title("(б) радиальное перемещение")
    ax[0].legend(loc="lower right")
    fig.tight_layout()
    save(fig, "fig4_cylinder_fields")

    schematic(a, b, c, os.path.join(OUT, "fig0_schematic"))
    return prob


# ----------------------------------------------------------------------------
# Эксперимент 3. Осциллятор с наследственным демпфированием
# ----------------------------------------------------------------------------
def experiment_3():
    log("")
    log("=" * 78)
    log("ЭКСПЕРИМЕНТ 3. Затухающие колебания осциллятора с наследственным демпфированием")
    log("=" * 78)
    m, k, G1, u0 = 1.0, 100.0, 2.0, 1.0
    w0 = np.sqrt(k / m)
    taus = [0.02, 0.2, 2.0]
    t = np.linspace(0, 4.0, 6000)
    log(f"m = {m} кг, k = {k} Н/м, ядро G(t) = G1*exp(-t/tau), G1 = {G1} Н*с/м, u(0) = {u0}")
    log(f"Собственная частота без демпфирования w0 = {w0:.3f} рад/с (период {2*np.pi/w0:.3f} с)")
    log("Уравнение: m u'' + k u + int_0^t G1 exp(-(t-s)/tau) u'(s) ds = 0.")
    log("При установившихся колебаниях с частотой w наследственный член эквивалентен пружине")
    log("  dk = G1 (w tau)^2 / (1 + (w tau)^2) и демпферу c_eff = G1 tau / (1 + (w tau)^2).")

    def hereditary(tau):
        def rhs(t_, y):
            u, v, h = y
            return [v, -(k * u + G1 * h) / m, -h / tau + v]

        sol = solve_ivp(rhs, (0, t[-1]), [u0, 0.0, 0.0], t_eval=t, rtol=1e-10, atol=1e-12)
        return sol.y[0]

    def viscous(c, kk):
        w = np.sqrt(kk / m)
        zeta = c / (2 * np.sqrt(kk * m))
        wd = w * np.sqrt(1 - zeta ** 2)
        return u0 * np.exp(-zeta * w * t) * (np.cos(wd * t) + zeta * w / wd * np.sin(wd * t))

    def peak_envelope(series):
        """Огибающая по максимумам (линейная интерполяция между пиками)."""
        idx = np.where((series[1:-1] > series[:-2]) & (series[1:-1] >= series[2:]))[0] + 1
        return t[idx], series[idx]

    def log_decrement(series, t0=1.5):
        mask = t >= t0
        ts, s = t[mask], series[mask]
        idx = np.where((s[1:-1] > s[:-2]) & (s[1:-1] >= s[2:]))[0] + 1
        if len(idx) < 3:
            return np.nan
        amps = s[idx]
        return float(np.mean(np.log(amps[:-1] / amps[1:])))

    log("")
    log(f"{'tau, с':>8}{'w0*tau':>9}{'c_eff':>9}{'dk':>9}{'декр. насл.':>14}"
        f"{'декр. эфф.':>13}{'декр. G1*tau':>14}")
    envs = {}
    curves = {}
    decrements = {}
    for tau in taus:
        u_h = hereditary(tau)
        wt = w0 * tau
        c_eff = G1 * tau / (1 + wt ** 2)
        dk = G1 * wt ** 2 / (1 + wt ** 2)
        u_eff = viscous(c_eff, k + dk)
        u_naive = viscous(G1 * tau, k)
        d_h = log_decrement(u_h)
        d_eff = log_decrement(u_eff)
        d_n = log_decrement(u_naive)
        log(f"{tau:>8.2f}{wt:>9.2f}{c_eff:>9.4f}{dk:>9.4f}{d_h:>14.5f}{d_eff:>13.5f}{d_n:>14.5f}")
        envs[tau] = peak_envelope(u_h)
        curves[tau] = (u_h, u_eff, u_naive)
        decrements[tau] = (d_h, d_eff, d_n)

    tau_mid = 0.2
    u_h, u_eff, u_naive = curves[tau_mid]
    mask = t >= 1.0
    rel = np.max(np.abs(u_h[mask] - u_eff[mask])) / u0
    log("")
    log(f"tau = {tau_mid} с: макс. расхождение наследственного и эффективного вязкого решений "
        f"при t >= 1 с: {rel:.2e}")
    d_h, d_eff, d_n = decrements[tau_mid]
    log(f"  вязкий демпфер с c = G1*tau = {G1*tau_mid:.2f} Н*с/м затухает в "
        f"{np.exp(d_n - d_h):.2f} раза за период быстрее наследственного")

    fig, ax = plt.subplots(1, 2, figsize=(9.0, 3.4))
    ax[0].plot(t, u_naive, lw=0.9, color="0.6", label="вязкий, $c=G_1\\tau$")
    ax[0].plot(t, u_eff, lw=1.2, label="вязкий, $c_{eff},\\,k+\\delta k$")
    ax[0].plot(t, u_h, lw=1.0, ls="--", label="наследственное демпфирование")
    ax[0].set_xlabel("$t$, с"); ax[0].set_ylabel("$u(t)/u_0$")
    ax[0].set_title("(а) колебания, $\\tau=0{,}2$ с")
    ax[0].legend(loc="upper right", fontsize=7.5)
    for tau in taus:
        ax[1].semilogy(envs[tau][0], envs[tau][1], label=fr"$\tau={tau}$ с ($\omega_0\tau={w0*tau:g}$)")
    zeta_n = G1 * tau_mid / (2 * np.sqrt(k * m))
    ax[1].semilogy(t, np.exp(-zeta_n * w0 * t), color="0.6", ls="--", label="вязкий, $c=G_1\\tau$")
    ax[1].set_xlim(0, t[-1])
    ax[1].set_xlabel("$t$, с"); ax[1].set_ylabel("амплитуда")
    ax[1].set_title("(б) огибающие")
    ax[1].legend(loc="upper right", fontsize=7.5)
    fig.tight_layout()
    save(fig, "fig5_oscillator")


def main():
    experiment_1()
    check_talbot()
    experiment_2()
    experiment_3()
    with open(os.path.join(HERE, "results.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(LINES) + "\n")
    log("")
    log(f"Готово. Рисунки: {OUT}")


if __name__ == "__main__":
    main()
