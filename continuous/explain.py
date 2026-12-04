"""Explainer figures for an audience new to ad auctions.

Run from the repo root:  python -m continuous.explain
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import PillowWriter
from matplotlib.ticker import FuncFormatter, NullLocator

from .aic import misreported, report_curve
from .equilibrium import find_equilibria
from .model import Advertiser, Game, Market

OUT = Path("output/figures")

# Figure 1: one ad slot.
SINGLE_VALUES = (10.0, 8.0)
SINGLE_MU = (0.8, 0.75)

# Figure 2: eight query groups, Advertiser 1's favourites on the left.
KNOB_V1 = [10, 9, 8, 7, 6, 5, 4, 3]
KNOB_V2 = [3, 4, 5, 6, 7, 8, 9, 10]
KNOB_MU = (0.45, 0.6)
KNOB_BUDGETS = (9.0, 15.0)

# Figure 3: a market with three equilibria (SPA, both budgets binding).
EQ_V1 = [32.1, 28.9, 4.5, 3.2, 23.7, 16.4]
EQ_V2 = [9.3, 13.5, 2.9, 3.7, 183.3, 195.1]
EQ_BUDGETS = (10.0, 15.0)

# Figures 4-5: under-reporting the budget pays (SPA, utility = value - payment).
LIE_V1 = [10.0, 29.2, 123.8, 47.1]
LIE_V2 = [12.0, 47.8, 213.9, 100.3]
LIE_BUDGETS = (197.7, 29.2)
REPORT_FRACS = np.round(np.arange(0.10, 1.001, 0.01), 2)

COLORS = ("#257de0", "#f47230")
NAMES = ("Advertiser 1", "Advertiser 2")
INK, MUTED, AXIS = "#191919", "#666666", "#c2c2c2"
WASH = 0.10
SIZE, DPI, GIF_DPI = (12.8, 7.2), 200, 100


# ---------- shared drawing helpers ----------

def _style():
    plt.rcParams.update({
        "font.family": ["Segoe UI", "DejaVu Sans"],
        "text.parse_math": False,
        "font.size": 15, "axes.labelsize": 16, "xtick.labelsize": 14, "ytick.labelsize": 14,
        "axes.edgecolor": AXIS, "axes.labelcolor": MUTED,
        "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    })


def _figure(title, takeaway):
    """Blank 16:9 figure with a title and a one-line takeaway. Returns (fig, takeaway text)."""
    fig = plt.figure(figsize=SIZE)
    fig.text(0.05, 0.94, title, fontsize=28, weight="semibold", va="top")
    sub = fig.text(0.05, 0.865, takeaway, fontsize=17, color=MUTED, va="top")
    return fig, sub


def _save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=DPI)
    plt.close(fig)
    print("wrote", OUT / name)


def _save_gif(fig, name, draw, frames, fps=12):
    OUT.mkdir(parents=True, exist_ok=True)
    writer = PillowWriter(fps=fps)
    with writer.saving(fig, OUT / name, GIF_DPI):
        for frame in frames:
            draw(frame)
            writer.grab_frame()
    plt.close(fig)
    print("wrote", OUT / name)


def _money(x):
    return f"${x:,.0f}" if abs(x) >= 100 else f"${x:.1f}".removesuffix(".0")


def _dot(ax, x, y, color, size=110):
    ax.scatter(x, y, s=size, color=color, edgecolor="white", linewidth=2, zorder=5)


def _bid_cut(market, mu1, mu2):
    """Adv 1 wins every query group where its bid is strictly higher."""
    return market.starts[np.sum(market.h < mu1 / mu2)]


def _bid_legend(fig, x, y):
    for i, name in enumerate(NAMES):
        fig.text(x + 0.17 * i, y, "■", color=COLORS[i], fontsize=18, va="center")
        fig.text(x + 0.17 * i + 0.018, y, f"{name}'s bid", fontsize=14, va="center")
    fig.text(x + 0.34, y, "Shading: who wins", fontsize=14, color=MUTED, va="center")


def _draw_bids(ax, market, mu, r, ymax):
    """Both bids on each query group; the shaded background shows who wins."""
    ax.clear()
    end = market.starts[-1]
    centers = (market.starts[:-1] + market.starts[1:]) / 2
    w = 0.3 * market.widths.min()
    ax.axvspan(0, r, color=COLORS[0], alpha=WASH, lw=0)
    ax.axvspan(r, end, color=COLORS[1], alpha=WASH, lw=0)
    ax.bar(centers - 0.53 * w, mu[0] * market.v1, width=w, color=COLORS[0])
    ax.bar(centers + 0.53 * w, mu[1] * market.v2, width=w, color=COLORS[1])
    ax.axvline(r, color=INK, lw=2)
    ax.set_xlim(0, end)
    ax.set_ylim(0, ymax)
    ax.set_xticks(centers, [str(i + 1) for i in range(market.n)])
    ax.tick_params(axis="x", length=0)
    ax.set_xlabel("Query groups (Advertiser 1's favourites on the left)")
    ax.set_ylabel("Bid ($)")
    for i, (a, b) in enumerate([(0, r), (r, end)]):
        if b - a > 0.3 * end:
            ax.text((a + b) / 2, 0.97 * ymax, f"{NAMES[i]} wins", ha="center", va="top", fontsize=15)


def _draw_spend(ax, pay, budgets, xmax):
    """Spend bars with each advertiser's budget as a vertical mark."""
    ax.clear()
    for i, y in enumerate([1, 0]):
        ax.barh(y, pay[i], height=0.5, color=COLORS[i])
        ax.plot([budgets[i]] * 2, [y - 0.38, y + 0.38], color=INK, lw=2.5)
        ax.text(1.03, y, f"spent {_money(pay[i])} of {_money(budgets[i])} budget",
                transform=ax.get_yaxis_transform(), va="center", fontsize=14)
    ax.text(budgets[0], 1.42, "budget", ha="center", va="bottom", fontsize=12, color=MUTED)
    ax.set_xlim(0, xmax)
    ax.set_ylim(-0.5, 1.75)
    ax.set_yticks([1, 0], NAMES)
    ax.tick_params(axis="y", length=0)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)


def _draw_profit(ax, value, paid, xmax):
    """Advertiser 1's value won (light) against what it paid (solid): the gap is profit."""
    ax.clear()
    ax.barh(0, value, height=0.6, color=COLORS[0], alpha=0.18, lw=0)
    ax.barh(0, paid, height=0.6, color=COLORS[0], lw=0)
    ax.text(0, 0.45, f"{NAMES[0]}:  value won {_money(value)}  −  paid {_money(paid)}  =  "
                     f"profit {_money(value - paid)}", va="bottom", fontsize=14)
    ax.set_xlim(0, xmax)
    ax.set_ylim(-0.4, 1.3)
    ax.axis("off")


def _draw_knobs(ax, mu):
    """Each advertiser's single knob mu on a 0..1 track."""
    ax.clear()
    for i, y in enumerate([1, 0]):
        ax.plot([0, 1], [y, y], color=AXIS, lw=3, solid_capstyle="round")
        ax.plot([0, mu[i]], [y, y], color=COLORS[i], lw=3, solid_capstyle="round")
        _dot(ax, mu[i], y, COLORS[i], size=260)
        ax.text(0, y + 0.28, f"{NAMES[i]}'s knob  μ{'₁₂'[i]} = {mu[i]:.2f}", fontsize=15)
    ax.text(0, -0.42, "bid = μ × value", fontsize=14, color=MUTED)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.6, 1.6)
    ax.axis("off")


# ---------- Figure 1 ----------

def one_auction():
    values, mu = np.array(SINGLE_VALUES), np.array(SINGLE_MU)
    bids = mu * values
    win, lose = (0, 1) if bids[0] >= bids[1] else (1, 0)
    fig, _ = _figure("One ad slot, one auction",
                     "Each autobidder bids a fraction μ of what the slot is worth. Highest bid wins, "
                     "and pays the other bid.")
    ax = fig.add_axes([0.24, 0.27, 0.56, 0.46])
    for i, y in enumerate([1, 0]):
        ax.barh(y, values[i], height=0.5, color=COLORS[i], alpha=0.18, lw=0)
        ax.barh(y, bids[i], height=0.5, color=COLORS[i], lw=0)
        ax.text(bids[i] - 0.2, y, f"bid {_money(bids[i])}", ha="right", va="center",
                color="white", weight="semibold", fontsize=17)
        ax.text(values[i] + 0.2, y, f"worth {_money(values[i])}", va="center", fontsize=16, color=MUTED)
    price_y = [1, 0][win]
    ax.plot([bids[lose]] * 2, [[1, 0][lose] + 0.25, price_y - 0.25], color=INK, lw=2)
    ax.annotate(f"price = {_money(bids[lose])}", (bids[lose], price_y - 0.25), xytext=(bids[lose], 0.5),
                ha="center", va="center", fontsize=15,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none"))
    ax.set_yticks([1, 0], [f"{NAMES[i]}\nμ{'₁₂'[i]} = {mu[i]:.2f}" for i in range(2)], fontsize=17)
    ax.tick_params(axis="y", length=0)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.set_xlim(0, values.max() * 1.35)
    fig.text(0.05, 0.12, f"{NAMES[win]} wins the slot and pays {_money(bids[lose])}, the second-highest bid.  "
                         f"Profit = {_money(values[win])} − {_money(bids[lose])} = "
                         f"{_money(values[win] - bids[lose])}.", fontsize=17)
    _save(fig, "1_one_auction.png")


# ---------- Figure 2 ----------

def knob_game():
    market = Market(KNOB_V1, KNOB_V2, np.ones(len(KNOB_V1)))
    return Game(market, tuple(Advertiser(budget=b) for b in KNOB_BUDGETS))


def _knob_layout(title, takeaway):
    fig, sub = _figure(title, takeaway)
    bids = fig.add_axes([0.08, 0.36, 0.58, 0.37])
    _bid_legend(fig, 0.08, 0.775)
    spend = fig.add_axes([0.16, 0.06, 0.50, 0.17])
    knobs = fig.add_axes([0.72, 0.45, 0.25, 0.3])
    return fig, sub, bids, spend, knobs


def _knob_frame(axes, game, mu, r):
    bids, spend, knobs = axes
    m = game.market
    ymax = 1.15 * max(m.v1.max(), m.v2.max())
    _draw_bids(bids, m, mu, r, ymax)
    pay = game.outcome(r, *mu).pay
    _draw_spend(spend, pay, KNOB_BUDGETS, 1.1 * max(KNOB_BUDGETS))
    _draw_knobs(knobs, mu)


def many_queries():
    game = knob_game()
    r = _bid_cut(game.market, *KNOB_MU)
    fig, _, *axes = _knob_layout("Many queries, one knob each",
                                 "An autobidder sets a single knob μ and bids μ × value on every query. "
                                 "The cut splits who wins.")
    _knob_frame(axes, game, KNOB_MU, r)
    _save(fig, "2_many_queries.png")


def budget_stop(game, mu2):
    """Raise mu1 from 0 with mu2 fixed until adv 1's spend hits its budget.

    In SPA adv 1 pays mu2 * v2 on each group it wins, so spend jumps when it takes
    a new group. It stops on the group it can only partly afford, tied with adv 2.
    """
    m, budget = game.market, game.advertisers[0].budget
    for k in range(m.n):
        if mu2 * m.h[k] > 1.0:
            break  # the knob hits its maximum of 1 before this group
        if mu2 * m.cum2[k + 1] > budget:
            share = (budget / mu2 - m.cum2[k]) / m.v2[k]
            return mu2 * m.h[k], m.starts[k] + share * m.widths[k]
    return 1.0, _bid_cut(m, 1.0, mu2)


def knob_gif():
    game = knob_game()
    mu2 = KNOB_MU[1]
    stop, r_stop = budget_stop(game, mu2)
    fig, sub, *axes = _knob_layout("Turning the knob up", "")
    sweep = list(np.linspace(0.0, stop, 48)[:-1])
    frames = sweep + [stop] * 30

    def draw(mu1):
        done = mu1 == stop
        r = r_stop if done else _bid_cut(game.market, mu1, mu2)
        _knob_frame(axes, game, (mu1, mu2), r)
        sub.set_text(f"Budget reached: Advertiser 1's autobidder stops at μ₁ = {stop:.2f}, "
                     "splitting the tied group." if done else
                     "Advertiser 1 turns its knob up: it wins more query groups and spends more.")

    _save_gif(fig, "2_many_queries.gif", draw, frames)


# ---------- Figure 3 ----------

def equilibrium_game():
    market = Market(EQ_V1, EQ_V2)
    return Game(market, tuple(Advertiser(budget=b) for b in EQ_BUDGETS))


def equilibrium_curve(market, points=300):
    """Budget ratio B2/B1 that makes cut r an equilibrium with both budgets spent (SPA).

    Inside group i the bids tie, so mu1 = h_i * mu2. Adv 1 pays mu2 * P(r) = B1 and
    adv 2 pays mu1 * S(r) = B2, hence B2 / B1 = h_i * S(r) / P(r).
    Consecutive groups share an end point, which draws the vertical jumps.
    """
    rs, ratios = [], []
    for i in range(market.n):
        r = np.linspace(market.starts[i], market.starts[i + 1], points)
        S = np.array([market.suffix(x)[0] for x in r])
        P = np.array([market.prefix(x)[1] for x in r])
        with np.errstate(divide="ignore"):
            ratios.append(market.h[i] * S / P)
        rs.append(r)
    return np.concatenate(rs), np.concatenate(ratios)


def curve_crossings(r, ratio, target):
    """Cuts where the curve passes the target ratio, jumps included (to grid precision)."""
    above = ratio > target
    return r[1:][above[1:] != above[:-1]]


def equilibrium():
    game = equilibrium_game()
    m = game.market
    target = EQ_BUDGETS[1] / EQ_BUDGETS[0]
    eqs = find_equilibria(game)
    r, ratio = equilibrium_curve(m)
    crossings = curve_crossings(r, ratio, target)
    solver_cuts = [e.r for e in eqs]
    agree = len(crossings) == len(eqs) and np.allclose(crossings, solver_cuts, atol=2e-3)
    print("Figure 3 curve crossings:", np.round(crossings, 4), "| find_equilibria cuts:",
          np.round(solver_cuts, 4), "| agree" if agree else "| MISMATCH")

    fig, _ = _figure(f"Same market, same budgets, {len(eqs)} possible outcomes",
                     "Wherever the curve meets the budget line, nobody wants to change their knob: "
                     "an equilibrium.")
    ax = fig.add_axes([0.1, 0.13, 0.84, 0.64])
    ax.plot(r, ratio, color=INK, lw=2)
    ax.axhline(target, color=MUTED, lw=1.5)
    ax.text(m.starts[-1], target * 1.06, f"actual B₂ / B₁ = {target:g}",
            ha="right", va="bottom", fontsize=15, color=MUTED)
    offsets = {0: ((-14, -24), "right", "top"), len(eqs) - 1: ((14, 50), "left", "bottom")}
    for k, e in enumerate(eqs):
        _dot(ax, e.r, target, INK, size=160)
        share = e.value[0] / m.total1
        xy, ha, va = offsets.get(k, ((0, 24), "center", "bottom"))
        ax.annotate(f"{'ABCDEFG'[k]}: Advertiser 1 gets\n{share:.0%} of its possible value",
                    (e.r, target), xytext=xy, textcoords="offset points", ha=ha, va=va, fontsize=14)
    ax.set_yscale("log")
    ax.set_ylim(target / 12, target * 12)
    ax.set_yticks([0.2, 0.5, 1, 2, 5, 10], minor=False)
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.0%}"))
    ax.set_xlim(0, m.starts[-1])
    ax.set_xlabel("Cut r: share of queries won by Advertiser 1")
    ax.set_ylabel("Budget ratio B₂ / B₁ that\nmakes this cut stable")
    _save(fig, "3_equilibrium.png")


# ---------- Figures 4 and 5 ----------

def lie_game():
    market = Market(LIE_V1, LIE_V2)
    return Game(market, tuple(Advertiser(budget=b) for b in LIE_BUDGETS), "utility")


def _best_lie(curve):
    """The report whose worst equilibrium is best for adv 1."""
    return max(curve[:-1], key=lambda c: min(c[1]))


def _payoff_axes(ax, curve):
    xs = [f for f, ps in curve for _ in ps]
    ys = [p for _, ps in curve for p in ps]
    ax.set_xlim(min(xs) - 0.03, 1.04)
    ax.set_ylim(0, 1.2 * max(ys))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:.0%}"))
    ax.set_xlabel("Reported budget (share of the true budget)")
    ax.set_ylabel("Advertiser 1's true profit ($)")


def lying_payoffs():
    game = lie_game()
    curve = report_curve(game, 0, tuple(REPORT_FRACS))
    truth = curve[-1][1]
    lie_frac, lie_pays = _best_lie(curve)
    gain = min(lie_pays) / max(truth) - 1

    fig, _ = _figure("Can lying help?",
                     f"Reporting {lie_frac:.0%} of its budget raises Advertiser 1's real profit by "
                     f"{gain:.0%}, whichever equilibrium the market lands in.")
    ax = fig.add_axes([0.1, 0.13, 0.84, 0.64])
    _payoff_axes(ax, curve)
    for f, ps in curve:
        ax.scatter([f] * len(ps), ps, s=40, color=COLORS[0], lw=0, zorder=3)

    honest = max(truth)
    ax.axhline(honest, color=AXIS, lw=1, zorder=1)
    ax.text(ax.get_xlim()[0] + 0.01, honest - 0.025 * ax.get_ylim()[1], f"honest profit {_money(honest)}",
            va="top", fontsize=14, color=MUTED)
    ax.plot([lie_frac] * 2, [honest, min(lie_pays)], color=INK, lw=1.5, zorder=2)
    ax.text(lie_frac + 0.012, (honest + min(lie_pays)) / 2, f"+{gain:.0%}", va="center", fontsize=16,
            weight="semibold")
    _dot(ax, 1.0, honest, INK, size=220)
    _dot(ax, lie_frac, min(lie_pays), INK, size=220)
    ax.annotate("Honest report", (1.0, honest), xytext=(0, -24), textcoords="offset points",
                ha="center", va="top", fontsize=15)
    ax.annotate(f"Best lie: report {lie_frac:.0%}\nprofit {_money(min(lie_pays))}",
                (lie_frac, min(lie_pays)), xytext=(0, 22), textcoords="offset points",
                ha="center", va="bottom", fontsize=15)

    flat = [f for f, ps in curve if len(ps) == 1 and abs(ps[0] - truth[0]) < 1e-9]
    if len(flat) > 1:
        ax.text((min(flat) + 1) / 2, max(truth) + 0.08 * ax.get_ylim()[1],
                "Budget never ran out:\nsmall lies change nothing", ha="center", fontsize=14, color=MUTED)
    multi = [f for f, ps in curve if len(ps) > 1]
    if multi:
        f = multi[len(multi) // 2]
        top = max(dict(curve)[f])
        ax.text(f, top + 0.05 * ax.get_ylim()[1], f"{len(dict(curve)[f])} possible outcomes\nfor one report",
                ha="center", va="bottom", fontsize=14, color=MUTED)
    print(f"Figure 4: honest profit {honest:.2f}; reporting {lie_frac:.0%} gives worst-case profit "
          f"{min(lie_pays):.2f} (+{gain:.0%}); robust violation: {min(lie_pays) > honest}")
    _save(fig, "4_lying_helps.png")
    return curve


def lying_gif(curve):
    game = lie_game()
    m = game.market
    payoffs = dict(curve)
    honest = max(payoffs[1.0])
    worst = {f: min(find_equilibria(misreported(game, 0, f)), key=lambda e: e.payoff(0, game.objective))
             for f in payoffs}
    ymax = 1.3 * max(max(e.mu[0] * m.v1.max(), e.mu[1] * m.v2.max()) for e in worst.values())
    vmax = 1.05 * max(e.value[0] for e in worst.values())

    fig, sub = _figure("Shrinking the reported budget", "")
    bids = fig.add_axes([0.08, 0.36, 0.38, 0.37])
    _bid_legend(fig, 0.08, 0.775)
    profit = fig.add_axes([0.08, 0.1, 0.38, 0.1])
    pays = fig.add_axes([0.58, 0.13, 0.38, 0.59])

    def draw(f):
        e = worst[f]
        _draw_bids(bids, m, e.mu, e.r, ymax)
        bids.set_xlabel("Query groups")
        _draw_profit(profit, e.value[0], e.pay[0], vmax)
        pays.clear()
        _payoff_axes(pays, curve)
        pays.axhline(honest, color=AXIS, lw=1, zorder=1)
        pays.text(pays.get_xlim()[0] + 0.01, honest - 0.02 * pays.get_ylim()[1], "honest profit",
                  va="top", fontsize=13, color=MUTED)
        for g, ps in curve:
            if g >= f:
                pays.scatter([g] * len(ps), ps, s=30, color=COLORS[0], alpha=0.35, lw=0)
        _dot(pays, [f] * len(payoffs[f]), payoffs[f], COLORS[0], size=200)
        many = f"  {len(payoffs[f])} possible outcomes, worst one shown." if len(payoffs[f]) > 1 else ""
        sub.set_text(f"Advertiser 1 reports {f:.0%} of its true budget.{many}")

    lie_frac = _best_lie(curve)[0]
    frames = [1.0] * 12
    for f in sorted(payoffs, reverse=True):
        if round(f * 100) % 2 == 0:
            frames += [f] * (15 if f == lie_frac else 1)
    frames += [frames[-1]] * 12
    _save_gif(fig, "5_lying_helps.gif", draw, frames)


# ---------- entry point ----------

def print_instances():
    print("Figure 3 (spa, budgets):", dict(v1=EQ_V1, v2=EQ_V2, budgets=EQ_BUDGETS))
    print("Figures 4-5 (spa, utility):", dict(v1=LIE_V1, v2=LIE_V2, budgets=LIE_BUDGETS))


def main():
    _style()
    print_instances()
    one_auction()
    many_queries()
    knob_gif()
    equilibrium()
    curve = lying_payoffs()
    lying_gif(curve)


if __name__ == "__main__":
    main()
