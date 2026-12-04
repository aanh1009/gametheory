"""The paper's discrete counterexample (Sec. 2), step by step: under-reporting the budget wins more.

Run from the repo root:  python visualization.py
Writes output/figures/paper_counterexample.gif and four key-frame PNGs next to it.
"""
import numpy as np

from continuous.explain import COLORS, INK, MUTED, NAMES, WASH, _draw_knobs, _figure, _money, _save, _save_gif, _style
from discrete.autobidder_budget import AutobiddingBudget

## the paper's instance: 4 queries, advertiser 1's favourites first
V1 = [2.1, 40, 30, 20]
V2 = [1, 20, 25, 100]
TRUE_BUDGETS = (20, 49)
LIE_BUDGET = 10

## the two equilibria the paper reports
HONEST_MU = (0.70, 0.91)      # true budget 20: advertiser 1 wins q1, q2
LIE_MU = (1.00, 10 / 46)      # reported budget 10: advertiser 1 wins q1, q2, q3

RED = "#d03b3b"               # status colour: over budget
FPS = 12


## who wins each query, what the winner pays, and each advertiser's (value won, amount paid),
## computed by the discrete second-price code
def outcome(mu):
    game = AutobiddingBudget(2, len(V1), [V1, V2], list(TRUE_BUDGETS))
    wins, totals = game.bid_outcome(list(mu))
    winners = [w[3] for w in wins]
    prices = [w[2] for w in wins]
    return winners, prices, [t[0] for t in totals], [t[1] for t in totals]


## the paper's three checks for an equilibrium: allocation, budgets, nobody can afford one more query
def check_paper_equilibrium(mu, budget1, expected_winners):
    winners, _, _, paid = outcome(mu)
    assert winners == expected_winners, winners
    assert paid[0] <= budget1 + 1e-9 and paid[1] <= TRUE_BUDGETS[1] + 1e-9, paid
    next1 = winners.index(1)                          # the next query advertiser 1 would take
    next2 = len(winners) - 1 - winners[::-1].index(0)  # the next query advertiser 2 would take
    assert paid[0] + mu[1] * V2[next1] > budget1
    assert paid[1] + mu[0] * V1[next2] > TRUE_BUDGETS[1]
    return mu[1] * V2[next1]


# ---------- drawing ----------

def draw_queries(ax, mu):
    """Per query: what it is worth (light), the bid (solid), and who wins (shading)."""
    winners, prices, _, _ = outcome(mu)
    ax.clear()
    x = np.arange(len(V1))
    ymax = 1.3 * max(V2)
    for q, w in enumerate(winners):
        ax.axvspan(q - 0.5, q + 0.5, color=COLORS[w], alpha=WASH, lw=0)
        ax.text(q, 0.97 * ymax, f"{NAMES[w]} wins\npays {_money(prices[q])}", ha="center", va="top", fontsize=13)
    for i, (values, dx) in enumerate([(V1, -0.19), (V2, 0.19)]):
        bids = mu[i] * np.array(values)
        ax.bar(x + dx, values, 0.34, color=COLORS[i], alpha=0.2, lw=0)
        ax.bar(x + dx, bids, 0.34, color=COLORS[i], lw=0)
        for q, b in enumerate(bids):
            ax.text(q + dx, b + 1.2, _money(b), ha="center", va="bottom", fontsize=11, color=MUTED)
    ax.set_xlim(-0.5, len(V1) - 0.5)
    ax.set_ylim(0, ymax)
    ax.set_xticks(x, [f"q{q + 1}" for q in x])
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("bid / worth ($)")


def draw_spend(ax, mu, reported):
    """Spend against the budget each autobidder is told; red if over. A lie shows the true budget too."""
    _, _, _, paid = outcome(mu)
    budgets = (reported, TRUE_BUDGETS[1])
    ax.clear()
    for i, y in enumerate([1, 0]):
        over = paid[i] > budgets[i] + 1e-9
        ax.barh(y, paid[i], height=0.5, color=RED if over else COLORS[i])
        ax.plot([budgets[i]] * 2, [y - 0.38, y + 0.38], color=INK, lw=2.5)
        note = "  ✕ over budget" if over else ""
        ax.text(1.02, y, f"spent {_money(paid[i])} of {_money(budgets[i])}{note}",
                transform=ax.get_yaxis_transform(), va="center", fontsize=14, color=RED if over else INK)
    if reported != TRUE_BUDGETS[0]:
        ax.plot([TRUE_BUDGETS[0]] * 2, [0.62, 1.38], color=MUTED, lw=1.5, ls="--")
        ax.text(TRUE_BUDGETS[0], 1.42, "true budget", ha="center", va="bottom", fontsize=11, color=MUTED)
    ax.text(reported, 1.42 if reported == TRUE_BUDGETS[0] else 1.8, "told budget" if reported != TRUE_BUDGETS[0]
            else "budget", ha="center", va="bottom", fontsize=11, color=MUTED)
    ax.set_xlim(0, 55)
    ax.set_ylim(-0.5, 2.1)
    ax.set_yticks([1, 0], NAMES)
    ax.tick_params(axis="y", length=0)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)


def draw_value(ax, mu, reported, compare=False):
    """Advertiser 1's value won; greyed out if it can't afford it; at the end, honest vs lying side by side."""
    _, _, value, paid = outcome(mu)
    ax.clear()
    ax.axis("off")
    if not compare:
        affordable = paid[0] <= reported + 1e-9
        ax.text(0, 0.75, f"{NAMES[0]}'s value won" if affordable else "would win (can't afford)",
                fontsize=15, color=MUTED)
        ax.text(0, 0.25, _money(value[0]), fontsize=36, weight="semibold",
                color=COLORS[0] if affordable else "#b3b3b3")
        return
    honest, lie = outcome(HONEST_MU)[2][0], outcome(LIE_MU)[2][0]
    for y, label, v, alpha in [(0.62, "honest ($20)", honest, 0.35), (0.18, f"lie (${LIE_BUDGET})", lie, 1.0)]:
        ax.barh(y, v / 80, height=0.28, color=COLORS[0], alpha=alpha)
        ax.text(0, y + 0.19, f"{label}: value {_money(v)}", fontsize=14)
    ax.text(lie / 80 + 0.02, 0.18, f"+{100 * (lie / honest - 1):.0f}%", va="center", fontsize=18, weight="semibold")
    ax.set_xlim(0, 1.25)
    ax.set_ylim(0, 1)


def layout():
    fig, caption = _figure("The paper's counterexample: lying about the budget", "")
    for i, text in enumerate(["solid: bid", "light: what the query is worth", "shading: who wins"]):
        fig.text(0.07 + 0.16 * i + 0.05 * (i > 1), 0.785, text, fontsize=13, color=MUTED, va="center")
    queries = fig.add_axes([0.07, 0.33, 0.58, 0.42])
    spend = fig.add_axes([0.15, 0.04, 0.33, 0.2])
    knobs = fig.add_axes([0.72, 0.5, 0.25, 0.27])
    value = fig.add_axes([0.74, 0.07, 0.23, 0.3])
    return fig, caption, (queries, spend, knobs, value)


def draw(axes, caption, state):
    queries, spend, knobs, value = axes
    draw_queries(queries, state["mu"])
    draw_spend(spend, state["mu"], state["reported"])
    _draw_knobs(knobs, state["mu"])
    draw_value(value, state["mu"], state["reported"], state.get("compare", False))
    caption.set_text(state["caption"])


# ---------- story ----------

def story():
    """Every frame of the GIF, as a list of states. Also returns the key frames by name."""
    step3_cost = check_paper_equilibrium(HONEST_MU, TRUE_BUDGETS[0], [0, 0, 1, 1])
    q4_cost = check_paper_equilibrium(LIE_MU, LIE_BUDGET, [0, 0, 0, 1])
    _, _, _, honest_paid = outcome(HONEST_MU)

    honest = dict(mu=HONEST_MU, reported=TRUE_BUDGETS[0],
                  caption=f"Honest budget $20: the autobidders settle at μ = (0.70, 0.91). "
                          f"Advertiser 1 wins q1 and q2.")
    trying = dict(mu=(0.78, HONEST_MU[1]), reported=TRUE_BUDGETS[0],
                  caption=f"To also win q3, Advertiser 1 would pay {_money(honest_paid[0] + step3_cost)}, "
                          f"over its $20 budget. So it stays put: an equilibrium.")
    told = dict(mu=HONEST_MU, reported=LIE_BUDGET,
                caption=f"Advertiser 1 tells its autobidder: \"my budget is only ${LIE_BUDGET}\". "
                        "The old bids now overspend.")
    lie = dict(mu=LIE_MU, reported=LIE_BUDGET,
               caption=f"The autobidders settle at μ = (1.00, 0.22): Advertiser 1 now wins q1, q2 and q3, "
                       f"and can't afford q4 (+{_money(q4_cost)}).")
    result = dict(lie, compare=True,
                  caption="Per the paper: reporting half its budget, Advertiser 1 wins more value. "
                          "The auction is not incentive compatible.")

    frames = []
    hold = lambda state, seconds: frames.extend([state] * int(seconds * FPS))
    hold(honest, 3.5)
    for mu1 in np.linspace(HONEST_MU[0], 0.78, 12):
        frames.append(dict(trying, mu=(mu1, HONEST_MU[1]), caption=honest["caption"] if mu1 < 0.758 else trying["caption"]))
    hold(trying, 3)
    for mu1 in np.linspace(0.78, HONEST_MU[0], 6):
        frames.append(dict(honest, mu=(mu1, HONEST_MU[1])))
    hold(honest, 1)
    for b in np.linspace(TRUE_BUDGETS[0], LIE_BUDGET, 10):
        frames.append(dict(told, reported=b))
    hold(told, 2.5)
    for t in np.linspace(0, 1, 18):
        mu = tuple((1 - t) * a + t * b for a, b in zip(HONEST_MU, LIE_MU))
        frames.append(dict(lie, mu=mu, caption="Both autobidders re-adjust their knobs to the new budget…"))
    hold(lie, 4)
    hold(result, 5)
    return frames, dict(paper_1_honest=honest, paper_2_why_it_stops=trying, paper_3_lie=lie, paper_4_result=result)


def main():
    _style()
    frames, key_frames = story()
    for name, state in key_frames.items():
        fig, caption, axes = layout()
        draw(axes, caption, state)
        _save(fig, f"{name}.png")
    fig, caption, axes = layout()
    _save_gif(fig, "paper_counterexample.gif", lambda state: draw(axes, caption, state), frames, fps=FPS)


if __name__ == "__main__":
    main()
