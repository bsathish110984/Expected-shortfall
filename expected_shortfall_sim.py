"""Expected shortfall (ES): what VaR does not tell you.

Two simulated teaching cases (synthetic data):
 1. Two portfolios with the SAME 99% VaR but different tails. ES tells them apart.
 2. Two bonds where VaR says combining them is riskier than the sum of the parts
    (VaR is not subadditive). ES does not make that mistake.

Run:  python expected_shortfall_sim.py
"""
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 42
N = 2_000_000
SIGMA_A = 1.0          # daily volatility of portfolio A, in % of portfolio value
DF_B = 3               # degrees of freedom of portfolio B's fat-tailed returns
Z99, Z975 = 2.3263478740, 1.9599639845   # standard normal quantiles

def var_es(losses, level):
    """Empirical VaR and ES. `losses` positive = loss. Level e.g. 0.99."""
    q = np.quantile(losses, level)
    return q, losses[losses >= q].mean()

def normal_es(level_z, level, sigma):
    """Exact ES of a normal: sigma * pdf(z) / (1 - level)."""
    return sigma * math.exp(-0.5 * level_z ** 2) / math.sqrt(2 * math.pi) / (1 - level)

# ---------- Case 1: same VaR, different tails -------------------------------
def case1(rng):
    a = rng.normal(0, SIGMA_A, N)                       # normal returns, % per day
    t = rng.standard_t(DF_B, N)
    q99_t = np.quantile(t, 0.99)
    b = t * (Z99 * SIGMA_A / q99_t)                     # scale B to match A's 99% VaR
    la, lb = -a, -b                                     # losses
    out = {}
    for name, l in (("A", la), ("B", lb)):
        v99, e99 = var_es(l, 0.99)
        v975, e975 = var_es(l, 0.975)
        out[name] = dict(std=float(l.std()), var99=v99, es99=e99, es975=e975,
                         worst=float(l.max()), p_big=float((l > 5).mean()))
    return la, lb, out

# ---------- Case 2: VaR is not subadditive -----------------------------------
def case2():
    """Each bond: lose 100 with probability 4%, otherwise gain 2. Independent."""
    p, loss, gain = 0.04, 100.0, -2.0                   # in losses: +100 or -2
    bond = [(gain, 1 - p), (loss, p)]
    pair = [(2 * gain, (1 - p) ** 2), (loss + gain, 2 * p * (1 - p)), (2 * loss, p ** 2)]
    def var_es_discrete(dist, level):
        dist = sorted(dist, key=lambda x: -x[0])        # worst loss first
        tail, acc, es_sum = 1 - level, 0.0, 0.0
        var = None
        for x, pr in dist:
            take = min(pr, tail - acc)
            if take > 0:
                es_sum += take * x
                acc += take
            if acc >= tail - 1e-12 and var is None:
                var = x
        return max(var, 0.0), es_sum / tail             # VaR floored at 0 (a gain is no loss)
    return var_es_discrete(bond, 0.95), var_es_discrete(pair, 0.95)

def main():
    rng = np.random.default_rng(SEED)
    la, lb, r = case1(rng)
    print("CASE 1: same 99% VaR, different tail (losses in % of portfolio per day)")
    print(f"  Exact normal check: 99% ES = {normal_es(Z99, .99, SIGMA_A):.3f}, 97.5% ES = {normal_es(Z975, .975, SIGMA_A):.3f}")
    for k in ("A", "B"):
        d = r[k]
        print(f"  Portfolio {k}: std {d['std']:.3f} | VaR99 {d['var99']:.3f} | ES97.5 {d['es975']:.3f} | "
              f"ES99 {d['es99']:.3f} | worst day {d['worst']:.1f} | P(loss>5%) {d['p_big']:.4%}")
    print(f"  ES99 / VaR99: A {r['A']['es99']/r['A']['var99']:.2f}x, B {r['B']['es99']/r['B']['var99']:.2f}x")

    (bv, be), (pv, pe) = case2()
    print("\nCASE 2: two independent bonds, each loses 100 with probability 4% (else gains 2)")
    print(f"  Each bond:  VaR95 {bv:.1f} | ES95 {be:.1f}")
    print(f"  Sum of the two VaR95: {2*bv:.1f}  vs  portfolio of both VaR95: {pv:.1f}")
    print(f"  Sum of the two ES95 : {2*be:.1f}  vs  portfolio of both ES95 : {pe:.1f}")
    print(f"  P(at least one default) = {1-(0.96)**2:.2%}")
    plot(la, lb, r, (bv, be), (pv, pe))

def plot(la, lb, r, bond, pair):
    BG, INK, MUTED = "#0B1220", "#F4F6FB", "#A9B6CF"
    BLUE, ORANGE, GREEN = "#3987e5", "#d95926", "#199e70"
    plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "axes.edgecolor": MUTED,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                         "text.color": INK, "font.size": 11})
    fig, ax = plt.subplots(1, 3, figsize=(16, 5.4))
    fig.suptitle("Expected shortfall: what VaR does not show (simulated, synthetic data)",
                 fontsize=15, fontweight="bold", y=1.0)

    # (a) tail probability P(loss > x), log scale
    xs = np.linspace(1, 9, 160)
    for l, col, lab in ((la, BLUE, "A: normal returns"), (lb, ORANGE, "B: fat-tailed returns")):
        ls = np.sort(l)
        p = 1 - np.searchsorted(ls, xs) / len(ls)
        ax[0].plot(xs, np.clip(p, 1e-6, None) * 100, color=col, lw=2.5, label=lab)
    ax[0].axvline(r["A"]["var99"], color=MUTED, ls="--", lw=1.5)
    ax[0].text(r["A"]["var99"] + 0.12, 3e-4, "same 99% VaR\n(2.33%)", color=INK, fontsize=10)
    ax[0].set_yscale("log"); ax[0].set_ylim(1e-4, 20)
    ax[0].set_xlabel("Daily loss (% of portfolio)"); ax[0].set_ylabel("Chance of losing more than this (%)")
    ax[0].set_title("Same VaR, different tails", color=INK, loc="left")
    ax[0].legend(frameon=False, loc="upper right")

    # (b) VaR vs ES bars
    labs = ["99% VaR", "97.5% ES", "99% ES"]
    va = [r["A"]["var99"], r["A"]["es975"], r["A"]["es99"]]
    vb = [r["B"]["var99"], r["B"]["es975"], r["B"]["es99"]]
    x = np.arange(3); w = .38
    ba = ax[1].bar(x - w/2, va, w, color=BLUE, label="A: normal")
    bb = ax[1].bar(x + w/2, vb, w, color=ORANGE, label="B: fat-tailed")
    for bars in (ba, bb):
        for b in bars:
            ax[1].text(b.get_x() + b.get_width()/2, b.get_height() + .05, f"{b.get_height():.2f}",
                       ha="center", color=INK, fontsize=10)
    ax[1].set_xticks(x); ax[1].set_xticklabels(labs); ax[1].set_ylim(0, max(vb) * 1.18)
    ax[1].set_ylabel("Daily loss (% of portfolio)")
    ax[1].set_title("VaR is equal, ES is not", color=INK, loc="left")
    ax[1].legend(frameon=False, loc="upper left")

    # (c) subadditivity
    cats = ["Bond 1", "Bond 2", "Sum of\nthe two", "Portfolio\nof both"]
    var_v = [bond[0], bond[0], 2*bond[0], pair[0]]
    es_v = [bond[1], bond[1], 2*bond[1], pair[1]]
    x = np.arange(4)
    b1 = ax[2].bar(x - w/2, var_v, w, color=GREEN, label="95% VaR")
    b2 = ax[2].bar(x + w/2, es_v, w, color=ORANGE, label="95% ES")
    for bars in (b1, b2):
        for b in bars:
            ax[2].text(b.get_x() + b.get_width()/2, b.get_height() + 2, f"{b.get_height():.0f}",
                       ha="center", color=INK, fontsize=10)
    ax[2].set_xticks(x); ax[2].set_xticklabels(cats); ax[2].set_ylim(0, 185)
    ax[2].set_ylabel("Loss (units)")
    ax[2].set_title("VaR says combining adds risk", color=INK, loc="left")
    ax[2].legend(frameon=False, loc="upper left")

    for a in ax:
        for s in ("top", "right"): a.spines[s].set_visible(False)
        a.grid(color=MUTED, alpha=.15)
    fig.text(0.01, -0.02, "Left, centre: 2,000,000 simulated days, seed 42, B scaled to match A's 99% VaR. "
             "Right: each bond loses 100 with probability 4%, otherwise gains 2; independent. Education only.",
             color=MUTED, fontsize=9)
    fig.tight_layout()
    fig.savefig("expected_shortfall.png", dpi=160, bbox_inches="tight", facecolor=BG)

if __name__ == "__main__":
    main()
