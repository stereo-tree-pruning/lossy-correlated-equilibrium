<div align="center">

# Lossy Correlated Equilibrium

**Correlated Equilibrium When Recommendations Get Lost**

Coordination through a mediator whose messages may not arrive: theory, exact algorithms, experiments.

<img alt="python: 3.12" src="https://img.shields.io/badge/python-3.12-257de0">
<img alt="solver: HiGHS" src="https://img.shields.io/badge/solver-HiGHS-00b894">
<img alt="data: none needed" src="https://img.shields.io/badge/data-none%20needed-f47230">
<a href="LICENSE"><img alt="code: MIT" src="https://img.shields.io/badge/code-MIT-555555"></a>

<a href="#idea">Idea</a> · <a href="#results">Results</a> · <a href="#quick-start">Quick start</a> · <a href="#reproduce">Reproduce</a> · <a href="#scripts-and-results">Scripts and results</a> · <a href="#data-and-licences">Data and licences</a>

</div>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/headline-dark.png">
  <img alt="Share of the gain from correlation that is kept against the loss probability: 80, 63, 41, 28 and 13 percent for the optimal lossy equilibrium" src="docs/headline-light.png">
</picture>

## Idea

In a **correlated equilibrium** a mediator recommends an action to every player, and nobody gains by disobeying. This assumes that each recommendation arrives. In practice messages get lost, and a player who receives nothing must still act.

In a **lossy correlated equilibrium** (*q*-LCE) the message to player $i$ is lost independently with a known probability $q_i$. A player without a message follows a *default*, and this default is part of the equilibrium: obeying and following the default must both be best responses.

<p align="center"><img src="docs/example.png" alt="A small game, the lossy channel, and the best value against the loss probability" width="100%"></p>

(a) A game in which the mediator recommends each shaded cell with probability 1/2. (b) Only the receiver knows that a message is missing. (c) In some games the value falls slowly with the loss, in others almost everything is gone at once.

### How it works

For fixed defaults the best equilibrium is a linear program. Over all mixed defaults the problem is NP-hard, and a spatial branch and bound solves it: one linear program bounds a whole box of defaults, a second one finds an equilibrium inside. The result comes with a certified upper bound.

<p align="center"><img src="docs/method.png" alt="Branch and bound on a two by two game with the bounds of all boxes" width="100%"></p>

<p align="right"><sub>Icons in the figure by <a href="https://icons8.com">Icons8</a></sub></p>

## Results

Share of the gain from correlation that is kept, in percent, for the worse-off player in 401 two-player games from 12 classes:

| Loss probability | 1% | 5% | 10% | 20% | 30% | 50% |
|:--|--:|--:|--:|--:|--:|--:|
| **Optimal *q*-LCE** | **95** | **80** | **63** | **41** | **28** | **13** |
| Best pure defaults | 95 | 79 | 63 | 40 | 26 | 7 |
| Equilibrium with a safety margin | 73 | 36 | 17 | 4 | 0 | 0 |
| Loss ignored, value if all obey | 95 | 75 | 51 | 10 | −23 | −69 |
| *games in which someone gains by disobeying* | *49* | *52* | *54* | *57* | *64* | *84* |

* For almost all payoff tables the value falls at most **linearly** in the loss probability.
* In some games **any** positive loss leaves only an arbitrarily small part of the value, and neither sending messages again nor any fixed number of confirmations helps.
* **What is known matters.** If the mediator learns which messages will be lost, it keeps the whole gain in all 575 games at a loss of 10%, and small losses cost nothing in any game.
* **Pure defaults** with one linear program each are almost as good as the optimum.

<details>
<summary><b>Result figure</b></summary>
<br>

![Gain kept against the loss probability, and the share of games whose value jumps](docs/results.png)

(a, b) Share of the gain that is kept, for the worse-off player and for the total payoff. (c) Share of games whose value jumps at a loss probability of 0.0001, by the range of the integer payoffs.

</details>

> [!NOTE]
> The theory assumes independent losses with known probabilities, and players who know that a message is missing. A design that must hold over a whole range of loss probabilities keeps much less of the gain. The games come from generators, not from field data.

## Quick start

```bash
pip install -r requirements.txt
python examples/quickstart.py
```

This solves the game of chicken for several loss probabilities:

```text
best correlated equilibrium 10.500, best Nash equilibrium 9.333

    q    value    bound   defaults (go, wait)          largest gain from disobeying
 0.00   10.500   10.500   [1. 0.] [1. 0.]                0.0e+00
 0.05   10.245   10.245   [1. 0.] [1. 0.]                5.3e-17
 0.10   10.111   10.111   [0. 1.] [1. 0.]                1.0e-16
 0.20   10.000   10.000   [0. 1.] [0. 1.]                0.0e+00
 0.30   10.000   10.000   [0. 1.] [0. 1.]                0.0e+00
 0.50    9.708    9.713   [0.16 0.84] [0.17 0.83]        0.0e+00
```

With your own game:

```python
import numpy as np, lossy as L                  # in src/

U = [A, B]                                      # payoff matrices of the two players
value, bound, mu, d, nodes = L.Two(U, (.1, .1)).solve(gap=1e-3)          # total payoff
value, bound, mu, d, nodes = L.Two(U, (.1, .1), 'min').solve(gap=1e-3)   # worse-off player
mu                                              # distribution of the recommendations
d                                               # the two defaults
L.fixed(U, (.1, .1), d)                         # best equilibrium for given defaults, any number of players
```

## Reproduce

The result tables and data figures can be rebuilt from the stored results. This takes less than a minute and needs no data.

```bash
python reproduce.py          # rebuilds them and compares them with the shipped version
python reproduce.py --list   # shows the commands
```

Checks of the propositions and theorems:

```bash
cd src
python test_core.py 0 30       # end points and monotonicity, against correlated and Nash equilibria
python test_cont.py 0 100      # continuity
python test_generic.py 0 100   # linear loss for almost all payoff tables
python test_jump.py            # the game in which the value jumps
python test_hard.py 0 4        # the hardness reduction
python test_sample.py 1 6 .6   # defaults with small support
python test_joint.py 0 60      # losses that occur together
python test_vertices.py
python test_two.py
python test_protocol.py know       # a mediator who knows the losses
python test_protocol.py chain      # automatic exchange of confirmations
python test_protocol.py bounded 0  # no fixed number of confirmations helps
```

The complete experiments, in order and with running times, are described in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

## Scripts and results

Scripts are in `src/`. Names without a folder are LaTeX tables in `tables/`; `tables_color/` holds the same tables with row colours and marked best values. `known` exists only in `tables_color/`.

| Result | Runs | Evaluation | Output |
|:--|:--|:--|:--|
| A game, the lossy channel, four value curves | `curves.py` | `fig1.py` | `figures/fig1_example` |
| Complete run of the algorithm | | `fig_flow.py` | `figures/fig3_flow` (needs icons that are not included) |
| Main comparison on 12 classes of games | `exp_t3.py`, `find_jump.py`, `curves.py` | `analyse.py` | `figures/fig2_results`, `methods`, `classes` |
| Losses that occur together | `exp_more.py together`, `exp_round2.py joint` | `analyse_round2.py` | `together` |
| Unknown and unequal losses, larger games | `exp_more.py` | `analyse_more.py` | `range`, `unequal`, `large` |
| Three players with three actions | `exp_more.py three`, `exp_round2.py mixed` | `analyse_round2.py` | `three` |
| Three players with two actions, certified | `exp_three_exact.py` | `table_three_exact.py` | `three_exact` |
| Complete enumeration of small games | `exp_enum.py` | `table_enum.py` | `enum` |
| One channel, several senders | `exp_channel.py`, `exp_nsend.py` | `table_channel.py` | `channel` |
| A mediator who knows which messages will be lost | `informed.py` | `table_informed.py` | `known` |
| Second solution of all main runs | `recheck_lp.py` | `recheck_lp.py sum` | printed |

The definitions and the exact algorithm are in [`src/lossy.py`](src/lossy.py), the game classes in [`src/games.py`](src/games.py).

## Layout

```text
lossy-correlated-equilibrium
├── src/            algorithms (lossy.py), games, checks, experiments, analysis
├── examples/       quickstart.py
├── results/        one JSON line per game, and summary numbers
├── figures/        figures as PDF and PNG
├── tables/         LaTeX tables, in tables_color/ with colours
├── docs/           list of all experiments, images of this page
└── reproduce.py    rebuilds all tables and figures
```

## Data and licences

* Code and results: **MIT** (see [LICENSE](LICENSE)).
* No data are needed; all games come from the generators in `src/games.py` with fixed seeds.
