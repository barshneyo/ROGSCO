# ROGSCO
# ROGSCO — Resilient Online Graph-based Supply Chain Optimization

**Graph ML and reinforcement learning for disruption-robust fuel distribution.** ROGSCO plans how tanker trucks carry fuel
from terminals to retail stations when roads close, refineries fall short and demand surges, all at once. It runs on the real road
network of Philadelphia (30 depots, 160 stations, 3,363 roads), and its disruptions are calibrated to about 20 years of public records.

> **Write-up only.** ROGSCO is my MSc thesis at RKMVERI, Belur (supervised by Br. Bhashwarachaitanya, Dr. Tamal Tanu Biswas).
> The code will be released after the thesis is submitted.

<p align="center"><img src="figures/dgkcgc_clusters_philadelphia.png" width="620" alt="DGKCGC delivery zones on Philadelphia's road network"></p>

## The problem

The terminal-to-retail leg of petroleum distribution is a capacitated, multi-depot, hazmat-constrained inventory-routing problem.
Three disruptors hit it together: road closures (**TrB**, transportation bottlenecks), refinery shortfalls (**SF**, supplier
failure) and demand surges (**SuDS**, sudden demand shocks). Hurricane Harvey (2017), the February 2021 freeze and the Colonial
Pipeline shutdown (2021) each brought all three within days. Most models treat such disruptions as independent, size them with
synthetic ranges and plan once. ROGSCO calibrates each disruptor to a public record, models them jointly, and re-plans when
the network changes.

## Pipeline

```mermaid
flowchart LR
    D["Public data<br/>OSM road network · PHMSA incidents<br/>EIA refinery utilisation · EIA demand · OpenFEMA"] --> G["Disruption-weighted graph<br/>A*(t) = A(t) ⊙ E_f(t)"]
    G --> C["DGKCGC<br/>disruption-guided clustering<br/>(delivery zones)"]
    G --> F["TrB-STRA-GAT<br/>graph-attention forecast of<br/>next-step road closures"]
    C --> R["RL dispatch agent<br/>CVaR-robust, hazmat-aware"]
    F --> R
    F --> P["Control plane<br/>event + risk-residual trigger"]
    P -- "re-cluster" --> C
    P -- "re-plan" --> R
```

- **DGKCGC** (Disruption-Guided Katz–Bonacich Centrality-based Graph Clustering). A learned Katz–Bonacich recurrence on the
  disruption-weighted graph gives every depot a broadcasting score and every station a receiving score. Depots are then grouped into
  delivery zones around learned leader depots, and the zones change as roads close or supply falls short.
- **TrB-STRA-GAT**. A spatio-temporal graph attention network that forecasts, for every road, the probability that it is closed at the
  next step. It is adapted from my fraud-detection model FFD-STRA-GAT, with bidirectional attention, a risk temperature and a risk gate.
- **Control plane**. It re-clusters on external events and when a damped, lagged risk residual crosses a threshold tuned on
  validation, so the zones are refreshed only when something changes.
- **RL dispatch agent**. One shared Transformer encoder with two heads chooses the depot, then the stops, inside each zone. It is
  trained with REINFORCE on a closure-robust objective over closure scenarios sampled from the forecaster,
  $J(\pi) = 0.5\,\mathbb{E}[c] + 0.5\,\mathrm{CVaR}_{0.75}[c]$, where the cost $c$ counts distance, a charge per truck, detours,
  unmet demand, hazmat exposure over a per-route budget, and road risk.

## Results (Case 3A: all three disruptors)

All results are in simulation: the road network and the disruption rates are real, while per-road closures are simulated, because no
public per-road closure record exists.

**Clustering.** With learned leaders, DGKCGC beats a MinCutPool GNN baseline (same leaders, rules and training target) in **88%** of
1,800 disrupted trials. With area-coverage leaders it wins only 14%, so the choice of leaders decides the comparison.

**Forecasting.** TrB-STRA-GAT reaches a test AUC of **0.908** on all roads against 0.819 for persistence (0.769 on roads about to close),
and is well calibrated (ECE 0.006). Its risk-aware attention terms, the core of the fraud-detection model, add no measurable accuracy.

**Control.** The trigger re-clusters on **3.6%** of time steps. In the five steps after a disruption its zones are the freshest of the
three policies tested (staleness 0.183, against 0.291 for a fixed schedule with the same budget), although the fixed schedule is
slightly fresher on average.

**Dispatch.** On 208 test problems, with the RL agent averaged over three seeds:

<p align="center"><img src="figures/dispatch_results_case3A.png" width="900" alt="Robust cost, hazmat violations and unmet demand of the RL agent and four industrial planners"></p>

| Planner | Closure-robust cost | Hazmat violations / plan | Unmet under closures | Trucks / plan | Planning time |
|---|---:|---:|---:|---:|---:|
| **RL agent (greedy)** | 2.873 | 0.054 | 26.5% | 6.2 | 2 ms |
| **RL agent (best of 8)** | **2.749** | 0.020 | **26.1%** | 5.9 | 2 ms |
| OR-Tools (guided local search) | 4.370 | 0.745 | 31.3% | 2.6 | 0.5 s |
| Clarke–Wright savings | 3.937 | 0.537 | 28.0% | 2.9 | < 1 ms |
| OR-Tools + hazmat objective | 2.784 | **0.014** | 28.3% | 3.3 | 0.5 s |
| Clarke–Wright + hazmat limit | 2.992 | 0.070 | 27.4% | 3.6 | < 1 ms |

- The agent cuts the closure-robust cost by **34%** against plain OR-Tools and **27%** against Clarke–Wright, in every seed, with
  10–14× fewer hazmat violations and the least unmet demand of any planner.
- Against the hazmat-aware planners, the greedy agent is 3.2% behind OR-Tools and 4.0% ahead of Clarke–Wright. Sampling eight plans,
  it beats both, by 1.3% and 8.1%, in all three seeds, while planning in milliseconds.
- **The trade-off.** The agent buys its robustness with many small, partly filled trucks (6.2 per plan against OR-Tools' 2.6).

**Truck-loading rules.** I retrained the agent under 29 loading settings: a minimum share delivered per trip, the load at departure
(including the 20–80% band in which an undivided tank sloshes) and a cap on the fuel a truck brings back. Rules that force fuller trucks
cut the fleet by up to 58% and fuel per stop by up to 29%, but raise the closure-robust cost by up to 37%. The agent stays ahead of
plain OR-Tools in every setting (by at least 9.5%) and behind hazmat-aware OR-Tools in every setting. At a 99% load, the legal
maximum, its result matches the unconstrained run.

<p align="center"><img src="figures/loading_rules_sweep.png" width="820" alt="RL agent's gain over each planner and trucks per plan under three loading rules"></p>

**Do the disruptors cause one another?** Before coupling the disruptors in the model, I tested four cause-and-effect links (for
example, road disruption leading to supplier failure) on about 20 years of weekly EIA, NOAA and OpenFEMA data. None holds once the
calendar is controlled for (coupling strength κ = 0–0.11). ROGSCO therefore models the disruptors as co-occurring, driven by shared
weather and seasons, rather than as causing one another.

## Limits

- **Simulation.** Results come from one city and simulated closures, so they show that the components learn and compare fairly, not
  that they beat real dispatch.
- **This is the offline version.** An online version, running on live feeds, is next.
- **Consolidation.** The agent's fleet is its weak point; an operator would want fewer, fuller trucks.

## Data

OpenStreetMap (network and fuel stations); PHMSA hazardous-liquid incident files, 2006–2026; EIA weekly refinery utilisation and
product supplied; OpenFEMA disaster declarations; and, in the other thesis cases, public road, bridge, weather and labour datasets
for the 18 disruption factors.

---
Barshneyo Chakraborty · [LinkedIn](https://www.linkedin.com/in/barshneyo-chakraborty/) · cbarshneyo@gmail.com
