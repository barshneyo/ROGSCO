# ROGSCO — Resilient Online Graph-based Supply Chain Optimization

**Graph ML, reinforcement learning and exact optimisation for disruption-robust fuel distribution.** ROGSCO plans how tanker trucks carry fuel
from terminals to retail stations when roads close, refineries fall short and demand surges, all at once. It runs on the real road
network of Philadelphia (30 depots, 160 stations, 3,363 roads), and its disruptions are calibrated to about 20 years of public records.

> **Write-up only.** ROGSCO is my MSc thesis at RKMVERI, Belur (supervised by Br. Bhashwarachaitanya (Tamal Maharaj)).
> The code will be released after the thesis is submitted.

<p align="center"><img src="dgkcgc_clusters_philadelphia%20(1).png" width="620" alt="DGKCGC delivery zones on Philadelphia's road network"></p>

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
    C --> O["Optimisation model<br/>exact daily plan<br/>with a cost bound"]
    F --> O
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
  $`J(\pi) = 0.5\,\mathbb{E}[c] + 0.5\,\mathrm{CVaR}_{0.75}[c]`$, where the cost $`c`$ counts distance, a charge per truck, detours,
  unmet demand, hazmat exposure over a per-route budget, and road risk.
- **Optimisation model**. A mixed-integer programme, solved with HiGHS, that plans the day for the operator's own fleet, reports how far
  that plan can be from the best possible one, and gives a reason for every station it leaves out. The full model is given below.

## The optimisation model

The RL agent re-plans in milliseconds but cannot say how far its plan is from the best one. The optimisation model answers a different
question: **given the tankers an operator owns, which stations should each of them serve today, and how good is that plan?** The operator
enters the fleet, the prices and the working rules. The pipeline supplies the zones, the closure probabilities, the stations' demand and
the depots' stock.

**The rules**

| Topic | Rule |
|---|---|
| Stations | Served by at most one truck a day, with no split deliveries; open for delivery at any hour |
| Trips | At most three stops, starting and ending at the same depot; a truck may make several trips a day |
| Tankers | Small, medium and large, with 1, 2 and 3 compartments; one compartment serves one station |
| Load | Every truck leaves filled to exactly a set share γ of its tank, and only if the depot holds that much |
| Closed roads | No leg into a station whose road is more than 50% likely to be closed; otherwise take the detour if it is allowed and cheaper, or skip the station |
| Hazmat | A trip's expected exposure to closed roads above 0.6 is penalised |
| Hours | Each trip and each truck's day have a time limit, including loading and unloading |
| Breakdowns | If a truck breaks down, the rest of its trip is lost |

**Step 1: choose the trips in each zone.** With at most three stops, every allowed trip can be listed in advance. The model picks the
best set of them:

```math
\min\ \sum_j m_j\Bigl(1-\sum_{r \ni j} y_r\Bigr) + \sum_r d_r\,y_r + (1-\mu)\,\frac{1}{K}\sum_k C_k + \mu\Bigl[\eta + \frac{1}{(1-\alpha)K}\sum_k \sigma_k\Bigr]
```

subject to

```math
\begin{aligned}
& C_k = \sum_r c_r^k\,y_r,\quad \sigma_k \ge C_k-\eta,\quad \sigma_k \ge 0 & \quad & \text{for every scenario } k \\
& \sum_{r \ni j} y_r \le 1 & & \text{for every station } j \\
& a_r\,y_r + \sum_{r' \prec r} o_{r'}\,y_{r'} \le S_i & & \text{for every trip } r \text{ of depot } i \\
& \sum_{r \in \mathcal{R}_s} h_r\,y_r \le W N_s & & \text{for every tanker size } s \\
& y_r \in \lbrace 0,1 \rbrace & & \text{for every trip } r
\end{aligned}
```

| Symbol | Meaning |
|---|---|
| $`y_r`$ | 1 if trip $`r`$ is used, 0 if not |
| $`m_j`$ | price of leaving station $`j`$ without fuel, in proportion to its demand |
| $`d_r`$ | cost of trip $`r`$ that does not depend on closures: departure, distance, load carried, exposure penalty and expected breakdown loss |
| $`c_r^k,\ C_k`$ | closure cost of trip $`r`$, and of the whole plan, in scenario $`k`$ |
| $`K`$ | number of closure scenarios (16), drawn from the forecaster's probabilities |
| $`\eta,\ \sigma_k`$ | helper variables that measure the CVaR, the average of the worst 25% of scenarios ($`\alpha = 0.75`$) |
| $`\mu`$ | weight on those worst scenarios (0.5) |
| $`a_r,\ o_r`$ | fuel loaded and fuel delivered on trip $`r`$ |
| $`r' \prec r`$ | trips of the same depot that leave before trip $`r`$ |
| $`S_i`$ | stock of depot $`i`$ |
| $`h_r,\ W,\ N_s`$ | hours of trip $`r`$, working hours per truck per day, and number of tankers of size $`s`$ |
| $`\mathcal{R}_s`$ | trips made by tankers of size $`s`$ |

In order, the objective adds the price of missed stations, the cost of the trips, the average closure cost and the cost of the worst
closures. The constraints serve each station at most once, keep every depot within its stock, and keep every tanker size within its
working hours.

**Step 2: divide the tankers between the zones.** Step 1 is solved for every useful number of tankers, which gives each zone $`c`$ a table
of best costs $`G_c`$. The fleet is then split to minimise the total:

```math
\min \sum_c G_c(N^c) \qquad \text{subject to}\qquad \sum_c N_s^c \le N_s \quad \text{for every tanker size } s
```

**How good is the plan?** Both steps are solved with HiGHS. A lower bound from column generation then shows the most that any other plan
could save. Every plan is fitted into a timetable, re-checked from its stops alone, and scored on 2,000 closure draws that the solver has
not seen.

## Results (Case 3A: all three disruptors)

All results are in simulation: the road network and the disruption rates are real, while per-road closures are simulated, because no
public per-road closure record exists.

**Clustering.** With learned leaders, DGKCGC beats a MinCutPool GNN baseline (same leaders, rules and training target) in **99.2%** of
1,800 disrupted trials, and in 99.6% in the two cases with fewer disruptors. The choice of leaders matters: with area-coverage leaders
it wins 67% here and only 5% when road closures are the only disruptor. The baseline also ends with more clusters (23 against 17), so part
of the margin may come from that.

**Forecasting.** TrB-STRA-GAT reaches a test AUC of **0.925** on all roads against 0.851 for persistence (0.769 on roads about to close),
and is well calibrated (ECE 0.008). Its risk-aware attention terms, the core of the fraud-detection model, add no measurable accuracy.

**Control.** The trigger re-clusters on **4.5%** of time steps. In the five steps after a disruption its zones are the freshest of the
three policies tested (staleness 0.047, against 0.083 for a fixed schedule with the same budget), although the fixed schedule is
slightly fresher on average (0.108 against 0.130).

### Urgent re-planning: the RL agent

On 272 test problems, with the RL agent averaged over three seeds. OR-Tools with the hazmat objective had up to 5 s per problem.

<p align="center"><img src="dispatch_results_case3A%20(1).png" width="900" alt="Robust cost, hazmat violations and unmet demand of the RL agent and four industrial planners"></p>

| Planner | Closure-robust cost | Hazmat violations / plan | Unmet under closures | Trucks / plan | Planning time |
|---|---:|---:|---:|---:|---:|
| **RL agent (greedy)** | 3.772 | 0.027 | 43.0% | 5.3 | 2 ms |
| **RL agent (best of 8)** | 3.716 | 0.007 | **42.9%** | 5.1 | 3 ms |
| OR-Tools (guided local search) | 5.350 | 0.747 | 48.1% | 2.0 | 0.4 s |
| Clarke–Wright savings | 4.938 | 0.542 | 44.7% | 2.6 | 2 ms |
| OR-Tools + hazmat objective | **3.714** | **0.000** | 44.6% | 2.8 | up to 5 s |
| Clarke–Wright + hazmat limit | 3.884 | 0.018 | 44.0% | 3.2 | < 1 ms |

- **Against planners that ignore hazmat risk, it wins clearly.** It cuts the closure-robust cost by **29%** against OR-Tools and 24%
  against Clarke–Wright, in every seed, with far fewer hazmat violations.
- **Against hazmat-aware Clarke–Wright, it wins:** by 2.9% with one plan and **4.3%** with the best of eight, in every seed.
- **Against hazmat-aware OR-Tools, it depends on the time allowed.** At 0.5 s per problem the agent wins by 2.3% (one plan) and 3.7%
  (best of eight). With up to 5 s, OR-Tools wins by 1.7% and 0.2%.
- **The trade-off.** The agent buys its robustness with many small, partly filled trucks: 5.3 per plan, against 2.0 for OR-Tools and
  2.8 for hazmat-aware OR-Tools.

**Truck-loading rules.** I retrained the agent under 31 loading settings: a minimum share delivered per trip, an exact load at departure
(10% to 99% of the tank) and a cap on the fuel a truck brings back. Rules that force fuller trucks cut the fleet by up to 54% and fuel
per stop by up to 25%, but raise the closure-robust cost by up to 26%. The agent stays ahead of plain OR-Tools in 30 of the 31 settings
and behind hazmat-aware OR-Tools in all of them.

<p align="center"><img src="loading_rules_sweep%20(1).png" width="820" alt="RL agent's gain over each planner and trucks per plan under three loading rules"></p>

### The plan of the day: the optimisation model

Five test days with nine tankers (five small, three medium, one large). OR-Tools and Clarke–Wright follow the same hazmat, stock,
compartment, load and working-hour rules, with the same trucks in the same zones. Fleet, prices and hours are illustrative.

<p align="center"><img src="optimisation_model_results.png" width="900" alt="Cost of the industrial planners minus the cost of the optimisation model, by day and by zone size, and stations served at each load level"></p>

In (a) and (b), bars above zero mean that the planner costs more than the optimisation model.

| Average per day | Optimisation model | OR-Tools + hazmat | Clarke–Wright + hazmat |
|---|---:|---:|---:|
| Cost of the day | **$75,602** | $75,770 (+0.2%) | $77,835 (+3.0%) |
| Stations served (of 160) | **88.6** | 87.4 | 86.6 |
| Fuel delivered (gallons) | **296,384** | 295,684 | 289,115 |
| Trips above the hazmat exposure limit | 0.8 | **0.6** | **0.6** |
| Furthest the plan can be from the best one | **1.6%** | not known | not known |
| Planning time, all five days | 230 s | 637 s | **2 s** |

- **Against hazmat-aware Clarke–Wright, it wins on all five days.** With the same nine tankers it delivers 2.5% more fuel (7,269
  gallons a day) and serves two more stations.
- **Against hazmat-aware OR-Tools, it is nearly a tie.** Over 28 daily zone plans it wins 7, ties 18 and loses 3. It never loses in zones
  of 12–16 stations; in the largest zone (54 stations) it is cheaper on two days and dearer on three. What it adds is the cost bound, the
  split of the fleet between zones and the reason for each missed station.
- **What it tells an operator.** Nine tankers reach only 55% of the stations, and they spend most of their hours loading and unloading,
  not driving. More tankers or faster loading would help more than shorter routes.

Most of the daily cost is the price put on stations that get no fuel ($1,000 for an average station), so the differences in dollars
scale with that price. Planning times come from different machines and show scale only.

### Do the disruptors cause one another?

Before coupling the disruptors in the model, I tested four cause-and-effect links (for
example, road disruption leading to supplier failure) on about 20 years of weekly EIA, NOAA and OpenFEMA data. None holds once the
calendar is controlled for (coupling strength κ = 0–0.11). ROGSCO therefore models the disruptors as co-occurring, driven by shared
weather and seasons, rather than as causing one another.

## Limits

- **Simulation.** Results come from one city and simulated closures, so they show that the components learn and compare fairly, not
  that they beat real dispatch.
- **This is the offline version.** An online version, running on live feeds, is next.
- **Consolidation.** The agent's fleet is its weak point; an operator would want fewer, fuller trucks. The optimisation model fixes the
  fleet and fills every truck, but it has been tested on five days of one case, and it leaves some zones without fuel.

## Data

OpenStreetMap (network and fuel stations); PHMSA hazardous-liquid incident files, 2006–2026; EIA weekly refinery utilisation and
product supplied; OpenFEMA disaster declarations; and public road, bridge, weather and labour datasets for the other disruption
factors.

---
Barshneyo Chakraborty · [LinkedIn](https://www.linkedin.com/in/barshneyo-chakraborty/) · cbarshneyo@gmail.com
