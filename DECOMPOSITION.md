# DECOMPOSITION — the task in named parts, before any code

**The task:** We have a shop. We want a good rule for ordering stock. We find a rule in three ways (order-up-to sweep, value iteration, Q-learning). We score all three rules in the same way. Then we change one thing in the shop and compare again. At the end we choose one way and explain why.

I wrote this file before I changed or ran any cell in the notebook.

---

## 1. The subproblems

I cut the task into eight small parts.

| # | Name | What it does |
|---|---|---|
| **S1** | Shop description | Holds all facts about the shop: shelf size, prices, costs, demand, start stock, $\gamma$, and the delivery fee $K$. All other parts read the shop from here. |
| **S2** | Build the model | Makes the full table of the shop: $P[a,s,s']$ (the chance to go from stock $s$ to stock $s'$ after order $a$) and $R[s,a]$ (the average profit). It also makes a mask: which orders fit on the shelf. |
| **S3** | Route A – order-up-to sweep | Tries every rule "fill the shelf up to $S$" in the simulator many times. It keeps the $S$ with the best average result. It does not use $P$. |
| **S4** | Route B – value iteration | Uses $P$ and $R$. It repeats $Q = R + \gamma \cdot P \cdot V$ and $V = \max Q$ until $V$ stops changing. It gives the best order for each stock. It uses no days. |
| **S5** | Route C – Q-learning | Lives in the shop day by day. Every day it chooses an order ($\varepsilon$-greedy), sees the profit and the new stock, and changes one number $Q(s,a)$. It never sees $P$ or $R$. |
| **S6** | Score and compare | One judge for all rules: the exact expected discounted profit from stock 5 in a shop with no end. It computes $\text{regret} = \text{best score} - \text{score}$. It shows mean, sd, min, and max over the same 10 seeds. It also counts the cost: days, backups, and seconds. |
| **S7** | Experiments | (a) Changes the delivery fee $K$ and runs S3–S6 again. (b) Gives the sweep and Q-learning the same number of days and runs them again for several numbers of days. Then saves all numbers in `results.json`. |
| **S8** | Choice and explanation | Uses the tables and the ideas behind each route. It says which route is best, for which manager, when the answer changes, and what we cannot know. |

**Is anything missing?** I check each part of the task sentence:
* "we have a shop" $\rightarrow$ **S1**
* "three ways" $\rightarrow$ **S3, S4, S5** (S4 needs S2; S6 also uses S2)
* "score in the same way" $\rightarrow$ **S6**
* "change one thing" and "same number of days" $\rightarrow$ **S7**
* "choose and explain" $\rightarrow$ **S8**

Every part of the sentence has a subproblem.

**Do parts overlap?** No. Only S2 makes $P$ and $R$. Only S6 gives a score. Only S3–S5 make rules. The routes do not score themselves. The sweep uses its own averages only to choose $S$; its reported score comes from S6, the same as for the other routes.

**Why not fewer parts?** I could put S3, S4, and S5 into one part "find a rule". But they need different things: a simulator, a table, or days of experience. This difference is the main point of the lab, so I keep them apart. I keep S2 apart from S4 because S6 also needs the table, and because I want one clear place that decides who may see $P$. I keep S6 apart from S7 because S7 changes only the inputs ($K$, days), while the judge must stay the same.

---

## 2. Inputs, outputs and data flow

There are $n = 11$ states (stock $0..10$) and $m = 11$ actions (order $0..10$).

| # | Inputs | Outputs | If something is wrong |
|---|---|---|---|
| **S1** | `capacity`: int, `price`, `unit_cost`, `holding_cost`, `shortage_cost`, `order_fixed_cost`: int $\ge 0$, `demand_probs`: tuple[float] (sum = 1), `start_stock`: int, `horizon`: int, $\gamma$: float in $[0, 1)$ | `shop`: ShopParams, $\gamma$ | Stop with an error (for example a negative cost, or probabilities that do not sum to 1). |
| **S2** | `shop` | `P`: float$[m,n,n]$ (each legal row sums to 1), `R`: float$[n,m]$, `mask`: bool$[n,m]$ | Orders that do not fit get zero rows and `mask = False`. A legal row that does not sum to 1 is a bug: stop. |
| **S3** | `shop` (simulator only), `n_episodes`: int, `seed`: int | `policy` (table $n \times m$, one `1` in each row), `level`: int, `days_used`: int | The rule always fits the shelf. With few episodes it can choose the wrong $S$. That is a result, not an error. |
| **S4** | `P`, `R`, `mask`, $\gamma$, `tol`, `max_sweeps` | `V`: float$[n]$, `Q`: float$[n,m]$, best `policy`, `sweeps`: int, `backups` = sweeps $\times$ legal pairs | Wrong shape or a non-finite value on a legal order: error. No convergence after `max_sweeps`: error, never a silent answer. |
| **S5** | simulator `env` (step: $(s,a) \rightarrow (r, s')$), `mask`, $\gamma$, `n_days`, `seed`, $\alpha_0$, `half_life`, $\varepsilon$ | `Q`: float$[n,m]$ ($-\infty$ for orders that do not fit), best `policy`, `days` = `backups` = `n_days` | Random orders come only from legal orders, and the best order is taken only over legal orders. So it can never return an illegal order. A bad rule after few days is a result. |
| **S6** | `shop`, $\gamma$, `policy`; results for each route over `seeds` = $0..9$ | `score`: float, `regret` $\ge 0$, table rows `{mean, sd, min, max, regret_mean, env_steps, backups, sec}` | A rule with illegal orders: reject. Regret clearly below 0 means S4 is wrong: show a warning. |
| **S7**
