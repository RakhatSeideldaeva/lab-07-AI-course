# JUSTIFICATION — which route, and why

All numbers here come from `lab07_three_routes.ipynb` in this repository. They are also in `results.json`.

If I do not say something else, the settings are: $\gamma = 0.95$. Score = exact expected discounted profit from stock 5 in a shop with no end. Seeds 0–9. Sweep = 30 episodes $\times$ 11 levels $\times$ 100 days = 33,000 days. Q-learning = 100,000 days with the given settings ($\alpha_0 = 0.5$, half-life 50, $\varepsilon = 0.2$). I did not change them. Value iteration stops when no value moves more than $10^{-6}$ tenge. "Fee shop" means the shop with a delivery fee $K = 200$ tenge.

---

## 1. What was held identical

**What I wrote and what was given.** I wrote three functions:
* `bellman_backup`: $Q[s,a] = R[s,a] + \gamma \sum_{s'} P[a,s,s'] V[s']$. I sum over the next stock with one `einsum`. Orders that do not fit get $-\infty$.
* `epsilon_greedy`: with chance $\varepsilon$ it takes a random legal order. Otherwise it takes the legal order with the biggest $Q$. If two orders are equal, it takes the smaller one (the same as `greedy_policy`).
* `q_update`: $Q[s,a] \mathrel{+}= \alpha (r + \gamma \max Q[s',a'] - Q[s,a])$, with the max only over legal orders. It always looks at the next stock, also on the last day of an episode, because the calendar cut is not the end of the shop.

I also chose `FIXED_COST = 200`. The shop, the model, the three drivers, the judge, and `compare_strategies` were given. I did not change them.

**Checks.** The notebook printed `check_bellman_backup`: all three tests passed, and `check_q_learning`: all tests passed (in Part 2 and again in Part 5).
* They test: the shape of $Q$; that $V = 0$ gives $Q = R$; that $V = 1000$ everywhere adds $\gamma \cdot 1000$ (so I sum over the next stock); five pairs against a direct average over demand; that $\varepsilon = 0$ is greedy; that $\varepsilon = 1$ gives only legal orders and many different ones; that $\varepsilon = 0.2$ picks the greedy order 80–93% of the time; and one update computed by hand ($10 \to 18.7$) that changes no other number.
* They do not test: when the driver stops, the last day of an episode, ties in `q_update`, or that Q-learning really gets close to the best rule.

Two more signs that my code is right. On the lecture shop value iteration gives order up to 4 when stock $\le 3$ with score 8,460.2. This is the same as the best order-up-to level in Part 1 (also 8,460.2). And one Q-learning run (seed 0, 100,000 days) finds the same rule with regret 0.0.

**What was the same.** `compare_strategies` runs every route with the same `ShopParams`, the same `GAMMA = 0.95`, the same `SEEDS = (0,...,9)` for both random routes, and the same judge `score_policy`. You can see this in the cells of Part 1 and Part 3. In 4b the fee shop is made once as `SHOP_K` and given to every route. No route scores itself. The sweep uses its own averages only to choose $S$. Its score in the table comes from `score_policy`, the same as the others.

**What was not the same (on purpose):** information and days. Value iteration uses the table and 0 days. The sweep uses 33,000 simulated days. Q-learning uses 100,000. In Part 4c the sweep and Q-learning get the same number of days. The only exception: the sweep cannot run with fewer than 2,200 days, so it used 2,200 days in the rows for 1,000 and 3,000 days. The times in seconds are from one computer. They only show the size, not exact values.

---

## 2. Why each route behaves as it does

**Order-up-to sweep.** Idea: Monte Carlo averages, but only inside a small family of rules.
The sweep guesses the value of each level by averaging many simulated results. The error of an average gets smaller like $1/\sqrt{\text{number of episodes}}$. So I expected: with enough episodes it finds the best level in its family, but it can never find a rule outside the family.
* On the lecture shop every seed chose level 4: score 8,460.2, sd 0.0, regret 0.0. Here the best rule is an order-up-to rule. (With costs that grow in a straight line and no fixed fee, an order-up-to rule is the best rule.)
* On the fee shop every seed again chose level 4, sd 0.0, but the regret is 983.3. The best rule is now order up to 6 when stock $\le 2$. It orders less often, so it pays the fee less often. This rule is not in the family.
* This is a bias, not noise. In 4c the regret stays at 983.3 with 29,700 and with 99,000 days. More days do not help.
* With very few episodes there is also noise: with 2,200 days (2 episodes per level) the mean regret is 1,004.2 and the worst is 1,192.5.

When it stops working: when the best rule is not "fill up to $S$" (a fee, a delivery delay, food that goes bad, many products). Then the regret has a floor, and the floor grows with the fee. In 4a: 54.3 at $K = 50$, 352.1 at $K = 100$, 983.3 at $K = 200$, 2,864.5 at $K = 400$.

**Value iteration.** Idea: the Bellman backup is a contraction with factor $\gamma$.
Every sweep makes the biggest distance between $V$ and the true $V^*$ at least $\gamma$ times smaller. So $V$ gets closer and closer to one fixed point, and the greedy rule of $V^*$ is the best rule. So I expected: the exact best rule, the same every time, no days, and a few hundred sweeps, because $\gamma = 0.95$ is close to 1.
* It needed 386 sweeps (25,476 backups) on the lecture shop and 24,882 backups on the fee shop. It took less than a second. Its regret is 0, because it is the reference.
* On the fee shop it found the "$(s, S)$" rule by itself. Nobody told it about this form.

When it stops working: (i) when we do not know $P$ and $R$, or they are wrong. Then it finds the best rule for the wrong shop, and its own output does not show the mistake. (ii) When the stock alone is not the full state (for example, with a delivery delay, stock on the road also matters). (iii) When the table is too big: one sweep costs $O(|S|^2|A|)$, and this grows fast with more products.

**Q-learning.** Idea: it learns the same fixed point from samples (stochastic approximation).
Every update is a noisy, sampled copy of the Bellman backup. It learns the best $Q$ while it still tries other orders (off-policy). Theory says it reaches the best $Q$ with probability 1 if every $(s, a)$ is tried again and again ($\varepsilon = 0.2$ gives this) and the step size follows $\sum \alpha = \infty$, $\sum \alpha^2 < \infty$. The given step size $\alpha_0/(1 + n/50)$ gets smaller like $1/n$, so it follows this rule. So I expected: no model needed and the best rule in the end, but only in the long run. After a limited number of days some pairs are rarely tried, and their $Q$ is not exact. When two orders have almost the same $Q$, the greedy choice can be wrong. So the result changes from seed to seed.
* Lecture shop: mean regret 39.2, sd 41.5. At least one seed found the best rule (max score 8,460.2 = the best score).
* Fee shop: mean regret 86.2, sd 108.2, worst 373.9.
* It beats the sweep on the fee shop because it can learn any rule, so there is no bias floor. It is noisier than the sweep because it must learn one $Q$-value for every legal (stock, order) pair, not only 11 level averages.
* In 4c the mean regret goes down from 641.8 (1,000 days) to 351.4, 204.6 and 46.2 (30,000 days), then it is 86.2 at 100,000 days. This is not always going down. But the difference between 30,000 and 100,000 days is smaller than the spread between seeds (sd 40.5 and 108.2). A noisy method that learns slowly should look like this.

When it stops working: when days are expensive (it needs tens of thousands), when the shop changes faster than it learns (then there is no fixed point), and with a constant step size (the README says the regret then grows with more days).

---

## 3. What was measured

The settings are at the top of this file. If you run the notebook from top to bottom with these seeds, you get the same scores. Only `sec/run` depends on the computer.

**Lecture shop ($K = 0$), Part 3.** Best score 8,460.2.

| route | runs | score mean | sd | min | max | regret mean | days | backups | sec/run |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| order-up-to sweep | 10 | 8,460.2 | 0.0 | 8,460.2 | 8,460.2 | 0.0 | 33,000 | 0 | 0.24 |
| value iteration | 1 | 8,460.2 | – | – | – | 0.0 | 0 | 25,476 | 0.00 |
| Q-learning | 10 | 8,421.0 | 41.5 | 8,341.5 | 8,460.2 | 39.2 | 100,000 | 100,000 | 1.42 |

**Fee shop ($K = 200$), Part 4b.** Best score 6,065.5. Value iteration's rule: order up to 6 when stock $\le 2$.

| route | runs | score mean | sd | min | max | regret mean | days | backups | sec/run |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| order-up-to sweep | 10 | 5,082.2 | 0.0 | 5,082.2 | 5,082.2 | 983.3 | 33,000 | 0 | 0.30 |
| value iteration | 1 | 6,065.5 | – | – | – | 0.0 | 0 | 24,882 | 0.01 |
| Q-learning | 10 | 5,979.3 | 108.2 | 5,691.6 | 6,044.3 | 86.2 | 100,000 | 100,000 | 1.51 |

**Same number of days, fee shop, Part 4c (regret in tenge, ten seeds):**

| days | Q-learning mean | sd | max | sweep days used | sweep mean | sweep max |
|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | 641.8 | 355.3 | 1,424.8 | 2,200 | 1,004.2 | 1,192.5 |
| 3,000 | 351.4 | 221.3 | 747.6 | 2,200 | 1,004.2 | 1,192.5 |
| 10,000 | 204.6 | 203.2 | 687.3 | 9,900 | 1,004.2 | 1,192.5 |
| 30,000 | 46.2 | 40.5 | 135.5 | 29,700 | 983.3 | 983.3 |
| 100,000 | 86.2 | 108.2 | 373.9 | 99,000 | 983.3 | 983.3 |

Q-learning's mean regret is smaller than the sweep's for every number of days. But at 1,000 days its worst run (1,424.8) is worse than the sweep's worst run (1,192.5), and the sweep even had 2,200 days.

**Why $K = 200$?** In 4a the best order-up-to rule loses 0.0 at $K = 0$ and only 54.3 at $K = 50$. That is too small to see a clear difference between the routes. At $K = 200$ it loses 983.3. Also, 200 tenge is a natural fee: it is the same as the profit on one unit (500 $-$ 300). So a delivery of one or two units almost does not pay. The fee also changes the form of the best rule (from "order up to 4 when stock $\le 3$" to "order up to 6 when stock $\le 2$"). This is a good test for a route that only knows one form of rule. Bigger fees (300, 400) make the sweep look even worse, but the result is then too easy and less interesting.

**Why regret and not score?** The score depends on the shop (best scores 8,460.2 and 6,065.5), so we cannot compare scores between shops. Regret compares every route with the same thing: the exact best score for that shop. Regret also still makes sense when scores go below zero with a big fee.

**Why the same seeds?** A seed fixes the demand and the random choices. If both random routes get the same ten seeds, a difference between them does not come from one route having luckier days. The spread over ten seeds shows how much we can trust one single run.

---

## 4. The choice, and what would reverse it

**My choice:** value iteration, for a shop manager who knows the model of the shop. This manager knows the prices and costs (they are on the bills) and can estimate the demand from old sales. For this manager one day of experience is one real day of the shop. For this manager value iteration wins in all ways:
* **Accuracy.** Regret 0 on the fee shop. The sweep has 983.3. Q-learning has 86.2 (sd 108.2, worst seed 373.9) after 100,000 days. On the lecture shop it is equal to the sweep (both 0.0) and better than Q-learning (39.2).
* **Cost.** 0 days and 25,476 (lecture shop) or 24,882 (fee shop) backups, less than a second. The sweep needs 33,000 days and Q-learning 100,000 days. The README says 100,000 days of a real shop are about 274 years. Even 30,000 days, where Q-learning was best here (46.2), are more than 80 years.
* **Idea.** It is the only route where a good result does not depend on luck or on a family of rules. The contraction gives the best rule of the given model. It also finds the "$(s, S)$" form by itself when there is a fee.

**When I would choose something else:**
1. There is no table, but there is a cheap and good simulator (for example, the shop is too complex to write as a table): choose Q-learning. It was better than the sweep for every number of days on the fee shop. With 30,000 days or more its mean regret was 46.2–86.2.
2. There is no delivery fee (or only a small one), and the manager wants a simple rule for workers: the order-up-to sweep is enough. Regret 0.0 on the lecture shop and only 54.3 at $K = 50$ (from 4a).
3. "Fill the shelf up to 4" is easy to explain and to check. But do not use it with a big fee (983.3 at $K = 200$).
4. Only real days, no model, no simulator and little time (a few hundred days): no learning route is good. After 1,000 days Q-learning's mean regret is still 641.8 and its worst run is 1,424.8. This manager should first write down demand for some weeks and then run value iteration on that estimate.
5. Demand changes over time: a rule from last year's demand is the best rule for the wrong shop. Then we need a method that keeps learning (Q-learning with a step size that does not go to zero), or we must estimate the model again and again.
6. The table is too big (many products, delivery delays): one sweep of value iteration becomes too expensive, and we need approximate methods. This lab does not test this.

---

## 5. What this comparison cannot settle

* **Only one kind of shop, only one change.** One demand distribution, one shelf size, one $\gamma = 0.95$. The full comparison of all three routes was run at only two fees (0 and 200). 4a shows other fees, but only for the sweep against the best score, not for Q-learning.
* **Only ten seeds.** Some differences are smaller than the spread:
  * Q-learning at 30,000 vs 100,000 days (46.2 vs 86.2, sd 40.5 and 108.2): we cannot say which is better.
  * Q-learning on the lecture shop: regret 39.2 with sd 41.5. It is usually close to the best, but we cannot say how close.
  * At 1,000 days Q-learning has a better mean (641.8 vs 1,004.2) but a worse worst case (1,424.8 vs 1,192.5) and sd 355.3. So one manager's single run could easily be worse than the sweep.
  * The big differences are safe: the sweep's 983.3 vs Q-learning's 86.2 at 100,000 days, and value iteration vs both. They are many standard deviations wide.
* **I did not change the learning settings.** I used $\alpha_0 = 0.5$, half-life 50, $\varepsilon = 0.2$. Other settings could make Q-learning better or worse (the README shows that a constant step size is much worse). I changed the number of sweep episodes only in 4c.
* **The model is taken as true.** Every regret is measured against value iteration on the same table that makes the shop. So this comparison cannot show what happens when the model is wrong. This is the weak point of my chosen route. My choice depends on the assumption that demand estimated from old sales is close enough. I did not measure this.
* **Time was measured on one computer, one run each.** It only shows the size.

**What I would run next:**
(1) value iteration on a demand distribution estimated from $N$ simulated days ($N = 100, 365, 1,000$), scored on the true shop. This would show if my choice is right for a manager without a known model.
(2) 50 or more seeds, to get confidence intervals for the Q-learning differences.
(3) the full comparison of all three routes at $K = 50$, $100$, and $400$.
(4) a small grid over $\varepsilon$ and the half-life.

Because of these limits, my answer in section 4 is: value iteration is the best route if the model is right. How big its advantage is for a manager who must first estimate the model is not measured here.

---

## 6. AI-use declaration

I wrote `DECOMPOSITION.md` based on the README and templates and committed it before modifying any notebook cells.

I implemented the three notebook functions (`bellman_backup`, `epsilon_greedy`, and `q_update`), selected the order fee $K = 200$ after reviewing the table in Part 4a, and ran the notebook from top to bottom so that all outputs and `results.json` come directly from this run. I also wrote `JUSTIFICATION.md`, taking every figure directly from the notebook output and verifying it against `results.json`.

The instructor's harness, shop environment, and verification checks were left untouched, and all reported numbers come straight from the code execution. I take full responsibility for the code and the text, and I can explain all the underlying concepts used in this work: Monte Carlo averaging over a small family of rules, the $\gamma$-contraction property of the Bellman backup, step-size conditions for Q-learning convergence, and why an $(s, S)$ policy is optimal when there is a fixed fee per order.