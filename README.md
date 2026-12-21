# Lo que arde — containing a wildfire on a graph

Entry for the **Mathematical Modelling Contest 2026**, Universidad Complutense de Madrid.

A forest is a graph. Fire spreads along arcs, firefighters cut edges, and the question is always
the same: **where do you cut, and when, to save the most?** The five challenges change what the
firefighters know and when they must decide, and each change forces a different method —
from an exact closed-form formula, through integer programming with constraint generation, to a
Stackelberg game against an intelligent arsonist.

Everything below is reproducible: fixed seeds, exact optima certified where we claim them, and
every claim validated by a second, independent method.

\---

## The common model

The forest is a directed, symmetric graph on `n = 20` zones with `37 ≤ m ≤ 42` edges.

* Fire travels along **arcs** `(i,j)`; firefighters cut **edges** `{i,j}`, so one cut blocks both
directions. Cuts are permanent.
* `p\_ij` — probability that fire crosses from a burning `i` to an unburned `j`; in general
`p\_ij ≠ p\_ji`.
* At each stage, every zone that caught fire in the previous stage tries **once** to ignite each
unburned neighbour, independently: the **independent cascade** model.

**The lemma everything rests on** (Kempe, Kleinberg and Tardos, 2003): the cascade has the same
distribution as reachability within distance `t` in a random graph where each arc survives with
probability `p\_ij`. Each arc is tried at most once, so its coin may as well be tossed in advance.

Two consequences we use throughout: burning within `s` stages means *being within distance `s`
of the origin*, and **inside a fixed scenario the fire is deterministic**, so the same model can
be reused with and without randomness.

\---

## Challenge 1 — Prevention: `k = 4` cuts chosen in advance

The fire starts in a random zone and the cuts are chosen before knowing where. Minimise the
expected number of zones burned in `s = 2` stages.

**An exact formula, with no simulation.** For `s = 2`, zone `j` can only burn through the direct
arc `l → j` or a two-step path `l → i → j`. These paths use **disjoint** arc sets, so the events
"this path is alive" are independent and

```latex
P\_l\\!\\left(j \\notin Q\_2^C\\right) = \\prod\_c (1 - a\_c),
\\qquad
F(C) = \\sum\_{l} \\pi\_l \\left\[\\, 1 + \\sum\_{j \\neq l} \\left(1 - P\_l(j \\notin Q\_2^C)\\right) \\right]
```

We compute the probability of **surviving** rather than burning on purpose: burning is a union of
events and would need inclusion–exclusion, while surviving is an intersection of independent
events, that is, a product.

Because evaluation is exact and cheap, we enumerate all `C(m,4)` combinations — 66,045 to 111,930
— and take the best. The result is the **exact optimum, certified**, not a heuristic.

**Validation.** We also simulated the process literally, stage by stage from the problem
statement, using neither the lemma nor the formula, with 200,000 replications. Across the six
graphs the simulated and exact values differ by at most 0.01.

|Graph|`F(∅)`|`F(C\*)`|Saved|Edges cut|
|-|-|-|-|-|
|graph\_003|5.9016|4.6682|1.2334|{6,13} {10,13} {10,16} {11,19}|
|graph\_004|6.4087|5.1841|1.2247|{4,6} {7,15} {9,15} {12,18}|
|graph\_005|6.4149|5.0746|1.3403|{3,7} {6,12} {8,17} {16,19}|
|graph\_007|7.0477|5.7701|1.2777|{1,15} {6,18} {9,19} {18,19}|
|graph\_008|6.4841|5.1762|1.3079|{0,12} {3,16} {8,12} {9,16}|
|graph\_010|6.8306|5.3905|1.4401|{3,15} {6,16} {6,17} {16,17}|
|**Mean**|**6.5146**|**5.2106**|**1.3040**||

**Beyond `s = 2`.** For `s ≥ 3` two paths can share arcs, independence fails, and computing the
exact probability becomes the **network reliability** problem, which is #P-hard. We switch to
sample average approximation: scenarios fix all the randomness, and a MILP minimises the scenario
mean. The estimator is unbiased and converges almost surely; since the chosen `C` depends on the
sample, we add a finiteness argument and then re-evaluate the winner on a fresh sample.

With `s = 2` and `R₀ = 150` the MILP recovers the exact optimum on all six graphs in 6–21 s.
With `s = 3` on graph\_007, it cuts expected burned zones from **10.80 to 8.08**.

\---

## Challenge 2 — Deterministic fire, `k = 2` cuts per stage

Now `p\_ij = 1`, the fire starts at `q = 1`, and firefighters cut two edges every stage. This is
where the main machinery of the project appears.

**The path formulation.** A zone burns if and only if some path to it stays open — no edge cut
before the fire crosses it. Our first attempt counted paths rather than zones, only credited a
cut made at the exact moment of crossing, and was non-linear. Each defect points at its fix:

|Variable|Meaning|
|-|-|
|`c\_{e,t} ∈ {0,1}`|edge `e` is cut by the end of stage `t` — **cumulative**, so cuts made ahead of the fire count|
|`b\_j ∈ \[0,1]`|zone `j` burns — never needs to be declared integer; minimisation drives it to 0 or 1|

```latex
\\min \\sum\_j b\_j
\\qquad \\text{s.t.} \\qquad
b\_j + \\sum\_{s=1}^{L} c\_{e\_s,\\,s-1} \\;\\ge\\; 1
\\quad\\text{for every simple path } P = (q, v\_1, \\dots, v\_L = j)
```

Replacing the product by a sum is what makes it linear: if the path is open every `c` is 0 and
the constraint forces `b\_j = 1`; if any edge is cut in time the sum is already ≥ 1 and the
constraint asks for nothing.

**Constraint generation.** There is one constraint per simple path — **439,635** of them from
zone 1 in graph\_007 — but almost none ever binds. So we add only the ones the current solution
violates, and finding them is immediate: propagate the fire deterministically under the proposed
cuts and look at which zones burn that the model believed saved. The path the fire actually took
*is* the violated constraint.

This terminates and is provably optimal: every added constraint was violated, so it was new, and
the set of paths is finite; if propagation finds nothing, the solution satisfies all constraints;
and then the bounds close. We use the **deterministic fire propagation as the separator** — that
combination is the specific contribution here; row generation itself is standard.

**graph\_007 solved exactly.** 10 zones burn, 10 are saved, optimality certified (lower bound =
upper bound = 10) in **13.4 s, 15 iterations, 188 of the 439,635 paths**.

|Stage|Cuts|Burning|
|-|-|-|
|0|{1,19} {12,15}|1 (start)|
|1|{0,14} {4,15}|10, 14, 15, 17|
|2|{12,19} {18,19}|2, 19|
|3|{8,9} {9,18}|9|
|4|{8,11}|11, 16|
|5|—|fire stops|

**Scalability, honestly.** The problem contains the **firefighter problem**, NP-hard even on trees
of maximum degree 3. On sparse graphs the exact method proves optimality with hundreds of zones
in seconds; on denser 200-zone graphs it does not finish, and returns a guaranteed interval
instead of nothing.

**Rolling horizon.** The scalable alternative replans each stage from the real state and applies
only the first stage's cuts. It saves **14.0 zones on average and matches the certified optimum on
all six graphs**, reporting that every stage was solved to optimality. In graph\_007 it rebuilds
the exact plan, delayed cuts included. Two independent methods, same answer.

\---

## Challenge 3 — Stochastic fire, `k = 1` cut per stage

Same as Challenge 2 but the fire spreads with probabilities again, and the strategy must decide
stage by stage as the fire evolves.

**The rule that makes a strategy legitimate**: it may use only what is observable — which zones
have burned, where the front is, which edges are cut. Planning with the real coins already tossed
would let the firefighters see the future and inflates the result; planning as if every
`p\_ij = 1` is legitimate but wastes the data, since these graphs contain edges at 0.046 and at
0.992. We therefore generate our **own imagined scenarios**, independent of the real fire, with a
separate random generator — so changing how the firefighters decide never changes the fires they
face, and comparisons stay fair.

The method is Challenge 2's rolling horizon and path model, with Challenge 1's scenarios: at each
stage, draw `R` futures, and choose the cut minimising the mean burned zones across them. The
mean, not the most likely scenario — an edge crossed 45% of the time leading to 10 zones beats
one crossed 90% of the time leading to 3.

`R = 10` and `S = 200` are justified empirically, not assumed: `R = 1 → 10` changes the result
substantially, `10 → 30` does not and costs half as much again; the 95% half-width falls as
`1/√S`, reaching ±0.55 zones at `S = 200`.

|Graph|Zones saved|95% CI|Time|
|-|-|-|-|
|graph\_003|10.220|±0.928|10 s|
|graph\_004|6.485|±0.579|66 s|
|graph\_005|10.015|±0.829|95 s|
|graph\_007|6.890|±0.577|368 s|
|graph\_008|7.675|±0.685|62 s|
|graph\_010|12.895|±0.743|84 s|
|**Mean**|**9.030**||685 s|

A decision depends only on the state `(burned, front, cut)`, and many fires pass through the same
states — stage 0 is identical in all 200 simulations. Memoising decisions cuts graph\_007 from
\~21 s per fire to \~2 s without changing the strategy at all.

\---

## Challenge 4 — An intelligent arsonist

An arsonist picks the starting zone knowing how the firefighters will react. This is a
**Stackelberg game with the attacker as leader**:

```latex
q^\* = \\arg\\max\_{q \\in N} \\; \\mathbb{E}\\left\[\\, \\left| Q\_T(q, \\hat{\\sigma}) \\right| \\,\\right]
```

The defender is Challenge 3's strategy, line for line — we verified it by comparing the syntax
trees of both files. It never sees the future and it is not retuned per starting zone, which is
what makes comparing zones legitimate.

**Why three phases.** Estimating all 20 zones with the expensive method is not viable, and
estimating and then taking the maximum biases the answer upward: the winner is whichever zone is
truly worst *or* got lucky. So we separate **ranking** from **measuring** — screen all 20 cheaply
without firefighters, evaluate 5 candidates with 20 fires each to order them, then confirm the 2
finalists with 200 fresh fires. All zones face the same fires (common random numbers), so
differences are estimated with far less variance.

|Graph|Zone chosen|Expected damage|Damage with no firefighters|
|-|-|-|-|
|graph\_003|10|11.375 ±0.635|17.24|
|graph\_004|6|9.815 ±0.591|16.32|
|graph\_005|6|12.900 ±0.497|18.06|
|graph\_007|4|13.855 ±0.584|18.88|
|graph\_008|0|12.075 ±0.518|17.44|
|graph\_010|9|10.205 ±0.682|18.53|

**The result that gives the challenge its point: being intelligent changes the answer.** In three
of the six graphs the best zone to light is *not* the one that burns most when nobody intervenes.
In graph\_004 it is the **last** of the five candidates: without firefighters the five sit within
three tenths of each other, but against a defender they range from 6.40 to 10.75 burned zones.
What separates them is not how much forest they can reach — it is **how hard they are to contain
with one cut per stage**. An arsonist who simply lit the most connected zone would choose wrong
half the time.

The confirmation phase earns its keep too: in graph\_004 phase 1 ranked zone 1 above zone 6, and
200 fresh fires reversed it.

The firefighters' answer is delivered as a **strategy tabulated by state**, not a fixed sequence
of cuts — stage 0 is always the same, but by stage 2 almost every fire follows its own path and
no single sequence exists.

**What is not proven.** `σ̂` is our approximate strategy, not the game's optimal response, so what
we compute is the worst zone *against this defender*, not the value of the game. In graph\_005 and
graph\_010 the two finalists' confidence intervals overlap almost entirely, so there we cannot
separate them.

\---

## Challenge 5 — Towards reality

A discussion of what the model leaves out and what each challenge would need: **seasonality**
(probabilities that depend on time), **firebreaks that work less than perfectly**, and **repeated
ignition attempts** on the same zone.

\---

## Files

|File|Contents|
|-|-|
|`reto1.py`|Challenge 1, written with explicit loops, step by step: the closed formula and exhaustive search.|
|`reto1\_rapido.py`|Fast version: bitmask-vectorised exhaustive search, greedy + local search, Monte Carlo validation, SAA + MILP.|
|`demo\_s3.py`|Scenario MILP for `s = 3` on graph\_007.|
|`reto2\_exacto.py`|Exact path model with constraint generation; certified optima.|
|`reto2\_aproximado.py`|Rolling horizon for the deterministic fire.|
|`reto3.py`|Rolling horizon with scenarios, SAA, and decision memoisation.|
|`reto4.py`|Three-phase arsonist search against the Challenge 3 defender.|

## Running it

```bash
pip install -r requirements.txt
python reto1\_rapido.py
```

Python 3.10+, `numpy`, `scipy` ≥ 1.9. The integer programs are solved with
[HiGHS](https://highs.dev/) through `scipy.optimize.milp`. Seeds are fixed (20261003 for
Challenge 1, 20261004 for Challenge 3, 20261005 for Challenge 4), so the figures above reproduce
exactly.

**A warning about time.** Challenge 3 solves a MILP at every stage of every simulated fire: the
six graphs together take about fifteen minutes, and graph\_007 alone more than six. Challenge 4
takes longer still. Launch it and leave it running.

Graph files go in a `data/` folder beside the programs, or directly beside them.

## Data

The benchmark graphs and the starting-probability file were supplied by the contest organisers
and are not redistributed here. The programs read plain text: one file per graph listing arcs
with their probabilities, and `inicio.txt` with the starting probabilities.

## Authors

Iván María Altelarrea, Marcos Palacios Martínes y Rodrigo Ortega Martínez — a three-person team entered on our own
initiative. The model and the code were built jointly.

## References

1. D. Kempe, J. Kleinberg, É. Tardos. *Maximizing the spread of influence through a social network.* Proc. KDD, 2003.
2. A. Kleywegt, A. Shapiro, T. Homem-de-Mello. *The sample average approximation method for stochastic discrete optimization.* SIAM J. Optim. 12(2), 2002.
3. L. Valiant. *The complexity of enumeration and reliability problems.* SIAM J. Comput. 8(3), 1979.
4. J. S. Provan, M. O. Ball. *The complexity of counting cuts and of computing the probability that a graph is connected.* SIAM J. Comput. 12(4), 1983.
5. Q. Huangfu, J. A. J. Hall. *Parallelizing the dual revised simplex method.* Math. Program. Comput. 10, 2018. (HiGHS.)

