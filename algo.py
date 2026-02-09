from typing import Dict, List, Tuple, Callable, Iterable, Union
import heapq
from itertools import count

from rulebook import Rulebook
from vector_helpers import (
    PathRep, RealizationPair,
    vector_add, vector_comp_min, zero_vector,
    tr_vector, sh_vector, x_eps_dominates_y_vector,
    x_eps_dominates_y_vector_tr, x_eps_dominates_y_vector_sh,
    epsilon_bounded, 
    make_lex_keyer, insert_pair, merge_pairs,
    build_group_index_order
)

Number = Union[int, float]
State = int
Edge = Tuple[State, List[Number]]       # (to_state, edge_cost_vector)
Graph = Dict[State, List[Edge]]         # successors adjacency
Heuristic = Callable[[State], List[Number]]  # h(s) vector, len == |rules|


# -- helper functions -- 

# Function to return idxs of top priority rule(s)
def top_layer_rules_idx(rb: Rulebook) -> List[int]: 
    r_to_idx = {r: i for i, r in enumerate(rb.rules)}
    if not rb.layers: 
        return []
    else: 
        # use only the first (top-priority) layer, not the whole rb.layers
        return [r_to_idx[rule] for rule in rb.layers[0]]

# True if any eps in the eps vector is > 0   
def eps_top_positive(rb: Rulebook, eps: Union[float, List[Number]]) -> bool:
    tl = top_layer_rules_idx(rb)
    if isinstance(eps, (int, float)):
        return float(eps) > 0.0
    return any(float(eps[i]) > 0.0 for i in tl)

# Returns the list of top component 
def f1_tuple(f_vec: List[Number], rb: Rulebook) -> Tuple[float, ...]:
    tl = top_layer_rules_idx(rb)
    return tuple(float(f_vec[i]) for i in tl)

def strictly_dominates(rb, a_f, b_f, eps=0.0, tol=0.0) -> bool:
    return rb.x_eps_dominates_y(a_f, b_f, eps, tol) and not rb.x_eps_dominates_y(b_f, a_f, eps, tol)

def maintain_solutions(rb, solutions, new_pair, eps=0.0, tol=0.0):
    f_new = new_pair.rep.f()

    # 1) If any existing solution strictly dominates the new one → drop new
    for s in solutions:
        if strictly_dominates(rb, s.rep.f(), f_new, eps, tol):
            return solutions

    # 2) Remove any existing solution that the new one strictly dominates
    pruned = [s for s in solutions if not strictly_dominates(rb, f_new, s.rep.f(), eps, tol)]

    # 3) Add the new one
    pruned.append(new_pair)

    # (optional) dedupe identical f-vectors if you sometimes get duplicates
    # seen, out = set(), []
    # for s in pruned:
    #     key = tuple(round(x, 12) for x in s.rep.f())
    #     if key not in seen:
    #         seen.add(key); out.append(s)
    # return out

    return pruned

# ----- Algorithm 2 -> is_dominated ------
def is_dominated(
    rp: RealizationPair,
    solutions: List[RealizationPair],
    G_cl_T: Dict[State, List[List[float]]],   # state -> list of truncated f-vectors
    last_f1: Dict[State, Tuple[float, ...]],  # state -> last popped top-layer f tuple
    rb: Rulebook,
    eps: Union[float, List[Number]],
    tol: float = 0.0,
) -> bool:
    
    f_cur = rp.rep.f()
    s = rp.rep.state
    f1 = f1_tuple(f_cur, rb)
    prev = last_f1.get(s, None)
    moved_bucket = (prev is not None) and (f1 > prev)

    # --- solutions-based pruning (merge on success)
    if moved_bucket:
        sh_cur = sh_vector(rb, f_cur)
        for sol in list(solutions):
            sh_sol = sh_vector(rb, sol.rep.f())
            if x_eps_dominates_y_vector_sh(rb, sh_sol, sh_cur, eps=eps, tol=tol):
                candidate = RealizationPair(
                    apex=vector_comp_min(rp.apex, sol.apex),
                    rep=sol.rep
                )
                if epsilon_bounded(rb, eps, candidate):
                    # safe to absorb+prune
                    solutions.remove(sol)
                    insert_pair(rb, eps, candidate, solutions)
                    return True
            # else: cannot absorb; keep both (no prune)
    else:
        # Tr: drop only top layer; also allow trivial prune if ε_top > 0
        if eps_top_positive(rb, eps):
            if solutions:
                best = min(solutions, key=lambda p: tuple(p.rep.f()))
                candidate = RealizationPair(
                    apex=vector_comp_min(rp.apex, best.apex),
                    rep=best.rep
                )
                if epsilon_bounded(rb, eps, candidate):
                    solutions[solutions.index(best)] = candidate
                    return True
        tr_cur = tr_vector(rb, f_cur)
        for sol in list(solutions):
            tr_sol = tr_vector(rb, sol.rep.f())
            if x_eps_dominates_y_vector_tr(rb, tr_sol, tr_cur, eps=eps, tol=tol):
                candidate = RealizationPair(
                    apex=vector_comp_min(rp.apex, sol.apex),
                    rep=sol.rep
                )
                if epsilon_bounded(rb, eps, candidate):
                    solutions.remove(sol)
                    insert_pair(rb, eps, candidate, solutions)
                    return True

    # --- closed-set pruning (exact on Tr)
    # Same bucket: prune on non-strict (≤) dominance.
    # Moved bucket: prune only if strictly better (≤ and not ≥) to avoid hiding top-layer improvements.
    tr_cur = tr_vector(rb, f_cur)

    if not moved_bucket:
        for w in G_cl_T.get(s, []):
            if x_eps_dominates_y_vector_tr(rb, w, tr_cur, eps=0.0, tol=tol):
                return True
    else:
        for w in G_cl_T.get(s, []):
            if (
                x_eps_dominates_y_vector_tr(rb, w, tr_cur, eps=0.0, tol=tol)
                and not x_eps_dominates_y_vector_tr(rb, tr_cur, w, eps=0.0, tol=tol)
            ):
                return True
    return False


# ----- Algorithm 1 ----- 

# A*pex with Rulebooks.
#     - OPEN keyed lexicographically by rule-group order over f = g + h.
#     - solutions: list of RealizationPairs kept ε-bounded via insert/merge.
#     - G_cl_T[state]: truncated closed vectors for exact pruning.
#     - last_f1[state]: enforces non-decreasing top-layer f for bucketing logic.
#     Returns representative paths of the final ε-Pareto frontier.
def Apex_w_rulebooks(
    G: Graph,
    s_start: State,
    is_goal: Callable[[State], bool],
    heuristic: Heuristic,
    rb: Rulebook,
    eps: Union[float, List[Number]] = 0.0,
    tol: float = 0.0,
    max_expansions: int = 10_000,
) -> List[PathRep]:
    
    n_rules = len(rb.rules)
    assert n_rules > 0, "Rulebook must contain at least one rule"

    keyer = make_lex_keyer(rb)
    solutions: List[RealizationPair] = []
    G_cl_T: Dict[State, List[List[float]]] = {}
    last_f1: Dict[State, Tuple[float, ...]] = {}

    # init
    g0 = zero_vector(n_rules)
    h0 = heuristic(s_start)
    assert len(h0) == n_rules, "heuristic length must match |rules|"
    rep0 = PathRep(state=s_start, g=g0, h=h0)
    rp0 = RealizationPair(apex=rep0.f(), rep=rep0)  # apex starts as f
    OPEN: List[Tuple[Tuple[float, ...], RealizationPair]] = []
    tiebreaker = count()
    heapq.heappush(OPEN, (keyer(rep0.f()), next(tiebreaker), rp0))

    expansions = 0

    while OPEN:
        key, _, rp = heapq.heappop(OPEN)
        s = rp.rep.state
        fvec = rp.rep.f()

        # compute current top-layer tuple, but DO NOT update last_f1 yet
        f1 = f1_tuple(fvec, rb)
        prev_f1 = last_f1.get(s, None)

        # dominance pruning (uses previous bucket information)
        if is_dominated(rp, solutions, G_cl_T, last_f1, rb, eps, tol=tol):
            continue

        # record current bucket AFTER pruning decisions
        if (prev_f1 is None) or (f1 >= prev_f1):
            last_f1[s] = f1

        # now safe to record this state's truncated f in closed
        G_cl_T.setdefault(s, []).append(tr_vector(rb, fvec))

        # goal?
        if is_goal(s):
            solutions = maintain_solutions(rb, solutions, rp, eps, tol)
            continue

        # expand
        for (s2, cost_vec) in G.get(s, []):
            assert len(cost_vec) == n_rules, "edge cost length must match |rules|"
            g2 = vector_add(rp.rep.g, cost_vec)
            h2 = heuristic(s2)
            assert len(h2) == n_rules, "heuristic length must match |rules|"
            rep2 = PathRep(state=s2, g=g2, h=h2)
            f2 = rep2.f()
            apex2 = vector_comp_min(rp.apex, f2)
            rp2 = RealizationPair(apex=apex2, rep=rep2)
            heapq.heappush(OPEN, (keyer(f2), next(tiebreaker), rp2))

        expansions += 1
        if expansions >= max_expansions:
            break

    return [sol.rep for sol in solutions]
