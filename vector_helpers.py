# Helper functions to deal with inputs as vectors. 

from dataclasses import dataclass
from typing import List, Tuple, Callable, Iterable, Dict, Set, Union
from collections import deque
from rulebook import Rulebook

Number = Union[int, float]

# Vector Adding 
def vector_add(x: List[Number], y: List[Number]) -> List[float]: 
    if len(x) != len(y): 
        raise ValueError("vector_add: length mismatch")
    else: 
        return [float(a) + float(b) for a,b in zip(x, y)]
    
# Vector Subtracting 
def vector_subtract(x: List[Number], y: List[Number]) -> List[float]: 
    if len(x) != len(y): 
        raise ValueError("vector_subtract: length mismatch")
    else: 
        return [float(a) - float(b) for a,b in zip(x, y)]
    
# Vector Min by component 
def vector_comp_min(x: List[Number], y: List[Number]) -> List[float]: 
    if len(x) != len(y): 
        raise ValueError("vector_comp_min: length mismatch")
    else: 
        return [float(min(a,b)) for a,b in zip(x, y)]
    
# All zeros vector 
def zero_vector(k: int) -> List[float]: 
    return [0.0] * k


# Map rules to its index (wrt ordering)
def rule_idx_map(rb: Rulebook) -> Dict[object, int]: 
    return {r : i for i, r in enumerate(rb.rules)}

# Vector version of epsilon dominate 
def x_eps_dominates_y_vector(
    rb: Rulebook,
    x: List[Number],
    y: List[Number],
    eps: Union[float, List[float]] = 0.0,
    tol: float = 0.0
) -> bool: 
    r_to_idx = rule_idx_map(rb)

    if isinstance(eps, (int, float)):
        def e_get(_i: int) -> float: 
            return float(eps)
    else:
        e_list = [float(e) for e in eps]
        def e_get(i: int) -> float:
            return e_list[i]

    for layer in rb.layers: 
        worse = False 
        better = False 
        for rule in layer: 
            # collect the indices in this layer once (we’ll also use them for the zero-tie)
            idxs = [r_to_idx[rule] for rule in layer]
            for idx in idxs:
                curr_x = float(x[idx])
                curr_y = float(y[idx]) 
                e = e_get(idx)
                if curr_x > (1.0 + e)*curr_y + tol: 
                    worse = True 
                    # don’t break yet; we’ll inspect the whole group to see if zero wins
                elif curr_x < (1.0 + e)*curr_y - tol: 
                    better = True 

        if worse and better:
            # if x has any exact-zero in this group while y is positive there → favor x (BETTER)
            if any((float(x[i]) <= tol) and (float(y[i]) > tol) for i in idxs):
                return True
            # if y has any exact-zero in this group while x is positive there → x is WORSE
            if any((float(y[i]) <= tol) and (float(x[i]) > tol) for i in idxs):
                return False
            # otherwise fall back to original behavior (treat as WORSE)
            return False
        
        if worse: 
            return False 
        elif better: 
            return True 
    
    return True # inconclusive -> return true by technicality 

# returns all decendants of rules in seed 
def decendants_of_rule(rb: Rulebook, seed: Iterable[object]) -> Set[object]: 
    seen: Set[object] = set() 
    dq = deque(seed) 

    while len(dq) > 0: 
        u = dq.popleft()
        for v in rb.succ.get(u, ()):
            if v not in seen:
                seen.add(v)
                dq.append(v)
    return seen

# Truncate vector func
def tr_vector(rb: Rulebook, v: List[Number]) -> List[float]: 
    if not rb.layers:
        return [float(x) for x in v]
    r_to_idx = rule_idx_map(rb)
    drop = {r_to_idx[r] for r in (rb.layers[0] if rb.layers else [])}
    return [float(v[i]) for i in range(len(v)) if i not in drop]

# Shorten vector - drop top layer and all decendants 
def sh_vector(rb: Rulebook, v: List[Number]) -> List[float]: 
    if not rb.layers: 
        return [float(x) for x in v]
    else: 
        r_to_idx = rule_idx_map(rb)
        top = rb.layers[0]
        drop_rules = set(top) | decendants_of_rule(rb, top)
        drop_idx = {r_to_idx[r] for r in drop_rules}
        return [float(v[i]) for i in range(len(v)) if i not in drop_idx]


# ---- Path Representation Class ------
@dataclass
class PathRep: 
    state: int
    g: List[float]
    h: List[float]

    def f(self) -> List[float]: 
        return vector_add(self.g,self.h)

# ---- Realization Pair Class -----
@dataclass
class RealizationPair: 
    apex: List[float]  # component wise frontier
    rep: PathRep


# Return a list of indexes that correspond to the preorder on rules
def build_group_index_order(rb: Rulebook) -> List[int]:
    idx = rule_idx_map(rb)
    order: List[int] = []
    for layer in rb.layers:
        for r in layer:
            order.append(idx[r])
    return order

# Helps to ensure OPEN pq stores in lexicographic order 
def make_lex_keyer(rb: Rulebook) -> Callable[[List[float]], Tuple]:
    order = build_group_index_order(rb)
    def key(f_vec: List[float]) -> Tuple:
        return tuple(float(f_vec[i]) for i in order)
    
    return key


# merging two realization pairs 
def merge_pairs(a: RealizationPair, b: RealizationPair) -> RealizationPair: 
    # apex is component wise min 
    fa = a.rep.f()
    fb = b.rep.f()
    if tuple(fa) <= tuple(fb): 
        rep = a.rep
    else: 
        rep = b.rep 
    
    new_apex = vector_comp_min(a.apex, b.apex)

    return RealizationPair(new_apex, rep)


# determine if a path e-dominates it's own apex 
def epsilon_bounded(rb: Rulebook, eps: Union[float, List[float]], rp: RealizationPair) -> bool:
    return x_eps_dominates_y_vector(rb, rp.rep.f(), rp.apex, eps=eps)

# insert a pair into the OPEN pq 
def insert_pair(rb: Rulebook, eps: Union[float, List[float]], pair: RealizationPair, lst: List[RealizationPair]) -> None:
    for i, y in enumerate(lst):
        merged = merge_pairs(pair, y)
        if epsilon_bounded(rb, eps, merged):
            lst[i] = merged
            return None 
    lst.append(pair)


# --- internal helpers: layer projections for Tr / Sh ---

def _tr_projection(rb: Rulebook):
    """Return (keep_old_idx, layers_as_pos, pos_to_old_idx) for Tr (drop top layer)."""
    idx = rule_idx_map(rb)
    if not rb.layers:
        return [], [], {}
    drop = {idx[r] for r in rb.layers[0]}
    keep_old_idx = [i for i in range(len(rb.rules)) if i not in drop]
    old_to_pos = {old: pos for pos, old in enumerate(keep_old_idx)}
    layers_as_pos: List[List[int]] = []
    for layer in rb.layers[1:]:
        pos_layer = []
        for r in layer:
            old = idx[r]
            if old in old_to_pos:
                pos_layer.append(old_to_pos[old])
        if pos_layer:
            layers_as_pos.append(pos_layer)
    return keep_old_idx, layers_as_pos, old_to_pos

def _sh_projection(rb: Rulebook):
    """Return (keep_old_idx, layers_as_pos, pos_to_old_idx) for Sh (drop top + descendants)."""
    idx = rule_idx_map(rb)
    if not rb.layers:
        return [], [], {}
    top = rb.layers[0]
    drop_rules = set(top) | decendants_of_rule(rb, top)
    drop_idx = {idx[r] for r in drop_rules}
    keep_old_idx = [i for i in range(len(rb.rules)) if i not in drop_idx]
    old_to_pos = {old: pos for pos, old in enumerate(keep_old_idx)}
    layers_as_pos: List[List[int]] = []
    for layer in rb.layers:
        pos_layer = []
        for r in layer:
            old = idx[r]
            if old in old_to_pos:
                pos_layer.append(old_to_pos[old])
        if pos_layer:
            layers_as_pos.append(pos_layer)
    return keep_old_idx, layers_as_pos, old_to_pos

# --- ε-dominance specialized for Tr / Sh vectors ---

def x_eps_dominates_y_vector_tr(
    rb: Rulebook,
    x: List[Number],
    y: List[Number],
    eps: Union[float, List[float]] = 0.0,
    tol: float = 0.0,
) -> bool:
    """Compare two Tr(f) vectors (top layer removed)."""
    keep_old_idx, layers_as_pos, _ = _tr_projection(rb)
    if isinstance(eps, (int, float)):
        def e_get(_old: int) -> float: return float(eps)
    else:
        e_list = [float(e) for e in eps]
        def e_get(old: int) -> float: return e_list[old]

    # lengths should match projection size
    if len(x) != len(keep_old_idx) or len(y) != len(keep_old_idx):
        raise ValueError("x_eps_dominates_y_vector_tr: vector length mismatch")

    for pos_layer in layers_as_pos:
        worse = False
        better = False
        for pos in pos_layer:
            old = keep_old_idx[pos]
            xi, yi = float(x[pos]), float(y[pos])
            e = e_get(old)
            if xi > (1.0 + e) * yi + tol:
                worse = True
                break
            if xi < (1.0 + e) * yi - tol:
                better = True
        if worse:
            return False
        if better:
            return True
    return True

def x_eps_dominates_y_vector_sh(
    rb: Rulebook,
    x: List[Number],
    y: List[Number],
    eps: Union[float, List[float]] = 0.0,
    tol: float = 0.0,
) -> bool:
    """Compare two Sh(f) vectors (top + descendants removed)."""
    keep_old_idx, layers_as_pos, _ = _sh_projection(rb)
    if isinstance(eps, (int, float)):
        def e_get(_old: int) -> float: return float(eps)
    else:
        e_list = [float(e) for e in eps]
        def e_get(old: int) -> float: return e_list[old]

    if len(x) != len(keep_old_idx) or len(y) != len(keep_old_idx):
        raise ValueError("x_eps_dominates_y_vector_sh: vector length mismatch")

    for pos_layer in layers_as_pos:
        worse = False
        better = False
        for pos in pos_layer:
            old = keep_old_idx[pos]
            xi, yi = float(x[pos]), float(y[pos])
            e = e_get(old)
            if xi > (1.0 + e) * yi + tol:
                worse = True
                break
            if xi < (1.0 + e) * yi - tol:
                better = True
        if worse:
            return False
        if better:
            return True
    return True