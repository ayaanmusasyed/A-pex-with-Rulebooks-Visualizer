import numpy as np
from typing import Any, Callable, Union, Iterable, Tuple, List, Dict, Set
from collections import deque, defaultdict

Number = Union[int, float]

# Lower is better -> measure of violation
class Rule:
    def __init__(self, name: str, f: Callable[[Any], Number]):
        self.name = name
        self.f = f # function 

    def value(self, tau: Any) -> float:
        v = self.f(tau)
        try: 
            v = float(v)
        except Exception as e:
            raise TypeError(
                f"Rule {self.name!r} expected f(tau) -> number, got {type(v).__name__}") from e 
        if not np.isfinite(v):
            raise ValueError(f"Rule {self.name!r} produced non-finite value {v} for {tau!r}")
        return v

    __call__ = value # allow for r(tau) as opposed to r.value(tau)

    def __str__(self):
        return "Rule: " + self.name 


# Rulebook class -> ref to paper, but a rule group occurs to when there is no direct precendence in rules in a layer
# We use the Pareto front logic to handle these cases

class RuleGroup:
    def __init__(self, rules: Iterable[Rule]):
        rules = list(rules)               # accept list, tuple, generator, etc.
        if not rules:
            raise ValueError("RuleGroup cannot be empty!")
        self.rules: List[Rule] = rules

    def compare(self, x: Any, y: Any, eps: float = 0.0, tol: float = 0.0) -> str:
        rx = np.array([r(x) for r in self.rules], dtype=float)
        ry = np.array([r(y) for r in self.rules], dtype=float)
        if np.any(rx > (1.0 + eps) * ry + tol):
            return "worse"
        if np.any(rx < (1.0 + eps) * ry - tol):
            return "better"
        return "inconclusive"


class Rulebook:
    def __init__(self, rules: Iterable, preorder_rs: Iterable[Tuple]):
        self.rules = list(rules)
        self.preorder_rs: Set[Tuple] = set(preorder_rs)
        self._build_strict_graph_and_layers()

    def _build_strict_graph_and_layers(self):
        R = set(self.preorder_rs)

        # Strict part: a < b iff (a <= b) and not (b <= a)
        strict_edges: Set[Tuple] = {(a, b) for (a, b) in R if (b, a) not in R}

        # Adjacency & indegree over *rules*
        succ: Dict = {r: set() for r in self.rules}
        indeg: Dict = {r: 0 for r in self.rules}
        for a, b in strict_edges:
            succ[a].add(b)
            indeg[b] += 1
        self.succ = succ
        self.indeg0 = indeg.copy()  # keep a copy if needed

        # Kahn’s algorithm for topological ordering, but collect LAYERS instead
        indeg_work = indeg.copy()
        q = deque([r for r in self.rules if indeg_work[r] == 0])

        layers: List[List] = []
        seen: Set = set()

        while q:
            # current layer = all nodes currently at indegree 0
            layer = list(q)
            q.clear()
            layers.append(layer)
            for u in layer:
                seen.add(u)
                for v in succ[u]:
                    indeg_work[v] -= 1
                    if indeg_work[v] == 0:
                        q.append(v)

        if len(seen) != len(self.rules):
            # There is a cycle in the strict graph -> input wasn't a preorder
            raise ValueError("Strict graph has a cycle; check preorder pairs")

        self.layers = layers  # e.g., [[r1], [r2, r3], [r4], ...]

    def x_eps_dominates_y(self, x, y, eps: float = 0.0, tol: float = 0.0) -> bool:
        for layer in self.layers:
            # Evaluate all tied-priority rules at this layer
            worse = False
            better = False
            for r in layer:
                rx = float(r(x))
                ry = float(r(y))
                if rx > (1.0 + eps) * ry + tol:
                    worse = True
                    break
                if rx < (1.0 + eps) * ry - tol:
                    better = True
            if worse:
                return False
            if better:
                # strictly better at a higher layer, not worse anywhere in it
                # -> lower layers are irrelevant
                return True
            # else: inconclusive at this layer -> continue
        # If no layer proved "worse", x is not worse than y
        
        return True
