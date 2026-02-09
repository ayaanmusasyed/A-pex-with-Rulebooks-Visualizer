# Test pack for "A*pex with Rulebooks" against the hand-checkable cases.

from typing import Dict, List, Tuple, Iterable, Union, Set
from rulebook import Rule, Rulebook
from vector_helpers import x_eps_dominates_y_vector, PathRep, RealizationPair
from algo import Apex_w_rulebooks

Number = Union[int, float]
State = int
Edge = Tuple[State, List[Number]]
Graph = Dict[State, List[Edge]]

# ---------------------------
# Utilities to build inputs
# ---------------------------

def make_rules() -> Dict[str, Rule]:
    """
    r1 = distance, r2 = energy, r3 = speeding, r4 = time
    Each rule extracts a coordinate from a cost vector tau (List[float]).
    """
    names = ["r1", "r2", "r3", "r4"]
    rules = {}
    for i, nm in enumerate(names):
        rules[nm] = Rule(nm, lambda tau, j=i: tau[j])
    return rules

def rulebook_from_groups(groups_top_to_bottom: List[List[str]], rules: Dict[str, Rule]) -> Rulebook:
    """
    groups_top_to_bottom: e.g., [["r1"], ["r2","r3"], ["r4"]]
    - Within a group: add (a <= b) and (b <= a) to tie them.
    - Across groups: for every a in higher group, b in lower group, add (a <= b)
    """
    # flatten rule order for Rulebook.rules (keep stable order r1, r2, r3, r4)
    ordered_rules = [rules["r1"], rules["r2"], rules["r3"], rules["r4"]]

    pairs = set()
    # ties within groups
    for grp in groups_top_to_bottom:
        for i in range(len(grp)):
            for j in range(len(grp)):
                pairs.add((rules[grp[i]], rules[grp[j]]))
    # precedence across groups
    for i in range(len(groups_top_to_bottom)):
        for j in range(i + 1, len(groups_top_to_bottom)):
            for hi in groups_top_to_bottom[i]:
                for lo in groups_top_to_bottom[j]:
                    pairs.add((rules[hi], rules[lo]))

    return Rulebook(ordered_rules, preorder_rs=list(pairs))

def build_graph_4() -> Graph:
    # Nodes: S=0, A=1, B=2, G=3
    G: Graph = {0: [], 1: [], 2: [], 3: []}
    def add(u, v, cost): G[u].append((v, cost))
    add(0,1,[3,4,1,5])  # S→A
    add(0,2,[4,2,0,6])  # S→B
    add(1,3,[3,1,0,4])  # A→G
    add(2,3,[2,4,1,3])  # B→G
    add(1,2,[1,2,0,1])  # A→B
    add(2,1,[1,1,2,2])  # B→A
    add(0,3,[7,5,0,9])  # S→G
    return G

def build_graph_6() -> Graph:
    # Nodes: S=0, A=1, B=2, C=3, D=4, G=5
    G: Graph = {i: [] for i in range(6)}
    def add(u, v, cost): G[u].append((v, cost))
    add(0,1,[3,5,1,4])  # S→A
    add(0,2,[4,3,1,5])  # S→B
    add(0,3,[5,2,2,4])  # S→C
    add(1,4,[3,1,0,4])  # A→D
    add(2,4,[2,4,1,3])  # B→D
    add(3,4,[1,3,0,2])  # C→D
    add(1,5,[4,5,0,5])  # A→G
    add(2,5,[3,3,0,5])  # B→G
    add(3,5,[2,5,1,3])  # C→G
    add(4,5,[2,2,0,3])  # D→G
    add(0,5,[9,6,0,9])  # S→G
    return G

def zero_h(n_rules: int):
    return lambda s: [0.0] * n_rules

def is_goal_4(s: State) -> bool: return s == 3
def is_goal_6(s: State) -> bool: return s == 5

# ---------------------------------------
# Enumerate all simple S→G path costs
# ---------------------------------------

def enumerate_simple_paths_costs(G: Graph, start: State, goal: State) -> Dict[str, List[float]]:
    """
    Returns a dict label->cost_vector for all simple paths from start to goal.
    Labels are P1, P2, ... in discovery order.
    """
    paths: List[List[State]] = []
    costs: List[List[float]] = []

    def dfs(u: State, visited: Set[State], acc_cost: List[float]):
        if u == goal:
            paths.append(list(visited))  # not used, but could keep the states
            costs.append(list(acc_cost))
            return
        for (v, w) in G.get(u, []):
            if v in visited:  # avoid cycles (simple paths only)
                continue
            new_cost = [acc_cost[i] + w[i] for i in range(len(w))] if acc_cost else list(w)
            dfs(v, visited | {v}, new_cost)

    dfs(start, {start}, [])
    # label them
    return {f"P{i+1}": c for i, c in enumerate(costs)}

# ---------------------------------------
# Rulebook definitions A…H
# ---------------------------------------

def build_rulebooks(rules: Dict[str, Rule]) -> Dict[str, Rulebook]:
    rb_defs: Dict[str, List[List[str]]] = {
        "A": [["r1"], ["r2"], ["r3"], ["r4"]],
        "B": [["r1"], ["r2","r3"], ["r4"]],
        "C": [["r1","r2"], ["r3","r4"]],
        "D": [["r1"], ["r2","r3"], ["r4"]],   # “diamond” same as B in total order terms
        "E": [["r3"], ["r1"], ["r2"], ["r4"]],
        "F": [["r3","r1"], ["r2"], ["r4"]],
        "G": [["r2"], ["r1"], ["r3"], ["r4"]],
        "H": [["r3","r2"], ["r1"], ["r4"]],
    }
    return {k: rulebook_from_groups(v, rules) for k, v in rb_defs.items()}

# ---------------------------------------
# Expected ε-minimal sets (labels)
# ---------------------------------------

EXPECTED_4 = {
    0.0: {
        "A": {"P1"},
        "B": {"P1"},
        "C": {"P1"},
        "D": {"P1"},
        "E": {"P5"},
        "F": {"P5"},
        "G": {"P4"},
    },
    0.5: {
        "A": {"P1","P2","P3","P4","P5"},
        "B": {"P1","P2","P3","P4","P5"},
        "C": {"P1","P2","P4","P5"},  # P3 eliminated
        "D": {"P1","P2","P3","P4","P5"},
        "E": {"P5"},
        "F": {"P5"},
        "G": {"P1","P2","P4","P5"},  # P3 eliminated
    },
    1.0: {
        "A": {"P1","P2","P3","P4","P5"},
        "B": {"P1","P2","P3","P4","P5"},
        "C": {"P1","P2","P3","P4","P5"},
        "D": {"P1","P2","P3","P4","P5"},
        "E": {"P5"},
        "F": {"P5"},
        "G": {"P1","P2","P4","P5"},  # P3 still out
    },
}

EXPECTED_6 = {
    0.0: {
        "A": {"P4"},
        "B": {"P4"},
        "C": {"P4"},
        "D": {"P4"},
        "E": {"P7"},
        "G": {"P4"},
        "H": {"P7"},
    },
    0.5: {
        "A": {"P1","P2","P3","P4","P5","P6","P7"},
        "B": {"P1","P2","P3","P4","P5","P6","P7"},
        "C": {"P2","P3","P4","P5","P6","P7"},  # P1 eliminated
        "D": {"P1","P2","P3","P4","P5","P6","P7"},
        "E": {"P7"},
        "G": {"P2","P3","P4","P5","P6","P7"},  # P1 eliminated
        "H": {"P7"},
    },
    1.0: {
        "A": {"P1","P2","P3","P4","P5","P6","P7"},
        "B": {"P1","P2","P3","P4","P5","P6","P7"},
        "C": {"P1","P2","P3","P4","P5","P6","P7"},
        "D": {"P1","P2","P3","P4","P5","P6","P7"},
        "E": {"P7"},
        "G": {"P1","P2","P3","P4","P5","P6","P7"},
        "H": {"P7"},
    },
}

# ---------------------------------------
# Coverage checks
# ---------------------------------------

def cover_expected_with_outputs(
    rb: Rulebook,
    eps: float,
    expected_vecs: Dict[str, List[float]],
    output_vecs: List[List[float]],
) -> Tuple[bool, str]:
    """
    We accept A*pex merges. So we require:
      1) For every expected vector E, ∃ output O s.t. O <=_R^eps E  (coverage)
      2) For every output O, ∃ expected E s.t. E <=_R^eps O          (no false positives)
    Returns (ok, message)
    """
    # 1) coverage
    for lbl, e in expected_vecs.items():
        if not any(x_eps_dominates_y_vector(rb, o, e, eps=eps) for o in output_vecs):
            return (False, f"Missing coverage for expected {lbl} {e}")
    # 2) no false positives
    for o in output_vecs:
        if not any(x_eps_dominates_y_vector(rb, e, o, eps=eps) for e in expected_vecs.values()):
            return (False, f"Output {o} not matched by any expected minimal vector")
    return (True, "OK")

# ---------------------------------------
# Run all scenarios
# ---------------------------------------

def run_suite():
    rules = make_rules()
    rulebooks = build_rulebooks(rules)

    # 4-node graph
    G4 = build_graph_4()
    all4 = enumerate_simple_paths_costs(G4, start=0, goal=3)  # label -> vec

    # 6-node graph
    G6 = build_graph_6()
    all6 = enumerate_simple_paths_costs(G6, start=0, goal=5)

    # sanity: print enumerations (optional)
    # print("4-node paths:", all4)
    # print("6-node paths:", all6)

    total = 0
    passed = 0

    def run_case(graph_name: str, G: Graph, goal_fn, ALL: Dict[str, List[float]],
                 expected: Dict[float, Dict[str, Set[str]]]):
        nonlocal total, passed
        for eps, rb_map in expected.items():
            for rb_key, expected_labels in rb_map.items():
                # Build rulebook
                rb = rulebooks[rb_key]
                # Expected vectors
                exp_vecs = {lbl: ALL[lbl] for lbl in expected_labels}
                # Run algorithm
                sols = Apex_w_rulebooks(G=G, s_start=0, is_goal=goal_fn,
                                       heuristic=zero_h(4), rb=rb, eps=eps)
                out_vecs = [rep.f() for rep in sols]
                ok, msg = cover_expected_with_outputs(rb, eps, exp_vecs, out_vecs)
                total += 1
                tag = f"{graph_name} | RB {rb_key} | eps={eps}"
                if ok:
                    passed += 1
                    print(f"PASS  - {tag}")
                else:
                    print(f"FAIL  - {tag} :: {msg}")
                    print(f"       Expected labels: {sorted(expected_labels)}")
                    print(f"       Expected vecs : {[ALL[l] for l in sorted(expected_labels)]}")
                    print(f"       Algo outputs  : {out_vecs}")

    print("=== Running 4-node suite ===")
    run_case("4-node", G4, is_goal_4, all4, EXPECTED_4)

    print("\n=== Running 6-node suite ===")
    run_case("6-node", G6, is_goal_6, all6, EXPECTED_6)

    print(f"\nSummary: {passed}/{total} scenarios passed.")

if __name__ == "__main__":
    run_suite()
