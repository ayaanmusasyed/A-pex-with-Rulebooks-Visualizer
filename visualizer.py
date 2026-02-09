
from typing import List, Tuple, Dict, Iterable, Union, Set
import streamlit as st
import pandas as pd
import math
from collections import deque 
from algo import Apex_w_rulebooks, Graph, State, Heuristic
from rulebook import Rule, Rulebook
from vector_helpers import PathRep

from dataclasses import dataclass
from typing import Any
import heapq, itertools

from algo import RealizationPair, maintain_solutions, is_dominated, f1_tuple
from vector_helpers import vector_add, vector_comp_min, make_lex_keyer, tr_vector

Number = Union[int, float]

# Class to hep with step-by-step view 
@dataclass
class Stepper:
    OPEN: list
    solutions: list
    G_cl_T: dict
    last_f1: dict
    tiebreaker: Any
    expansions: int
    max_expansions: int
    G: Graph
    start: int
    goal: int
    heuristic: Heuristic
    rb: Rulebook
    eps: Union[float, List[Number]]
    tol: float
    keyer: Any
    last_pop: dict | None
    events: list

def init_stepper(G: Graph, start: int, goal: int, heuristic: Heuristic,
                 rb: Rulebook, eps: Union[float, List[Number]], tol: float,
                 max_expansions: int = 10_000) -> Stepper:
    n_rules = len(rb.rules)
    g0 = [0.0] * n_rules
    h0 = heuristic(start)
    rep0 = PathRep(state=start, g=g0, h=h0)
    f0 = rep0.f()
    rp0 = RealizationPair(apex=f0[:], rep=rep0)

    keyer = make_lex_keyer(rb)
    OPEN = []
    heapq.heappush(OPEN, (keyer(f0), 0, rp0))
    return Stepper(
        OPEN=OPEN, solutions=[], G_cl_T={}, last_f1={}, tiebreaker=itertools.count(1),
        expansions=0, max_expansions=max_expansions,
        G=G, start=start, goal=goal, heuristic=heuristic, rb=rb, eps=eps, tol=tol, keyer=keyer,
        last_pop=None, events=[]
    )

def step_once(stp: Stepper) -> None:
    if not stp.OPEN or stp.expansions >= stp.max_expansions:
        return

    key, _, rp = heapq.heappop(stp.OPEN)
    s = rp.rep.state
    fvec = rp.rep.f()
    f1 = f1_tuple(fvec, stp.rb)
    prev_f1 = stp.last_f1.get(s)
    stp.last_pop = {"state": s, "f": fvec, "key": key, "f1": f1, "prev_f1": prev_f1}
    stp.events.append({"kind": "pop", "state": s, "f": fvec, "key": key, "f1": f1})

    if is_dominated(rp, stp.solutions, stp.G_cl_T, stp.last_f1, stp.rb, stp.eps, tol=stp.tol):
        stp.events.append({"kind": "prune", "state": s})
        return

    if (prev_f1 is None) or (f1 >= prev_f1):
        stp.last_f1[s] = f1

    stp.G_cl_T.setdefault(s, []).append(tr_vector(stp.rb, fvec))

    if s == stp.goal:
        before = len(stp.solutions)
        stp.solutions = maintain_solutions(stp.rb, stp.solutions, rp, eps=stp.eps, tol=stp.tol)
        after = len(stp.solutions)
        stp.events.append({"kind": "goal", "state": s, "kept": after >= before})
    else:
        for (s2, cost_vec) in stp.G.get(s, []):
            g2 = vector_add(rp.rep.g, cost_vec)
            h2 = stp.heuristic(s2)
            rep2 = PathRep(state=s2, g=g2, h=h2)
            f2 = rep2.f()
            apex2 = vector_comp_min(rp.apex, f2)
            rp2 = RealizationPair(apex=apex2, rep=rep2)
            heapq.heappush(stp.OPEN, (stp.keyer(f2), next(stp.tiebreaker), rp2))
            stp.events.append({"kind": "enqueue", "to": s2, "f": f2})

    stp.expansions += 1

# helper func 
def zero_heuristic(n: int) -> Heuristic: 
    return lambda s: [0.0] * n

# More Helpers 
def stringify_path(path_ids: List[int], name_of: Dict[int, str]) -> str:
    return " → ".join(name_of[i] for i in path_ids)

def match_paths_to_solutions(G: Graph,
                             start_name: str,
                             goal_name: str,
                             name_to_id: Dict[str, int],
                             n_rules: int,
                             solutions,   # List[RealizationPair] or List[f-vectors]
                             tol: float) -> List[str]:
    """
    For each solution vector f (zero-heuristic, so f==g), find a simple path with the same cost.
    Returns a parallel list of path strings (or a fallback label if not found).
    """
    name_of = {i: n for n, i in name_to_id.items()}
    # Enumerate simple paths up to a small cap: (#nodes + 2) is a safe default for classroom graphs
    cap = max(2, len(name_to_id) + 2)
    all_paths = list(enumerate_simple_paths_costs(G, name_to_id[start_name], name_to_id[goal_name], n_rules, cap=cap))

    path_strs = []
    for sol in solutions:
        f = sol.rep.f() if hasattr(sol, "rep") else sol
        found = None
        for path_ids, cost in all_paths:
            if approx_equal_vec(cost, f, tol):
                found = stringify_path(path_ids, name_of)
                break
        path_strs.append(found or "(no simple path match)")

    return path_strs

# Allows us to describe the DAG representing preorder on rules in terms of a from:to table 
def df_rule_edges_template(rule_names: List[str]) -> pd.DataFrame:
    rows = []
    return pd.DataFrame(rows, columns=["Higher Priority", "Lower Priority"])

# Accept either a name like "risk" or an index like "0"
def map_rule_name_or_index(name: str, rule_names: List[str]) -> str:
    name = name.strip()
    if name in rule_names:
        return name
    try:
        idx = int(name)
        return rule_names[idx]
    except Exception:
        raise ValueError(f"Unknown rule '{name}'. Use names {rule_names} or indices.")

# Checks if rule ordering is a DAG / is valid 
def build_rule_preorder(edges_df: pd.DataFrame, rule_names: List[str]): 
    # Normalize names of nodes and append to edges 
    edges = [] 
    for _, row in edges_df.iterrows(): 
        frm = str(row["Higher Priority"]).strip()
        to = str(row["Lower Priority"]).strip()

        if not frm or not to: 
            continue 

        f = map_rule_name_or_index(frm, rule_names)
        t = map_rule_name_or_index(to, rule_names)

        if f == t: 
            raise ValueError(f"Self edge found from {f} to {t}!")
        edges.append((f, t))

    # adj and indegree -> for kahn algo later 
    adj = {rule: [] for rule in rule_names} 
    indeg = {rule: 0 for rule in rule_names}

    for edge in edges: 
        f = edge[0] 
        t = edge[1] 

        if t not in adj[f]: 
            adj[f].append(t) 
            indeg[t] += 1


    # Kahn's algo for topological order w/ layers 
    layers = [] 
    q = deque([r for r in rule_names if indeg[r] == 0])
    if not q and rule_names:
        raise ValueError("Rule graph has a cycle (no node with in-degree 0).")

    visited = set() 
    while len(q) > 0: 
        layer_len = len(q) 
        curr_layer = [] 

        for i in range(layer_len): 
            u = q.popleft() 
            if u in visited: 
                continue 
            visited.add(u)
            curr_layer.append(u)
        if curr_layer: 
            layers.append(curr_layer)
        for u in curr_layer: 
            for v in adj[u]: 
                indeg[v] -= 1
                if indeg[v] == 0: 
                    q.append(v)
    
    if len(visited) != len(rule_names): 
        raise ValueError("Cannot compute layers of preorder, due to a cycle...")

    rules = [Rule(name, lambda tau, i=i: (tau[i] if i < len(tau) else math.inf)) for i, name in enumerate(rule_names)]
    name_to_rule = {r.name: r for r in rules}
    preorder_pairs = [(name_to_rule[f], name_to_rule[t]) for (f,t) in edges]
    return rules, preorder_pairs, layers

def df_edges_template(n_rules: int) -> pd.DataFrame:
    cols = ["From", "To"] + [f"c{i}" for i in range(n_rules)]
    return pd.DataFrame([["S","A"] + [0.0]*n_rules,
                         ["A","T"] + [0.0]*n_rules], columns=cols)

# Create graph based on datafram of nodes and individual costs for rules 
def to_graph(df: pd.DataFrame, n_rules: int) -> Tuple[Graph, Dict[str,int]]:
    G = {}
    name_to_id = {}

    # Helper 
    def nid(name: str) -> int:
        if name not in name_to_id:
            name_to_id[name] = len(name_to_id)
        return name_to_id[name]
    
    for _, row in df.iterrows():
        u_name = str(row["u"]).strip()
        v_name = str(row["v"]).strip()
        if not u_name or not v_name:
            continue
        u = nid(u_name)
        v = nid(v_name)
        costs = [float(row[f"c{i}"]) for i in range(n_rules)]
        G.setdefault(u, []).append((v, costs))
        G.setdefault(v, [])
    return G, name_to_id

# Create a index to name mapping 
def idx_to_name_map(name_to_idx: Dict[str,int]) -> Dict[int,str]:
    return {i:n for n,i in name_to_idx.items()}

# Brute force all simple paths from start to end w/ DFS -> for coloring later 
def enumerate_simple_paths_costs(G: Graph, start: State, goal: State, n_rules: int, cap: int=30):
    stack = [(start, [start], set([start]), [0.0]*n_rules)]
    while stack:
        u, path, seen, cost = stack.pop()
        if len(path) > cap:
            continue
        if u == goal:
            yield path, cost
        for v, w in G.get(u, []):
            if v in seen:
                continue
            stack.append(
                (v, path+[v], seen|{v}, [cost[i]+float(w[i]) for i in range(n_rules)])
            )

# Helper to check if two vectors are equal
def approx_equal_vec(a: List[Number], b: List[Number], tol: float=1e-9) -> bool:
    return len(a) == len(b) and all(abs(float(a[i])-float(b[i])) <= tol for i in range(len(a)))

# Solver - runs algo on the graph created 
def solve_and_reconstruct_paths(G, start_name, goal_name, name_to_id, rb, eps, tol):
    # figure out dimensions & node ids
    n_rules = len(rb.rules)
    start = name_to_id[start_name]; goal = name_to_id[goal_name]

    # run your solver with ZERO heuristic (critical for matching f to true sums)
    sols: List[PathRep] = Apex_w_rulebooks(
        G=G,
        s_start=start,
        is_goal=lambda s: s == goal,
        heuristic=zero_heuristic(n_rules),   # makes f == g everywhere
        rb=rb,
        eps=eps,
        tol=tol,
        max_expansions=100000,
    )

    # collect solution vectors 
    sol_vecs = [sol.f() for sol in sols]

    # enumerate all simple paths 
    matched_paths, matched_costs = [], []
    for path, cost in enumerate_simple_paths_costs(G, start, goal, n_rules, cap=30):
        for v in sol_vecs:
            if approx_equal_vec(cost, v, tol=max(tol, 1e-9)):
                matched_paths.append(path)
                matched_costs.append(cost)
                break

    # return concrete paths + their costs + the solver vectors (for the table)
    return matched_paths, matched_costs, sol_vecs

# color optimal edges 
def dot_for_graph(G: Graph,
                  paths: List[List[int]],
                  name_of: Dict[int, str],
                  costs_df: pd.DataFrame,
                  highlight_nodes=None,     # ← new
                  highlight_edges=None,     # ← new, pairs of (u_name, v_name)
                  open_nodes=None,          # ← new
                  pruned_nodes=None):       # ← new
    highlight_nodes = set(highlight_nodes or [])
    highlight_edges = set(highlight_edges or [])
    open_nodes      = set(open_nodes or [])
    pruned_nodes    = set(pruned_nodes or [])

    palette = ["red","blue","green","orange","purple","brown","teal","gold","magenta","cyan"]
    node_lines, edge_lines = [], []

    # ---------- nodes ----------
    for i, name in name_of.items():
        # base style
        fill = 'fillcolor="white"'
        style_bits = ["filled"]
        extra = []

        if name in open_nodes:
            fill = 'fillcolor="lightyellow"'
        if name in highlight_nodes:
            fill = 'fillcolor="cyan"'
        if name in pruned_nodes:
            extra += ['color="red"', "penwidth=2"]
            style_bits.append("dashed")

        node_lines.append(
            f'"{name}" [shape=circle, style="{",".join(style_bits)}", {fill}'
            + (", " + ", ".join(extra) if extra else "")
            + "];"
        )

    # Map solution path edges for thick green
    on_solution = set()
    for pi, path in enumerate(paths):
        for a, b in zip(path, path[1:]):
            on_solution.add((name_of[a], name_of[b]))

    # ---------- master label map ----------
    edge_label = {}
    for _, row in costs_df.iterrows():
        u = str(row["u"]).strip(); v = str(row["v"]).strip()
        cost = "[" + ",".join(str(row[c]) for c in costs_df.columns if str(c).startswith("c")) + "]"
        edge_label[(u, v)] = cost

    # ---------- edges ----------
    for (u_name, v_name), label in edge_label.items():
        color = 'color="gray"'
        pen   = "penwidth=1"

        if (u_name, v_name) in on_solution:
            color = 'color="green"'; pen = "penwidth=4"
        if (u_name, v_name) in highlight_edges:
            color = 'color="orange"'; pen = "penwidth=3"

        edge_lines.append(f'"{u_name}" -> "{v_name}" [label="{label}", {color}, {pen}];')

    lines = ["digraph G {", 'rankdir="LR";', "node [fontname=Helvetica];", "edge [fontname=Helvetica];"]
    lines += node_lines + edge_lines + ["}"]
    return "\n".join(lines)


#----------------------------
# Main UI -> using streamlit 
st.set_page_config(page_title="A*pex — Rule Graph Visualizer", layout="wide")
st.title("A*pex + Additive Rulebooks")

with st.sidebar:
    st.header("1) Rules")
    n_rules = st.number_input("Number of rules (dimensions)", min_value=1, max_value=12, value=3, step=1)
    default_names = [f"r{i}" for i in range(n_rules)]
    names_csv = st.text_input("Rule names (comma-separated)", value=",".join(default_names))
    rule_names = [n.strip() for n in names_csv.split(",")]

    st.header("2) Start / Goal")
    start_name = st.text_input("Start node label", value="S")
    goal_name  = st.text_input("Goal node label",  value="T")

    st.header("3) ε and tolerance")
    eps_mode = st.selectbox("ε mode", ["scalar", "per-rule vector"])
    if eps_mode == "scalar":
        eps = st.number_input("ε (scalar)", min_value=0.0, value=0.0, step=0.1)
    else:
        eps = [st.number_input(f"ε for {rule_names[i]}", min_value=0.0, value=0.0, step=0.1, key=f"eps_{i}")
               for i in range(n_rules)]
    tol = st.number_input("Numerical tolerance (tol)", min_value=0.0, value=1e-9, step=1e-9, format="%.1e")

# A) Rule precedence graph
st.header("Rule precedence graph (edit edges)")
if "rule_edges_df" not in st.session_state or st.button("Reset rule edges"):
    st.session_state.rule_edges_df = df_rule_edges_template(rule_names)
rule_edges_df = st.data_editor(st.session_state.rule_edges_df, use_container_width=True, num_rows="dynamic")

st.markdown("**Implied layering (topological levels) preview:**")
try:
    rules, preorder_pairs, preview_layers = build_rule_preorder(rule_edges_df, rule_names)
    st.write(" → ".join("{" + ", ".join(layer) + "}" for layer in (preview_layers or [[]])))
    rb = Rulebook(rules, preorder_pairs)
    st.success(f"Rulebook OK — {(len(preview_layers) or 1)} level(s)")
except Exception as e:
    rb = None
    st.error(f"Rule graph error: {e}")

# B) Problem graph edges
st.header("Problem graph edges")
if "edges_df" not in st.session_state or st.button("Reset problem edges"):
    st.session_state.edges_df = df_edges_template(n_rules)

desired_cols = ["u","v"] + [f"c{i}" for i in range(n_rules)]
if list(st.session_state.edges_df.columns) != desired_cols:
    df_old = st.session_state.edges_df
    new_df = pd.DataFrame(columns=desired_cols)
    for col in ["u","v"]:
        if col in df_old.columns: new_df[col] = df_old[col]
    for i in range(n_rules):
        c = f"c{i}"; new_df[c] = df_old[c] if c in df_old.columns else 0.0
    st.session_state.edges_df = new_df

edges_df = st.data_editor(st.session_state.edges_df, use_container_width=True, num_rows="dynamic")


st.divider()
st.header("Import / Export (JSON)")

with st.expander("Paste or upload JSON"):
    import json
    up = st.file_uploader("Upload .json", type=["json"])
    ta = st.text_area("Or paste JSON here", height=220, placeholder="Paste config JSON matching the schema…")

    def _cfg_from_inputs():
        raw = None
        if up is not None:
            raw = up.read().decode("utf-8")
        elif ta.strip():
            raw = ta
        if not raw:
            return None, "No JSON provided."
        try:
            return json.loads(raw), None
        except Exception as e:
            return None, f"JSON parse error: {e}"

    def _build_rule_edges_df_from_layers(rule_names, layers):
        import pandas as pd
        rows = []
        name_to_idx = {n:i for i,n in enumerate(rule_names)}
        # layers[0] is highest priority; create precedence edges for each higher -> lower
        for i in range(len(layers)):
            for j in range(i+1, len(layers)):
                for hi in layers[i]:
                    for lo in layers[j]:
                        rows.append({"Higher Priority": hi, "Lower Priority": lo})
        return pd.DataFrame(rows or [{"Higher Priority":"", "Lower Priority":""}])

    def _build_rule_edges_df_from_edges(rule_names, edges):
        import pandas as pd
        rows = [{"Higher Priority": a, "Lower Priority": b} for (a,b) in edges]
        return pd.DataFrame(rows or [{"Higher Priority":"", "Lower Priority":""}])

    def _build_edges_df(rule_names, graph_edges):
        import pandas as pd
        n = len(rule_names)
        rows = []
        for e in graph_edges:
            u, v, c = e["u"], e["v"], e["c"]
            if len(c) != n:
                raise ValueError(f"Edge {u}->{v} has cost vector of length {len(c)}; expected {n}.")
            row = {"u": u, "v": v}
            for i in range(n):
                row[f"c{i}"] = float(c[i])
            rows.append(row)
        # ensure at least one row for the editor
        if not rows:
            rows = [{"u":"", "v":""} | {f"c{i}":0.0 for i in range(n)}]
        return pd.DataFrame(rows)

    # Preview + actions
    c1, c2, c3 = st.columns(3)
    load_btn = c1.button("Preview JSON")
    overwrite_btn = c2.button("Overwrite tables from JSON")
    run_direct_btn = c3.button("Run A*pex from JSON (ignore tables)")

    cfg = None
    err = None
    if load_btn or overwrite_btn or run_direct_btn:
        cfg, err = _cfg_from_inputs()
        if err:
            st.error(err)

    if cfg and not err:
        # Extract basics
        rnames = cfg.get("rules", [])
        rulebook = cfg.get("rulebook", {})
        layers = rulebook.get("layers")
        edges_pre = rulebook.get("edges")
        gobj = cfg.get("graph", {})
        gedges = gobj.get("edges", [])
        j_start = cfg.get("start", "S")
        j_goal  = cfg.get("goal", "T")
        j_eps   = cfg.get("eps", 0.0)
        j_tol   = cfg.get("tol", 1e-9)

        st.markdown("**Preview:**")
        st.write({
            "rules": rnames,
            "rulebook": ("layers" if layers is not None else "edges"),
            "start": j_start, "goal": j_goal, "eps": j_eps, "tol": j_tol,
            "edge_count": len(gedges),
        })

        # Build DFs (but don’t mutate session until user clicks)
        try:
            if not rnames:
                raise ValueError("`rules` is required.")
            if (layers is None) and (edges_pre is None):
                raise ValueError("Provide `rulebook.layers` or `rulebook.edges`.")
            if layers is not None:
                rule_edges_df_new = _build_rule_edges_df_from_layers(rnames, layers)
            else:
                rule_edges_df_new = _build_rule_edges_df_from_edges(rnames, edges_pre)
            edges_df_new = _build_edges_df(rnames, gedges)
        except Exception as e:
            st.error(f"Schema error: {e}")
            rule_edges_df_new, edges_df_new = None, None

        # Overwrite editor tables
        if overwrite_btn and rule_edges_df_new is not None and edges_df_new is not None:
            st.session_state.rule_edges_df = rule_edges_df_new
            st.session_state.edges_df = edges_df_new
            st.success("Tables updated from JSON. (Adjust sidebar rule names/count to match, then **Run A*pex**.)")

        # Run directly from JSON (bypasses sidebar counts/names)
        if run_direct_btn and rule_edges_df_new is not None and edges_df_new is not None:
            # Rebuild rulebook using your existing helpers
            try:
                rules, preorder_pairs, preview_layers = build_rule_preorder(rule_edges_df_new, rnames)
                rb_json = Rulebook(rules, preorder_pairs)
                G_json, name_to_id_json = to_graph(edges_df_new, len(rnames))

                # eps: scalar or per-rule vector allowed
                eps_val = j_eps
                tol_val = float(j_tol)

                sols = Apex_w_rulebooks(
                    G=G_json,
                    s_start=name_to_id_json[j_start],
                    is_goal=lambda s: s == name_to_id_json[j_goal],
                    heuristic=zero_heuristic(len(rnames)),
                    rb=rb_json,
                    eps=eps_val,
                    tol=tol_val,
                )
                # Reconstruct readable output like your normal path flow
                paths, costs, sol_vecs = solve_and_reconstruct_paths(
                    G_json, j_start, j_goal, name_to_id_json, rb_json, eps=eps_val, tol=tol_val
                )
                st.subheader("Solution vectors (f = g + h)")
                st.dataframe(pd.DataFrame(sol_vecs, columns=[f"{nm}" for nm in rnames]))

                if paths:
                    name_of = {i:n for n,i in name_to_id_json.items()}
                    dot = dot_for_graph(G_json, paths, name_of, edges_df_new)
                    st.subheader("Graph (optimal path(s) highlighted)")
                    st.graphviz_chart(dot)
                else:
                    st.info("No simple path matched returned solution vectors. Consider integral costs or a slightly higher tol.")
            except Exception as e:
                st.exception(e)

# Export current editors to JSON
with st.expander("Export current tables to JSON"):
    import json
    try:
        # Current tables
        redf = st.session_state.get("rule_edges_df")
        edf  = st.session_state.get("edges_df")
        # Derive rule names from current columns count
        # (Assumes c0..c{n-1})
        ccols = [c for c in (edf.columns if edf is not None else []) if str(c).startswith("c")]
        rnames_now = [f"r{i}" for i in range(len(ccols))] if ccols else []
        # Collect rule graph as precedence edges
        rb_edges = []
        if redf is not None and {"Higher Priority", "Lower Priority"}.issubset(set(redf.columns)):
            for _, r in redf.iterrows():
                a = str(r["Higher Priority"]).strip(); b = str(r["Lower Priority"]).strip()
                if a and b:
                    rb_edges.append([a,b])
        # Collect edges
        graph_edges = []
        if edf is not None:
            for _, r in edf.iterrows():
                u = str(r["u"]).strip(); v = str(r["v"]).strip()
                if not u or not v: continue
                c = [float(r[f"c{i}"]) for i in range(len(ccols))]
                graph_edges.append({"u":u, "v":v, "c":c})
        export_cfg = {
            "rules": rnames_now,
            "rulebook": {"edges": rb_edges},
            "graph": {"edges": graph_edges},
            # start/goal/eps/tol not exported because they live in sidebar;
            # add here if you store them in session state.
        }
        st.code(json.dumps(export_cfg, indent=2))
    except Exception as e:
        st.exception(e)

# D) Solve $ Color 
st.header("Solve & visualize")
if st.button("Run A*pex"):
    try:
        if rb is None:
            st.warning("Fix the rule graph before running.")
        else:
            G, name_to_id = to_graph(edges_df, n_rules)
            if start_name not in name_to_id or goal_name not in name_to_id:
                st.warning("Start or Goal must appear at least once in u or v.")
            else:
                paths, costs, sol_vecs = solve_and_reconstruct_paths(
                    G, start_name, goal_name, name_to_id, rb, eps=eps, tol=tol
                )
                # Build a Path column aligned with returned solutions
                name_of = idx_to_name_map(name_to_id)
                path_strings = [stringify_path(p, name_of) for p in paths]

                df_sol = pd.DataFrame(sol_vecs, columns=[f"{nm}" for nm in rule_names])
                df_sol.insert(0, "Path", path_strings)

                st.subheader("Solution vectors (f = g with zero heuristic)")
                st.dataframe(df_sol.style.format({rn: "{:.3f}" for rn in rule_names}),
                            use_container_width=True, hide_index=True)

                if paths:
                    name_of = idx_to_name_map(name_to_id)
                    dot = dot_for_graph(G, paths, name_of, edges_df)
                    st.subheader("Graph (optimal path(s) highlighted)")
                    st.graphviz_chart(dot)

                    palette = ["red","blue","green","orange","purple","brown","teal","gold","magenta","cyan"]
                    st.markdown("**Optimal path(s):**")
                    for i, (p, c) in enumerate(zip(paths, costs)):
                        col = palette[i % len(palette)]
                        names = " → ".join(name_of[n] for n in p)
                        st.write(f"- :{col}[{names}]  cost={c}")
                else:
                    st.info("No matching simple path for returned solution vectors. Keep zero heuristic; use integral costs or slightly increase tol.")
    except Exception as e:
        st.exception(e)

st.divider()
st.header("Step-by-step")

if "step_mode" not in st.session_state:
    st.session_state.step_mode = False

def _chips(vec, rule_names):
    return "  ".join(f"`{rule_names[i]}: {float(vec[i]):.3g}`" for i in range(len(rule_names)))

def _fmt_tuple(tup):
    return "(" + ", ".join(f"{float(x):.3g}" for x in tup) + ")"

# activation button (initialize state from current inputs)
if not st.session_state.step_mode:
    if st.button("Step-by-step"):
        try:
            if rb is None:
                st.warning("Fix the rule graph before stepping.")
            else:
                G, name_to_id = to_graph(edges_df, n_rules)
                if start_name not in name_to_id or goal_name not in name_to_id:
                    st.warning("Start/Goal must appear in the edges.")
                else:
                    st.session_state.stepper = init_stepper(
                        G=G,
                        start=name_to_id[start_name],
                        goal=name_to_id[goal_name],
                        heuristic=zero_heuristic(len(rb.rules)),
                        rb=rb,
                        eps=eps,
                        tol=tol,
                        max_expansions=10_000,
                    )
                    st.session_state.name_to_id = name_to_id
                    st.session_state.step_mode = True
        except Exception as e:
            st.exception(e)
else:
    # --- controls row
    c1, c2, c3, c4 = st.columns(4)
    if c1.button("Exit step-by-step"):
        st.session_state.step_mode = False
        st.session_state.pop("stepper", None)
        st.stop()
    if c2.button("Reset"):
        name_to_id = st.session_state.name_to_id
        st.session_state.stepper = init_stepper(
            G=st.session_state.stepper.G,
            start=name_to_id[start_name],
            goal=name_to_id[goal_name],
            heuristic=zero_heuristic(len(rb.rules)),
            rb=rb,
            eps=eps,
            tol=tol,
        )
    if c3.button("Step"):
        step_once(st.session_state.stepper)
    if c4.button("Run to next solution"):
        base = len(st.session_state.stepper.solutions)
        while st.session_state.stepper.OPEN and len(st.session_state.stepper.solutions) == base:
            step_once(st.session_state.stepper)

    stp = st.session_state.stepper
    name_to_id = st.session_state.name_to_id
    rev = {v: k for k, v in name_to_id.items()}

    st.markdown("---")

    # Current pop card
    st.subheader("Current pop")
    if stp.last_pop:
        lp = stp.last_pop
        node = rev[lp["state"]]
        moved_bucket = (lp.get("prev_f1") is not None) and (tuple(lp["f1"]) > tuple(lp["prev_f1"]))
        a, b, c = st.columns([1.2, 2, 2])
        a.markdown(f"### Node: **{node}**")
        a.markdown(f"**Bucket:** {'new' if moved_bucket else 'same'}")
        b.markdown("**f = g + h**")
        b.markdown(_chips(lp["f"], rule_names))
        c.markdown("**Lex key**")
        c.markdown(f"`{_fmt_tuple(lp['key'])}`")
        c.caption(f"Top-layer tuple: `{_fmt_tuple(lp['f1'])}`")
    else:
        st.info("No pops yet. Click **Step**.")

    # OPEN - represented as a table 
    st.subheader("OPEN (priority queue)")
    open_rows = []
    for key, _, rp in list(stp.OPEN)[:200]:
        s = rp.rep.state
        row = {"state": rev[s]}
        f = rp.rep.f()
        for i, rn in enumerate(rule_names):
            row[rn] = float(f[i])
        row["key"] = _fmt_tuple(key)
        open_rows.append(row)
    if open_rows:
        df_open = pd.DataFrame(open_rows)
        st.dataframe(
            df_open.style.format({rn: "{:.3f}" for rn in rule_names}),
            use_container_width=True, hide_index=True
        )
    else:
        st.caption("OPEN is empty.")

    # Solutions frontier
    st.subheader("Solutions (ε-frontier)")
    if stp.solutions:
        # Reconstruct path strings for current solutions each frame (small graphs → cheap)
        path_strings = match_paths_to_solutions(
            G=stp.G,
            start_name=start_name,
            goal_name=goal_name,
            name_to_id=name_to_id,
            n_rules=len(rule_names),
            solutions=stp.solutions,
            tol=tol
        )
        rows = []
        for sol, path_s in zip(stp.solutions, path_strings):
            f = sol.rep.f()
            row = {"Path": path_s}
            for i, rn in enumerate(rule_names):
                row[rn] = float(f[i])
            rows.append(row)

        df_sol = pd.DataFrame(rows)
        st.dataframe(df_sol.style.format({rn: "{:.3f}" for rn in rule_names}),
                    use_container_width=True, hide_index=True)
    else:
        st.caption("No solutions yet.")


    # Event log (readable) 
    st.subheader("Event log")
    def _pretty_event(e):
        if e["kind"] == "pop":
            return f"Pop **{rev[e['state']]}**  ·  key `{_fmt_tuple(e['key'])}`  ·  f {_chips(e['f'], rule_names)}"
        if e["kind"] == "enqueue":
            return f"Enqueue **{rev[e['to']]}**  ·  f {_chips(e['f'], rule_names)}"
        if e["kind"] == "goal":
            return f"Goal reached **{rev[e['state']]}**  ·  {'kept' if e.get('kept') else 'pruned'}"
        if e["kind"] == "prune":
            return f"Prune **{rev[e['state']]}** (dominated / closed)"
        return str(e)
    if stp.events:
        for e in stp.events[-200:]:
            st.markdown(f"- {_pretty_event(e)}")
    else:
        st.caption("No events yet.")

    # Graph (plain for now; color tbd) 
    # Build highlights for the *latest step*
    name_of = {i: k for k, i in name_to_id.items()}
    rev = {v: k for k, v in name_to_id.items()}

    # current pop node
    cur_node = set()
    if stp.last_pop:
        cur_node = {rev[stp.last_pop["state"]]}

    # open nodes (states currently in heap)
    open_nodes = {rev[rp.rep.state] for (key, _, rp) in stp.OPEN}

    # edges enqueued in THIS step: scan events since last "pop"
    hi_edges = set()
    pruned_nodes = set()
    for e in reversed(stp.events):
        if e["kind"] == "pop" and e is not stp.events[-1]:
            break
        if e["kind"] == "enqueue":
            hi_edges.add((rev[stp.last_pop["state"]], rev[e["to"]]))
        if e["kind"] == "prune":
            pruned_nodes.add(rev[e["state"]])

    # (Optional) pass `paths` if you want thick green for finalized solutions; otherwise []
    paths_for_green = []

    dot = dot_for_graph(
        stp.G, paths_for_green, name_of, edges_df,
        highlight_nodes=cur_node,
        highlight_edges=hi_edges,
        open_nodes=open_nodes,
        pruned_nodes=pruned_nodes
    )
    st.graphviz_chart(dot)

