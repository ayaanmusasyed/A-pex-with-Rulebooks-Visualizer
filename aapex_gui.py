
import json
import math
from typing import List, Tuple, Dict, Iterable, Union, Set
import streamlit as st
import pandas as pd

# Import your verified implementation
from algo import Apex_w_rulebooks, Graph, State, Heuristic
from rulebook import Rule, Rulebook
from vector_helpers import PathRep

# ---------------------------
# Helpers
# ---------------------------

Number = Union[int, float]

def zero_h(n_rules: int) -> Heuristic:
    return lambda s: [0.0] * n_rules

def parse_layers_text(text: str, rule_names: List[str]) -> List[List[str]]:
    """
    Parse format like:  r0,r2 | r1 | r3
    or using names you enter in the sidebar.
    Whitespace is ignored.
    """
    if not text.strip():
        return []
    layers_raw = [seg.strip() for seg in text.split("|")]
    layers: List[List[str]] = []
    for seg in layers_raw:
        if not seg:
            continue
        names = [n.strip() for n in seg.split(",") if n.strip()]
        # support numeric indices too
        out = []
        for n in names:
            if n in rule_names:
                out.append(n)
            else:
                # try as index
                try:
                    idx = int(n)
                    out.append(rule_names[idx])
                except Exception:
                    raise ValueError(f"Unknown rule '{n}'. Use names {rule_names} or indices.")
        layers.append(out)
    return layers

def layers_to_preorder_pairs(layers: List[List[Rule]], all_rules: List[Rule]) -> List[Tuple[Rule, Rule]]:
    """Create strict precedence edges consistent with a layer ordering.
       Every rule in an earlier layer precedes every rule in later layers.
    """
    pairs: List[Tuple[Rule, Rule]] = []
    for i in range(len(layers)):
        for j in range(i+1, len(layers)):
            for r_i in layers[i]:
                for r_j in layers[j]:
                    pairs.append((r_i, r_j))
    return pairs

def df_edges_template(n_rules: int) -> pd.DataFrame:
    cols = ["u","v"] + [f"c{i}" for i in range(n_rules)]
    return pd.DataFrame([["S","A"] + [0.0]*n_rules,
                         ["A","T"] + [0.0]*n_rules], columns=cols)

def to_graph(df: pd.DataFrame, n_rules: int) -> Graph:
    G: Dict[int, List[Tuple[int, List[Number]]]] = {}
    name_to_id: Dict[str, int] = {}
    # assign ids to node names as encountered
    def nid(name: str) -> int:
        if name not in name_to_id:
            name_to_id[name] = len(name_to_id)
        return name_to_id[name]
    for _, row in df.iterrows():
        u_name = str(row["u"]).strip()
        v_name = str(row["v"]).strip()
        if not u_name or not v_name:
            continue
        u = nid(u_name); v = nid(v_name)
        costs = [float(row[f"c{i}"]) for i in range(n_rules)]
        G.setdefault(u, []).append((v, costs))
        G.setdefault(v, [])  # ensure sink key exists
    return G, name_to_id

def id_to_name_map(name_to_id: Dict[str,int]) -> Dict[int,str]:
    return {i:n for n,i in name_to_id.items()}

def enumerate_simple_paths_costs(G: Graph, start: State, goal: State, n_rules: int, cap: int=20):
    """Yield (path_ids, cost_vec) for simple paths S->G bounded by cap length."""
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
            stack.append((v, path+[v], seen|{v}, [cost[i]+float(w[i]) for i in range(n_rules)]))

def approx_equal_vec(a: List[Number], b: List[Number], tol: float=1e-9) -> bool:
    if len(a) != len(b): return False
    return all(abs(float(a[i])-float(b[i])) <= tol for i in range(len(a)))

def solve_and_reconstruct_paths(G: Graph, start_name: str, goal_name: str, name_to_id: Dict[str,int],
                                rb: Rulebook, eps: Union[float, List[Number]], tol: float=0.0) -> Tuple[List[List[int]], List[List[float]], List[List[float]]]:
    """Run Apex_w_rulebooks (zero heuristic) and reconstruct concrete S->G paths whose costs match solution f-vectors.
       Returns: (paths_as_id_lists, path_costs, solution_vectors)
    """
    n_rules = len(rb.rules)
    start = name_to_id[start_name]
    goal = name_to_id[goal_name]

    sols: List[PathRep] = Apex_w_rulebooks(
        G=G,
        s_start=start,
        is_goal=lambda s: s == goal,
        heuristic=zero_h(n_rules),
        rb=rb,
        eps=eps,
        tol=tol,
        max_expansions=100000,
    )

    sol_vecs = [sol.f() for sol in sols]

    # Brute enumerate simple paths and match
    matched_paths: List[List[int]] = []
    matched_costs: List[List[float]] = []
    for path, cost in enumerate_simple_paths_costs(G, start, goal, n_rules, cap=30):
        for v in sol_vecs:
            if approx_equal_vec(cost, v, tol=max(tol, 1e-9)):
                matched_paths.append(path)
                matched_costs.append(cost)
                break

    return matched_paths, matched_costs, sol_vecs

def dot_for_graph(G: Graph, paths: List[List[int]], name_of: Dict[int,str], costs_df: pd.DataFrame) -> str:
    """Build a Graphviz DOT string with optimal paths highlighted in different colors."""
    palette = ["red", "blue", "green", "orange", "purple", "brown", "teal", "gold", "magenta", "cyan"]
    node_lines = []
    edge_lines = []
    # Nodes
    for i, name in name_of.items():
        node_lines.append(f'"{name}" [shape=circle, style=filled, fillcolor="white"];')

    # Build a map of edge -> label and color if used by some optimal path
    edge_label = {}
    for _, row in costs_df.iterrows():
        u = str(row["u"]).strip(); v = str(row["v"]).strip()
        cost = "[" + ",".join(str(row[c]) for c in costs_df.columns if c.startswith("c")) + "]"
        edge_label[(u,v)] = cost

    color_by_edge = {}
    for idx, path in enumerate(paths):
        color = palette[idx % len(palette)]
        for a,b in zip(path, path[1:]):
            ue = name_of[a]; ve = name_of[b]
            old = color_by_edge.get((ue,ve))
            # If multiple paths share an edge, prefer the first path's color; we could also blend.
            if old is None:
                color_by_edge[(ue,ve)] = color

    # Edges
    for (u_name, v_name), label in edge_label.items():
        color = color_by_edge.get((u_name, v_name), "gray")
        penwidth = "3" if (u_name, v_name) in color_by_edge else "1"
        edge_lines.append(f'"{u_name}" -> "{v_name}" [label="{label}", color="{color}", penwidth={penwidth}];')

    lines = ["digraph G {", 'rankdir="LR";', "node [fontname=Helvetica];", "edge [fontname=Helvetica];"]
    lines += node_lines + edge_lines + ["}"]
    return "\n".join(lines)

# ---------------------------
# Streamlit App
# ---------------------------

st.set_page_config(page_title="A*pex + Rulebooks Visualizer", layout="wide")
st.title("A*pex + Additive Rulebooks — Visual Explorer")

with st.sidebar:
    st.header("1) Rules & Layers")
    n_rules = st.number_input("Number of rules (dimensions)", min_value=1, max_value=12, value=3, step=1)
    default_names = [f"r{i}" for i in range(n_rules)]
    names_csv = st.text_input("Rule names (comma-separated)", value=",".join(default_names))
    rule_names = [n.strip() for n in names_csv.split(",")]
    st.caption("Names used in layer text as well.")

    layers_text = st.text_input("Layers top→bottom (e.g., r0,r2 | r1 | r3)", value=",".join(rule_names[:1]) + " | " + ",".join(rule_names[1:]))
    eps_mode = st.selectbox("ε mode", ["scalar", "per-rule vector"])
    if eps_mode == "scalar":
        eps_scalar = st.number_input("ε (scalar)", min_value=0.0, value=0.0, step=0.1, help="ε=0 gives exact lexicographic order; >0 allows near-ties within ε-band.")
        eps = eps_scalar
    else:
        eps_vec = []
        for i in range(n_rules):
            eps_vec.append(st.number_input(f"ε for {rule_names[i]}", min_value=0.0, value=0.0, step=0.1, key=f"eps_{i}"))
        eps = eps_vec
    tol = st.number_input("Numerical tolerance (tol)", min_value=0.0, value=1e-9, step=1e-9, format="%.1e")

    st.markdown("---")
    st.header("2) Start/Goal")
    start_name = st.text_input("Start node label", value="S")
    goal_name  = st.text_input("Goal node label",  value="T")

st.header("3) Edges (edit below)")
if "edges_df" not in st.session_state or st.button("Reset edges table"):
    st.session_state.edges_df = df_edges_template(n_rules)
# Ensure columns match current n_rules
desired_cols = ["u","v"] + [f"c{i}" for i in range(n_rules)]
if list(st.session_state.edges_df.columns) != desired_cols:
    # Rebuild keeping any common columns
    df_old = st.session_state.edges_df
    new_df = pd.DataFrame(columns=desired_cols)
    for col in ["u","v"]:
        if col in df_old.columns: new_df[col] = df_old[col]
    for i in range(n_rules):
        c = f"c{i}"
        new_df[c] = df_old[c] if c in df_old.columns else 0.0
    st.session_state.edges_df = new_df

edges_df = st.data_editor(st.session_state.edges_df, use_container_width=True, num_rows="dynamic")

st.markdown("### 4) Build Rulebook")
try:
    layer_names = parse_layers_text(layers_text, rule_names)
    # Build Rule objects (functions won't be used by vector helpers; we keep indices consistent)
    rules = [Rule(name, lambda tau, i=i: tau[i] if i < len(tau) else math.inf) for i, name in enumerate(rule_names)]
    # Convert name-layers to Rule layers
    name_to_rule = {r.name: r for r in rules}
    layers_rules: List[List[Rule]] = [[name_to_rule[n] for n in layer] for layer in layer_names]
    preorder_pairs = layers_to_preorder_pairs(layers_rules, rules)
    rb = Rulebook(rules, preorder_pairs)
    st.success(f"Rulebook built with {len(rules)} rules and {len(rb.layers)} layer(s).")
except Exception as e:
    st.error(f"Rulebook error: {e}")
    rb = None

st.markdown("### 5) Compute Optimal Paths")
run = st.button("Run A*pex")
if run:
    try:
        G, name_to_id = to_graph(edges_df, n_rules)
        if start_name not in name_to_id or goal_name not in name_to_id:
            st.warning("Start or Goal node not present in the edges table. They must appear at least once in u or v.")
        elif rb is None:
            st.warning("Please fix the rulebook settings.")
        else:
            paths, costs, sol_vecs = solve_and_reconstruct_paths(G, start_name, goal_name, name_to_id, rb, eps=eps, tol=tol)
            if not sol_vecs:
                st.info("No solutions found (did A* terminate early?). Try adjusting edges or ε/tol.")
            else:
                st.subheader("Solution vectors (f = g + h; using zero heuristic)")
                st.dataframe(pd.DataFrame(sol_vecs, columns=[f"r:{nm}" for nm in rule_names]))

                if paths:
                    # Name mapping & DOT
                    name_of = id_to_name_map(name_to_id)
                    dot = dot_for_graph(G, paths, name_of, edges_df)
                    st.subheader("Graph (optimal path(s) highlighted)")
                    st.graphviz_chart(dot)

                    # List paths with colors
                    palette = ["red", "blue", "green", "orange", "purple", "brown", "teal", "gold", "magenta", "cyan"]
                    st.markdown("**Optimal path(s):**")
                    for i, (p, c) in enumerate(zip(paths, costs)):
                        col = palette[i % len(palette)]
                        names = " → ".join(name_of[n] for n in p)
                        st.write(f"- :{col}[{names}]  with cost {c}")
                else:
                    st.warning("Solved vectors returned, but no exact simple path matched by cost. (Possible if heuristic isn't zero or costs are large with rounding.)")

    except Exception as e:
        st.exception(e)

st.markdown("---")
st.caption("Tip: Use layers like `safety,time | comfort | money` to make lexicographic priorities explicit; within each layer, costs add up.")    
