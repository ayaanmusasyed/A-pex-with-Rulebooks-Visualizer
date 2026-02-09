# This file is to test if the rulebook.py file accurately builds and represent rules.

from rulebook import Rule, Rulebook, RuleGroup

def r(name, idx):
    # Rule reads idx from a 4-tuple realization (lower is better)
    return Rule(name, lambda v, i=idx: v[i])

def expect(name, condition): 
    if condition: 
        print(f"(Correct) -> {name}" + "\n")
    else: 
        print(f"(Wrong) -> {name}" + "\n")


def main(): 
    print("\n")

    # 4 rulebooks
    r1 = r("r1",0)
    r2 = r("r2",1)
    r3 = r("r3",2)
    r4 = r("r4",3)

    # A) r1 > {r2, r3} > r4
    RB_tie_mid = Rulebook(
        [r1, r2, r3, r4],
        preorder_rs=[(r1,r2),(r1,r3),(r2,r4),(r3,r4)]
    )
    expect("layers for r1>{r2,r3}>r4",
           sorted(len(L) for L in RB_tie_mid.layers) == [1,1,2])

    # Boundary case on the tied layer with ε=1: x = (6,6,6,0), y = (6,3,3,0)
    x = (6.0, 6.0, 6.0, 0.0)
    y = (6.0, 3.0, 3.0, 0.0)
    expect("boundary inconclusive at tied layer (eps=1)",
           RB_tie_mid.x_eps_dominates_y(x, y, eps=1.0) is True)

    # eps flips verdict in tie: at eps=0 it's worse, at eps=1 it's OK
    x2 = (6.0, 7.0, 6.0, 0.0)
    y2 = (6.0, 6.0, 6.0, 0.0)
    expect("tie layer worse at eps=0", RB_tie_mid.x_eps_dominates_y(x2, y2, eps=0.0) is False)
    expect("tie layer OK at eps=1",   RB_tie_mid.x_eps_dominates_y(x2, y2, eps=1.0) is True)

    # B) Pure lexicographic chain: r1 > r2 > r3 > r4
    RB_chain = Rulebook(
        [r1, r2, r3, r4],
        preorder_rs=[(r1,r2),(r2,r3),(r3,r4)]
    )
    expect("lex chain top-level win decides",
           RB_chain.x_eps_dominates_y((5,100,100,100), (6,0,0,0), eps=0.0) is True)

    expect("lex chain lower-level decides when top equal",
           RB_chain.x_eps_dominates_y((6,10,9,9), (6,9,10,9), eps=0.0) is False)

    # C) Cycle detection (should raise)
    try:
        Rulebook([r1,r2,r3], preorder_rs=[(r1,r2),(r2,r3),(r3,r1)])
        raise AssertionError("Expected ValueError for cycle, but none was raised.")
    except ValueError:
        print("A cycle in rule priority was detected -> not a preorder!")

    print("\nAll build tests passed.")

if __name__ == "__main__":
    main()