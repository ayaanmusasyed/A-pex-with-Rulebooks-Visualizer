# Tests for vector helper functions 

from rulebook import Rule, Rulebook
from vector_helpers import x_eps_dominates_y_vector, tr_vector, sh_vector

# 3 rules: r1 highest, r2/r3 lower (no order between them)
r1 = Rule("r1", lambda t: t[0])
r2 = Rule("r2", lambda t: t[1])
r3 = Rule("r3", lambda t: t[2])

# preorder: r1 <= r2 and r1 <= r3  (r1 higher priority)
rb = Rulebook([r1, r2, r3], preorder_rs=[(r1, r2), (r1, r3)])

x = [6.0, 6.0, 6.0]
y = [6.1, 1.0, 1.0]

# With eps=0.1, r1(x)=6 ≤ (1+0.1)*r1(y)=6.71, but x is much worse on r2,r3.
# Since r1 is approx-tied, lower layers can matter ⇒ x NOT <=_eps y
print(x_eps_dominates_y_vector(rb, x, y, eps=0.1))  # expect False