from utils import *

from optimizer.optimization_loop import *

torch.use_deterministic_algorithms(True)

torch.manual_seed(0)

torch.set_default_dtype(torch.float64)

torch.set_printoptions(precision = 16)

torch.mps.manual_seed(seed = 0)

from tdb import *

torch.backends.cudnn.deterministic=True

tdb_path = "/Users/kittan/optim/IntervalAnalysis/src/CrFe_Jacob.tdb"

components = ["CR", "FE", "VA"]
phases = ["FCC_A1", "BCC_A2"]
X_target = {"CR": 0.2}  # in a binary, specify one X is typical; the other is implied

T = 500.0

P = 1.0

N_total = 1.0

problem = CalphadGibbsProblem(tdb_path, components, phases, dependent_component=None)


G,*_ = problem.gibbs_energy_python_fixedTP(T,P,X_target,N_total,eliminate_constraints=True)

G_sym, G_symbols, G_symbol_order = problem.gibbs_energy_sympy_fixedTP(T, P, X_target, N_total)


X = IntervalTensor(torch.tensor([0,0,0]),torch.tensor([1,1,1]))

#X = IntervalTensor(torch.tensor([.4,0]).reshape(1,-1),torch.tensor([1,.4 - 1e-16]).reshape(1,-1))
symbols = (G_symbols)
b = sp.Symbol('BCC_A20FE')
f = sp.Symbol('FCC_A10FE')
function = G_sym
#print(len(symbols))
#print(symbols)
#print( '\n', G_sym)
cost = G
#expr2 = sp.together(G_sym, deep=True)
print(G_symbols)
eq_exprs, symbols, eq_names, n_exprs = problem._build_equality_constraints_sympy_fixedTP(T,P,X_target,N_total)

#print(eq_exprs,symbols,eq_names,n_exprs)
#print(G_sym)
print(problem.deferred_constraints)
print(problem._deferred_constraint_targets)
constraints_eq = problem.deferred_constraints
print(constraints_eq)
# Convert equalities c(x)=0 into inequalities encoding |c(x)| <= eps_c:
#   c - eps_c <= 0
#  -c - eps_c <= 0
constraint_eps = 1e-16
constraint_exprs: list[sp.Expr] = []
for c in constraints_eq:
    constraint_exprs.append(sp.simplify(c - constraint_eps))
    constraint_exprs.append(sp.simplify(-c - constraint_eps))
print(constraint_exprs)
constraint_fns = [
    problem._compile_scalar_from_sympy(expr, G_symbols)
    for expr in constraint_exprs
]
print(constraint_fns)
def constraints_(x):
    return [fn(x) for fn in constraint_fns]

var_to_constraints = {}
for i, s in enumerate(G_symbols):
    var_to_constraints[i] = [
        j for j, cexpr in enumerate(constraint_exprs) if s in cexpr.free_symbols
    ]
#lim_diag = sp.limit(expr2, f,b)   # may still be heavy, but far less than simplify(expr)
#print(lim_diag)
#print(lim_diag.subs({b:.5,f:.5}))
#lim_diag_2 = sp.limit(expr2,b,f)
#print(lim_diag_2)
#print(lim_diag_2.subs({b:.5,f:.5}))
#tensor([0.0742192781961346, 0.0703111644134815])
constraint_map = var_to_constraints

optimizer_rule = ""

convergence_criterion = ""

epsilon = 1e-3


# L = IntervalTensor(torch.zeros(1,3),.5*torch.ones(1,3))
# L = create_tensor_tuple(L.lower,L.upper)
# print(G(torch.tensor([0.1,0.2,0.3])))


max_constraint_violation = 5e-17
split_points = 100

params = dict(X = X,
              symbols = G_symbols,
              function = function,
              constraints = constraints_,
              cost = cost,
              constraint_map = constraint_map,
              optimizer_rule = optimizer_rule,
              convergence_criterion = convergence_criterion,
              epsilon = epsilon,
              max_constraint_violation = max_constraint_violation,
              split_points = split_points)


#tensor([0.0683595780538461, 0.0673827304101361])


if __name__ == "__main__":

    X = params["X"]

    symbols = params["symbols"]

    function = params["function"]

    constraints = params["constraints"]

    cost = params["cost"]

    constraint_map = params["constraint_map"]

    optimizer_rule = params["optimizer_rule"]

    convergence_criterion = params["convergence_criterion"]

    epsilon = params["epsilon"]

    max_constraint_violation = params["max_constraint_violation"]
    split_points = params["split_points"]




    optimize(X = X,sp_symbols = symbols,sp_function = function,interval_cost = cost,constraints = constraints,constraint_map = constraint_map,optimizer_rule=optimizer_rule,convergence_criterion=convergence_criterion,epsilon = epsilon,max_constraint_violation = max_constraint_violation,split_points = split_points)
