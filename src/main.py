
#from IntervalAnalysis.src.mccormick.mccormick import *
from mccormick.mccormick import create_mc_tuple
from utils import *
import time
torch.set_default_dtype(torch.float64)
def constraints(x):

    c1 = 2*x[0] + 2*x[1] + x[9] + x[10] - 10

    c2 = 2*x[0] + 2*x[2] + x[9] + x[10] - 10

    c3 = 2*x[1] + 2*x[2] + x[10] + x[11] - 10

    c4 = -8*x[0] + x[9]

    c5 = -8*x[1] + x[10]

    c6 = -8*x[2] + x[11]

    c7 = -2*x[3] - x[4] + x[9]

    c8 = -2*x[5] - x[6] + x[10]

    c9 = -2*x[7] - x[8] + x[11]

    return [c1,c2,c3,c4,c5,c6,c7,c8,c9]

def g(x):
    return torch.stack(constraints(x))

def convergence_criterion(lower,upper,epsilon):

    if domain_diameter(lower,upper) < epsilon:

        return True
import torch
def convergence_criterion_bins(lower,upper,epsilon):
    diff = upper - lower
    if torch.all(diff < epsilon):
        return True

 



def rule_out_domains_derivatives(expr, vars, lower, upper, constraints, mins, maxes,var_to_constraints):
    '''
    Docstring for rule_out_domains_derivatives
    
    :param expr: Symbolic expression
    :param vars: Variables involved in the symbolic expression
    :param lower: current variable lower bounds
    :param upper: current variable upper bounds
    :param constraints: the same constraints used in the program.
    :param mins: box constraints general lower bound
    :param maxes: box constraints general upper bound
    :param var_to_constraints: a map (dict) that describes which variables are involved in which constraints.
    '''

    num_boxes = lower.shape[0]
    device = lower.device

    # Build interval tuple for all boxes
    L = create_tensor_tuple(lower, upper)

    # Evaluate constraints once: list length 9 of IntervalTensor-like
    consts = constraints(L)

    

    # Gradient interval functions
    _, grad_fns = sympy_grad_lambdas(expr, vars)

    prune = torch.zeros(num_boxes, dtype=torch.bool, device=device)

    for i, fn in enumerate(grad_fns):
        grad = fn(*L)
        if isinstance(grad, int):
            continue

        lb = grad.lower
        ub = grad.upper

        # derivative excludes 0
        deriv_nonzero = (lb > 0) | (ub < 0)

        # variable i interior w.r.t global bounds on that coordinate
        interior_i = (lower[:, i] > mins[i]) & (upper[:, i] < maxes[i])

        # slackness only for constraints involving variable i
        rel = var_to_constraints.get(i, [])
        if len(rel) == 0:
            # no inequality constraints involve x_i -> if it's interior, KKT doesn't need multipliers from g
            slack_i = torch.ones(num_boxes, dtype=torch.bool, device=device)
        else:
            slack_i = torch.ones(num_boxes, dtype=torch.bool, device=device)
            for k in rel:
                slack_i &= (consts[k].upper < 0)

        prune |= (slack_i & interior_i & deriv_nonzero)

    keep = ~prune
    return lower[keep], upper[keep]




def rule_out_domains_cost1(lower:torch.tensor,upper:torch.tensor,GUB: float,interval_cost) -> torch.tensor:
    
    costs = interval_cost(lower,upper)

    mask = costs <= GUB
    
    return lower[mask],upper[mask]


x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12,x13 = sp.symbols('x1 x2 x3 x4 x5 x6 x7 x8 x9 x10 x11 x12 x13', real=True)

x = (x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13)
    
f = (
            (5*(x1*x2*x3*x4) + 5*(x1**2*x2**2*x3**2*x4**2) - sp.log(x5*x13*x6*x7 * x8* x9 * x10 * x11 * x12))
        )
simple_func = (
            (5*(x1+x2+x3+x4) - 5*(x1**2 + x2**2 + x3**2 + x4**2) - (x5 + x13 + x6 + x7 + x8 + x9 + x10 + x11 + x12))
        )
quadri_func = (
            (5*(x1*x2*x3*x4) - 5*(x1**2*x2**2*x3**2*x4**2) - (x5*x13*x6*x7 * x8* x9 * x10 * x11 * x12))
        )
def simple_cost(x):
    return (5*(x[0]+x[1]+x[2]+x[3]) - 5*(x[0]**2+x[1]**2+x[2]**2+x[3]**2) - (x[4] + x[5] + x[6] + x[7] + x[8] + x[9] + x[10] + x[11] + x[12]))
def quadri_cost(x):
    return (5*(x[0]*x[1]*x[2]*x[3]) - 5*(x[0]**2*x[1]**2*x[2]**2*x[3]**2) - (x[4] * x[5] * x[6] * x[7] * x[8] * x[9] * x[10] * x[11] * x[12]))
def concave_cost(x):
    return (5*(x[0]*x[1]*x[2]*x[3]) + 5*(x[0]**2*x[1]**2*x[2]**2*x[3]**2) - torch.log(x[4] * x[5] * x[6] * x[7] * x[8] * x[9] * x[10] * x[11] * x[12]))

































def main_mc(X,sp_symbols,sp_function,interval_cost,constraint_map):



    GUB = torch.tensor(float("inf"))

    i = 0

    epsilon = 1e-4

    A,B = X.split_box_midpoint()

    mins,maxes = X.lower,X.upper

    converged = False

    start = time.time()

    A,B = rule_out_domains_cost(A,B,GUB,interval_cost)

    end = time.time()

    print(end - start)

    start = time.time()

    A,B = rule_out_domains_constraints(A,B,constraints)

    end = time.time()

    print(end - start)

    start = time.time()

    A,B = rule_out_domains_derivatives(sp_function,(sp_symbols),A,B,constraints,mins,maxes,constraint_map)
    
    end = time.time()

    print(end-start)

    while converged != True:

        x0 = (A + B)/2

        X2 = create_mc_tuple(A,B,x0)

        f1 = interval_cost(X2)

        LB,_ = f1.bound_over_box(x0_vec=x0, x_lo=A, x_hi=B)

        mask = torch.isfinite(LB)

        m,lind = LB[mask].min(dim = 0)

        index = torch.where(mask)[0][lind]

        var_bounds = IntervalTensor(A[index],B[index])

        mask = torch.ones((len(LB)),dtype = bool)

        local_min = feasibility_via_points(var_bounds, g,interval_cost,npoints = 4000)

        if(isinstance(local_min,int)):
            GUB = GUB




        

        else:
            if interval_cost(local_min) < GUB:

                GUB = interval_cost(local_min)
        mask[index] = False

        LB = LB[mask]

        A,B = A[mask],B[mask]

        mask = LB <= GUB
        
        A,B = A[mask],B[mask]

        new_A, new_B = var_bounds.split_box_midpoint()

        dL,dH = rule_out_domains_cost(new_A,new_B,GUB,interval_cost)

        dL2,dH2 = rule_out_domains_constraints(dL,dH,constraints)

        dlf,dhf = rule_out_domains_derivatives(f,(x),dL2,dH2,constraints,mins,maxes,constraint_map)

        A = torch.vstack((A,dlf))

        B = torch.vstack((B,dhf))

        i+= 1

        print(torch.abs(GUB - m)/torch.abs(GUB), GUB)

        #converged = convergence_criterion_bins(A,B,epsilon)
        converged = torch.abs(GUB - m)/torch.abs(GUB) < epsilon
        if converged:
            print("hi")
            print(A,B)
            #mask = LB <= GUB - 10*epsilon
            #A,B = A[mask], B[mask]
            C = IntervalTensor(A,B)
            U = C.union_interval()
            print(interval_cost(A.T),interval_cost(B.T))
            print(i)
            true_min = optim(interval_cost,g,U)
            print(interval_cost(true_min))
            
            return A,B
torch.use_deterministic_algorithms(True)
torch.manual_seed(0)
if __name__ == "__main__":

    X = IntervalTensor(torch.tensor([.2,.2,.2,.2,0,0,0,0,0,0,0,0,0.]),torch.tensor([1.,1,1,1,1,1,1,1,1,7,7,7,1]))

    var_to_constraints = {
        0: [0, 1, 3],        # x0 in c1,c2,c4
        1: [0, 2, 4],        # x1 in c1,c3,c5
        2: [1, 2, 5],        # x2 in c2,c3,c6
        3: [6],              # x3 in c7
        4: [6],              # x4 in c7
        5: [7],              # x5 in c8
        6: [7],              # x6 in c8
        7: [8],              # x7 in c9
        8: [8],              # x8 in c9
        9: [0, 1, 3, 6],     # x9 in c1,c2,c4,c7
        10:[0, 1, 2, 4, 7],  # x10 in c1,c2,c3,c5,c8
        11:[2, 5, 8],        # x11 in c3,c6,c9
        12: [],              # x12 in no constraints
    }

    main_mc(X = X,sp_symbols = x,sp_function = f,interval_cost = concave_cost,constraint_map=var_to_constraints)
    main_mc(X = X,sp_symbols = x,sp_function = simple_func,interval_cost = simple_cost,constraint_map=var_to_constraints)
    main_mc(X = X,sp_symbols = x,sp_function = quadri_func,interval_cost = quadri_cost,constraint_map = var_to_constraints)
