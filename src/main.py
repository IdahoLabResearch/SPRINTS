
from utils import *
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

    g1 = 2*x[0] + 2*x[1] + x[9]  + x[10] - 10

    g2 = 2*x[0] + 2*x[2] + x[9]  + x[10] - 10

    g3 = 2*x[1] + 2*x[2] + x[10] + x[11] - 10

    g4 = -8*x[0] + x[9]

    g5 = -8*x[1] + x[10]

    g6 = -8*x[2] + x[11]

    g7 = -2*x[3] - x[4] + x[9]

    g8 = -2*x[5] - x[6] + x[10]

    g9 = -2*x[7] - x[8] + x[11]

    return torch.stack([g1, g2, g3, g4, g5, g6, g7, g8, g9])

def convergence_criterion(lower,upper,epsilon):

    if domain_diameter(lower,upper) < epsilon:

        return True
import torch


 



def rule_out_domains_derivatives(expr, vars, lower, upper, constraints, mins, maxes):

    num_boxes = lower.shape[0]
    device = lower.device

    # Build interval tuple for all boxes
    L = create_tensor_tuple(lower, upper)

    # Evaluate constraints once: list length 9 of IntervalTensor-like
    consts = constraints(L)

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
        12: [],              # x12 in no constraints (based on your constraints list)
    }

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

    #L = create_tensor_tuple(lower,upper)
    
    costs = interval_cost(lower,upper)

    mask = costs <= GUB
    
    return lower[mask],upper[mask]

def main(X:IntervalTensor) -> "float":
    A1 = torch.tensor([
    # x0  x1  x2  x3  x4  x5  x6  x7  x8  x9  x10 x11
    [ 2,  2,  0,  0,  0,  0,  0,  0,  0,  1,  1,  0,0],  # g1
    [ 2,  0,  2,  0,  0,  0,  0,  0,  0,  1,  1,  0,0],  # g2
    [ 0,  2,  2,  0,  0,  0,  0,  0,  0,  0,  1,  1,0],  # g3
    [-8,  0,  0,  0,  0,  0,  0,  0,  0,  1,  0,  0,0],  # g4
    [ 0, -8,  0,  0,  0,  0,  0,  0,  0,  0,  1,  0,0],  # g5
    [ 0,  0, -8,  0,  0,  0,  0,  0,  0,  0,  0,  1,0],  # g6
    [ 0,  0,  0, -2, -1,  0,  0,  0,  0,  1,  0,  0,0],  # g7
    [ 0,  0,  0,  0,  0, -2, -1,  0,  0,  0,  1,  0,0],  # g8
    [ 0,  0,  0,  0,  0,  0,  0, -2, -1,  0,  0,  1,0],  # g9
])

    b = torch.tensor([
        10,  # g1
        10,  # g2
        10,  # g3
        0,  # g4
        0,  # g5
        0,  # g6
        0,  # g7
        0,  # g8
        0,  # g9
    ])
    x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12,x13 = sp.symbols('x1 x2 x3 x4 x5 x6 x7 x8 x9 x10 x11 x12 x13', real=True)

    x = (x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13)
    
    f = (
            (5*(x1 + x2 + x3 + x4) - 5*(x1**2 + x2**2 + x3**2 + x4**2) - (x5 + x13 + x6 + x7 + x8+ x9 + x10 + x11 + x12))
        )


    GUB = torch.tensor([-0.])
    lowest_gub = 1e20
    i = 0
    eps = 1e-6
    _,_,A,B,_,_ = tighten_bounds_by_feasibility(A1,b,X.lower,X.upper,)

    X = IntervalTensor(torch.tensor(A),torch.tensor(B))

    A,B = X.split_box_onedim()

    mins,maxes = X.lower,X.upper

    converged = False
    
    A,B = rule_out_domains_cost(A,B,GUB,interval_cost)
    A,B = rule_out_domains_constraints(A,B,constraints)
    A,B = rule_out_domains_derivatives(f,(x),A,B,constraints,mins,maxes)

    while converged != True:

        tensors = create_tensor_tuple(A,B)

        #costvec = structural_objective_lb(A,B)

        costvec = interval_cost(tensors)
        lower = costvec.lower
        mask = torch.isfinite(lower)

        _,lind = lower[mask].min(dim = 0)

        index = torch.where(mask)[0][lind]

        var_bounds = IntervalTensor(A[index],B[index])

        mask = torch.ones((len(lower)),dtype = bool)

        mask[index] = False

        lower = lower[mask]

        A,B = A[mask],B[mask]

        #local_min = optim(interval_cost,g,var_bounds)

        local_min = feasibility_via_points(var_bounds,g,npoints = 800)
        

        if(isinstance(local_min,int)):

            print("not feasible")
            continue
        
        elif torch.any(torch.tensor(g(local_min)) > 0):

            print("not feasible by optimizer")
            try:
                lb = np.asarray(var_bounds.lower)
                ub = np.asarray(var_bounds.upper)
                x_feas = find_feasible_point(A,b,lb, ub, tol=1e-8, verbose=True)
                #print("Feasible x:", x_feas)
                res = optim(interval_cost,g,var_bounds,init_guess = x_feas)
                #print(torch.any(torch.tensor(g(res)) > 0))
                if(interval_cost(res) < GUB):
                    GUB = interval_cost(res)
            except ValueError as e:
                print("Feasibility failed:", e)
        else:
            if interval_cost(local_min) < GUB:
                ##print(interval_cost(local_min))
                GUB = interval_cost(local_min)
        mask = lower <= GUB
        print(g(local_min),local_min)
        # if torch.abs(lowest_gub - interval_cost(local_min)) < eps:
        #     converged = True
        #     return local_min
        if GUB < lowest_gub:
            lowest_gub = GUB
        
        A,B = A[mask],B[mask]

        new_A, new_B = var_bounds.split_box_onedim()

        dL,dH = rule_out_domains_cost(new_A,new_B,GUB,interval_cost)

        dL2,dH2 = rule_out_domains_constraints(dL,dH,constraints)

        dlf,dhf = rule_out_domains_derivatives(f,(x),dL2,dH2,constraints,mins,maxes)

        A = torch.vstack((A,dlf))

        B = torch.vstack((B,dhf))

        i+= 1

        converged = domain_diameter(A,B,.001)
        print(A,B,GUB, f"iteration {i} complete", len(A))
        if converged:
            print("hi")
            return A,B
from mccormick import *
def main_mc(X):
    A1 = torch.tensor([
    # x0  x1  x2  x3  x4  x5  x6  x7  x8  x9  x10 x11
    [ 2,  2,  0,  0,  0,  0,  0,  0,  0,  1,  1,  0,0],  # g1
    [ 2,  0,  2,  0,  0,  0,  0,  0,  0,  1,  1,  0,0],  # g2
    [ 0,  2,  2,  0,  0,  0,  0,  0,  0,  0,  1,  1,0],  # g3
    [-8,  0,  0,  0,  0,  0,  0,  0,  0,  1,  0,  0,0],  # g4
    [ 0, -8,  0,  0,  0,  0,  0,  0,  0,  0,  1,  0,0],  # g5
    [ 0,  0, -8,  0,  0,  0,  0,  0,  0,  0,  0,  1,0],  # g6
    [ 0,  0,  0, -2, -1,  0,  0,  0,  0,  1,  0,  0,0],  # g7
    [ 0,  0,  0,  0,  0, -2, -1,  0,  0,  0,  1,  0,0],  # g8
    [ 0,  0,  0,  0,  0,  0,  0, -2, -1,  0,  0,  1,0],  # g9
])

    b = torch.tensor([
        10,  # g1
        10,  # g2
        10,  # g3
        0,  # g4
        0,  # g5
        0,  # g6
        0,  # g7
        0,  # g8
        0,  # g9
    ])
    x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12,x13 = sp.symbols('x1 x2 x3 x4 x5 x6 x7 x8 x9 x10 x11 x12 x13', real=True)

    x = (x1, x2, x3, x4, x5, x6, x7, x8, x9, x10, x11, x12, x13)
    
    f = (
            (5*(x1*x2*x3*x4) + 5*(x1**2*x2**2*x3**2*x4**2) - sp.log(x5*x13*x6*x7 * x8* x9 * x10 * x11 * x12))
        )


    GUB = torch.tensor([0])
    lowest_gub = 1e20
    i = 0
    eps = 1e-6
    # _,_,A,B,_,_ = tighten_bounds_by_feasibility(A1,b,X.lower,X.upper,)

    # X = IntervalTensor(torch.tensor(A),torch.tensor(B))

    A,B = X.split_box_midpoint()
    print(A)
    mins,maxes = X.lower,X.upper

    converged = False
    
    A,B = rule_out_domains_cost(A,B,GUB,interval_cost)
    A,B = rule_out_domains_constraints(A,B,constraints)
    A,B = rule_out_domains_derivatives(f,(x),A,B,constraints,mins,maxes)
    print(A)
    while converged != True:
        x0 = (A + B)/2
        X2 = create_mc_tuple(A,B,x0)
        #print(torch.log(X2[0] + X2[1] + X2[2] + X2[3]))
        f1 = (5*(X2[0]*X2[1]*X2[2]*X2[3])
         + 5*(X2[0]**2*X2[1]**2*X2[2]**2*X2[3]**2)
         - torch.log(X2[4] * X2[5] * X2[6] *X2[7] * X2[8] * X2[9] * X2[10] * X2[11] * X2[12]))
        #costvec = structural_objective_lb(A,B)

        LB,_ = f1.bound_over_box(x0_vec=x0, x_lo=A, x_hi=B)
        #print(LB)
        #break
        lower = LB
        mask = torch.isfinite(lower)

        _,lind = lower[mask].min(dim = 0)

        index = torch.where(mask)[0][lind]
        print(torch.abs(GUB - lower[index]))
        var_bounds = IntervalTensor(A[index],B[index])

        mask = torch.ones((len(lower)),dtype = bool)

        mask[index] = False

        lower = lower[mask]

        A,B = A[mask],B[mask]

        #local_min = optim(interval_cost,g,var_bounds)

        local_min = feasibility_via_points(var_bounds,g,npoints = 400000)
        

        if(isinstance(local_min,int)):

            print("not feasible")
            continue
        
        elif torch.any(torch.tensor(g(local_min)) > 0):

            print("not feasible by optimizer")
            try:
                lb = np.asarray(var_bounds.lower)
                ub = np.asarray(var_bounds.upper)
                x_feas = find_feasible_point(A,b,lb, ub, tol=1e-8, verbose=True)
                #print("Feasible x:", x_feas)
                res = optim(interval_cost,g,var_bounds,init_guess = x_feas)
                #print(torch.any(torch.tensor(g(res)) > 0))
                if(interval_cost(res) < GUB):
                    GUB = interval_cost(res)
            except ValueError as e:
                print("Feasibility failed:", e)
        else:
            if interval_cost(local_min) < GUB:
                ##print(interval_cost(local_min))
                GUB = interval_cost(local_min)
        mask = lower <= GUB
        #print(g(local_min),local_min)
        # if torch.abs(lowest_gub - interval_cost(local_min)) < eps:
        #     converged = True
        #     return local_min
        if GUB < lowest_gub:
            lowest_gub = GUB
        
        A,B = A[mask],B[mask]

        new_A, new_B = var_bounds.split_box_onedim()

        dL,dH = rule_out_domains_cost(new_A,new_B,GUB,interval_cost)

        dL2,dH2 = rule_out_domains_constraints(dL,dH,constraints)

        dlf,dhf = rule_out_domains_derivatives(f,(x),dL2,dH2,constraints,mins,maxes)

        A = torch.vstack((A,dlf))

        B = torch.vstack((B,dhf))

        i+= 1

        converged = domain_diameter(A,B,.001)
        #print(GUB, f"iteration {i} complete", len(A))
        if converged:
            print("hi")
            print(A,B)
            print(A.shape,B.shape)
            print(interval_cost(A.T),interval_cost(B.T))
            return A,B
if __name__ == "__main__":

    X = IntervalTensor(torch.tensor([.2,.2,.2,.2,0,0,0,0,0,0,0,0,0.]),torch.tensor([1.,1,1,1,1,1,1,1,1,100,100,100,1]))

    #main(X = X)
    main_mc(X = X)




































    # def return_min_and_max(f: Callable,g:Callable,bounds: IntervalTensor,n_var,n_consts,init_guess):
#     #init_guess = torch.mean(bounds.packed(),axis = 1)
#     #
#     lam = torch.zeros(size = (n_consts,),dtype = torch.float64)
#     x = init_guess.clone().detach().requires_grad_()
#     #
#     tol = 1e-5
#     eps = 100
#     nits = 1
#     it = 0
#     ##print(len(constraints(*init_guess)))
#     while it < nits:
       
#         L = f(x) + lam @ g(x)
#         grad_x = torch.autograd.grad(L, x, create_graph=True)[0]
#         H = torch.autograd.functional.hessian(lambda x_: f(x_) + lam @ g(x_), x)
#         J = torch.autograd.functional.jacobian(g, x)
#         ##print(H,J)
#         KKT = torch.zeros(n_var + n_consts, n_var + n_consts)
#         KKT[:n_var, :n_var] = H
#         KKT[:n_var, n_var:] = J.T
#         KKT[n_var:, :n_var] = J
#         rhs = torch.cat([-grad_x.detach(),-g(x).detach()])
#         delta,*_ = torch.linalg.lstsq(KKT, rhs)
#         eps = torch.linalg.norm(-g(x).detach())
#         dx = delta[:n_var]
#         dlam = delta[n_var:]
#         alpha = 1
#         new_x = x + alpha*dx
#         ##print(g(new_x))
#         # while not torch.all(g(new_x) <= 0.):
#         #     alpha *= .8
#         #     #print(g(new_x))
#         #     new_x = x + alpha*dx
#         for i in range(5):
#             ##print( dx*alpha )
#             if torch.all(g(new_x) <= 0.):
#                 break
#             else:
#                 alpha *= .8
                
#                 new_x = x + alpha*dx
#         #break
#         x = new_x

#         lam = lam + dlam
#         it += 1
#         ##print(g(x))
#         ##print(x + dx)
#         ##print(lam + dlam)
#         #if eps < tol:

#             ##print("Converged!", x, lam)
#     return x
# def optim_feasible(f,constraints,bounds):

#     rho = 1

#     b = bounds.packed()

#     int_midpoint = torch.mean(b,axis = 1)

#     x = int_midpoint.detach().clone()

#     x.requires_grad_()

#     lam = torch.ones((9,))

#     x_l=bounds.lower

#     x_u=bounds.upper

#     optimizer=LBFGSB([x],lower_bound=x_l, upper_bound=x_u, history_size=4, max_iter=5, batch_mode=True,cost_use_gradient=True)

#     for ci in range(1):

#         def closure():

#             optimizer.zero_grad()

#             loss = torch.sum(constraints(x)) + torch.sum(torch.max(torch.zeros((9,)),constraints(x)**2))*rho/2 

#             loss.backward()

#             return loss

#         optimizer.step(closure)

#     return x.detach().clone()
  # tl = .9*torch.tensor([1,1,1,1,1,1,1,1,1,3,3,3,1])
    # tu = torch.tensor([1,1,1,1,1,1,1,1,1,3.5,3.5,3.5,1])
    # test_interval_cost(tl,tu)
    # test_constraint_rule_out(tl,tu)
    # test_domain_derivative_rule_out(f,x,tl,tu,constraints,torch.tensor([1,1,1,1,1,1,1,1,1,3,3,3,1]),torch.tensor([0,0,0,0,0,0,0,0,0,0,0,0,0.]),torch.tensor([1.,1,1,1,1,1,1,1,1,5,5,5,1]))
    #A = A.reshape(1,13)

    #B = B.reshape(1,13)


# def solve_convex_program(constraints,bounds):

#     rho = 1

#     b = bounds.packed()

#     int_midpoint = torch.mean(b,axis = 1)

#     x = int_midpoint.detach().clone()

#     x.requires_grad_()

#     lam = torch.ones((9,))

#     x_l=bounds.lower

#     x_u=bounds.upper

#     optimizer=LBFGSB([x],lower_bound=x_l, upper_bound=x_u, history_size=400, max_iter=500, batch_mode=True,cost_use_gradient=True)

#     for ci in range(1000):

#         def closure():

#             optimizer.zero_grad()

#             loss = .5*(torch.relu(constraints(x)) @ torch.relu(constraints(x)))


#             loss.backward()

#             return loss

#         optimizer.step(closure)

#     return x.detach().clone()
def g_x(x):

    g1 = 2*x[0] + 2*x[1] + x[9]  + x[10] - 10

    g2 = 2*x[0] + 2*x[2] + x[9]  + x[10] - 10

    g3 = 2*x[1] + 2*x[2] + x[10] + x[11] - 10

    g4 = -8*x[0] + x[9]

    g5 = -8*x[1] + x[10]

    g6 = -8*x[2] + x[11]

    g7 = -2*x[3] - x[4] + x[9]

    g8 = -2*x[5] - x[6] + x[10]

    g9 = -2*x[7] - x[8] + x[11]

    def bound_constraints(x):

        constraints = []

        constraints.append(0.0 <= x[0:9])     # x >= 0  →  0 - x <= 0

        constraints.append(x[0:9] - 1.0)     # x <= 1  →  x - 1 <= 0

        # x[9:12] in [0, 100]
        constraints.append(0.0 - x[9:12])    # x >= 0

        constraints.append(x[9:12] - 100.0)  # x <= 100

        # x[12] in [0, 1]
        constraints.append(0.0 - x[12:13])   # keep shape consistent

        constraints.append(x[12:13] - 1.0)

        return constraints
    
    constraints = bound_constraints(x)

    return [g1,g2,g3,g4,g5,g6,g7,g8,g9] + constraints

# def bounds_vars(x,variable_bounds):

#     return variable_bounds.lower - x, x - variable_bounds.upper
# def bounded_vars(lower,upper,x):

#     return lower + (upper - lower)*torch.sigmoid(x)
# def test_interval_cost(lower,upper,):
#     lower = lower.reshape(1,13)
#     upper = upper.reshape(1,13)
#     L = create_tensor_tuple(lower,upper)
#     costvec = interval_cost(L)
#     ##print(costvec)
#     assert costvec.lower < 0
# # def test_constraint_rule_out(lower,upper):
# #     lower = lower.reshape(1,13)
# #     upper = upper.reshape(1,13)
# #     x,y = rule_out_domains_constraints(lower,upper,constraints)
# #     ##print(x,y)
# #     assert len(x) > 0
# #     assert len(y) > 0
# def test_domain_derivative_rule_out(expr,vars,lower,upper,constraints,x,mins,maxes):
#     lower = lower.reshape(1,13)
#     upper = upper.reshape(1,13)
#     x1,y = rule_out_domains_derivatives(expr,vars,lower,upper,constraints,x,mins,maxes)
#     ##print(x1,y)
#     assert len(x1) > 0
#     assert len(y) > 0





def cost(x1,x2,x3,x4,x5,x6,x7,x8,x9,x10,x11,x12,x13):
    MF1 = (2*x1 + 50*x5/3 + x7 + 10*x9/7 + x11 + x13 + 20000)/(2*x1 + x3 + 50*x5/3 + x7 + 10*x9/7 + x11 + x13 + 20000)
    MF2 = ( 50*x5/3 + 10*x9/7 + x11 + x13 + 20000) / (50*x5/3 + x7 + 10*x9/7 + x11 + x13 + 20000)
    MF3 = (10*x9/7 + x13 + 20000)/(10*x9/7 + x11 + x13 + 20000)
    cost1 = MF1**-1.5935*185214*x1**.3322*x3**.2362*x4**.1079*5**.1616*10**-5.1 + (.2085*(.2*x2/10**3) + 2.509*(.2*x2/10**3)**.736 + .9744*(.2*x2/10**3)**-.229)*50**.93
    cost2 = MF2**-1.5935*185214*x5**.3322*x7**.2362*x8**.1079*5**.1616*10**-5.1 + ((.2085*(.2*x6/10**3) + 2.509*(.2*x6/10**3)**.736 + .9744*(.2*x6/10**3)**-.229)*50**.93)
    cost3 = MF3**-1.5935*185214*x9**.3322*x11**.2362*(x12**.1079)*10**-5.1 + ((.0705*(x10/10**2) - .1807*((x10/10**2)**-1.33) + 166.87*((x10/10**2)**.498))*10**-.07)
    costin = (15822*(x13*10**3)**.786)*(10**-5.1)
    costlau = 85*(3*(x3 + x7 + x11)/1000)**.460
    return cost1 + cost2 + cost3 + costin + costlau

def interval_cost_2(x):
    return cost(
        x[0], x[1], x[2], x[3], x[4],
        x[5], x[6], x[7], x[8], x[9],
        x[10], x[11], x[12]
    )
def evaluate_constraints(x1,x2,x3,x4,x5,x6,x7,x8,x9,x10,x11,x12,x13):
    def constraint1(x1,x3):
        return 24*x1 - x3 
    def constraint2(x1,x3):
        return x3 - 32*x1
    def constraint3(x2,x3):
        return 240 - 200*x2/x3 
    def constraint4(x2,x3):
        return 200*x2/x3 - 320 
    def constraint5(x1,x2,x3,x5,x7,x9,x11,x13):
        return .2 - x2/(2*x1 + x3 + 50*x5/3 + x7 + 10*x9/7 + x11 + x13 + 20000)
    def constraint6(x1,x2,x3,x5,x7,x9,x11,x13):
       return  (x2/(2*x1 + x3 + 50*x5/3 + x7 + 10*x9/7 + x11 + x13 + 20000)) - 5
    def constraint7(x5,x7):
        return 50*x5/3 - x7
    def constraint8(x6,x7):
        return 240 - 250*x6/x7
    def constraint9(x6,x7):
        return 250*x6/x7 - 310
    def constraint10(x9,x11):
        return 10*x9 - x11
    def constraint11(x9,x11):
        return x11 - 90*x9/7
    def constraint12(x10,x11):
        return 300 - 300*x10/x11
    def constraint13(x10,x11):
        return 300*x10/x11 - 375
    ##print(constraint1(x1,x3))
    eval_list = torch.stack([constraint1(x1,x3),constraint2(x1,x3),constraint3(x2,x3),constraint4(x2,x3),constraint5(x1,x2,x3,x5,x7,x9,x11,x13),constraint6(x1,x2,x3,x5,x7,x9,x11,x13),constraint7(x5,x7),constraint8(x6,x7),constraint9(x6,x7),constraint10(x9,x11),constraint11(x9,x11),constraint12(x10,x11),constraint13(x10,x11)])
    return eval_list
def g2(x1,x2,x3,x4,x5,x6,x7,x8,x9,x10,x11,x12,x13):
    def constraint1(x1,x3):
        return 24*x1 - x3 
    def constraint2(x1,x3):
        return x3 - 32*x1 
    def constraint3(x2,x3):
        return 240 - 200*x2/x3 
    def constraint4(x2,x3):
        return 200*x2/x3 - 320 
    def constraint5(x1,x2,x3,x5,x7,x9,x11,x13):
        return .2 - (x2/(2*x1 + x3 + 50*x5/3 + x7 + 10*x9/7 + x11 + x13 + 20000))
    def constraint6(x1,x2,x3,x5,x7,x9,x11,x13):
       return  (x2/(2*x1 + x3 + 50*x5/3 + x7 + 10*x9/7 + x11 + x13 + 20000)) - 5 
    def constraint7(x5,x7):
        return 50*x5/3 - x7 
    def constraint8(x6,x7):
        return 240 - 250*x6/x7 
    def constraint9(x6,x7):
        return 250*x6/x7 - 310 
    def constraint10(x9,x11):
        return 10*x9 - x11 
    def constraint11(x9,x11):
        return x11 - 90*x9/7 
    def constraint12(x10,x11):
        return 300 - 300*x10/x11 
    def constraint13(x10,x11):
        return 300*x10/x11 - 375
    eval_list = [constraint1(x1,x3),constraint2(x1,x3),constraint3(x2,x3),constraint4(x2,x3),constraint5(x1,x2,x3,x5,x7,x9,x11,x13),constraint6(x1,x2,x3,x5,x7,x9,x11,x13),constraint7(x5,x7),constraint8(x6,x7),constraint9(x6,x7),constraint10(x9,x11),constraint11(x9,x11),constraint12(x10,x11),constraint13(x10,x11)]
    return eval_list
def g2_v(x):
    return g2(
        x[0], x[1], x[2], x[3], x[4],
        x[5], x[6], x[7], x[8], x[9],
        x[10], x[11], x[12]
    )
def ev_x(x):
    return evaluate_constraints(
        x[0], x[1], x[2], x[3], x[4],
        x[5], x[6], x[7], x[8], x[9],
        x[10], x[11], x[12]
    )

