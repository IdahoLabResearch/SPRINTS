from mccormick.mccormick import create_mc_tuple
from utils import *
def optimize(X,sp_symbols,sp_function,interval_cost,constraints,constraint_map,optimizer_rule = 'points',convergence_criterion = 'GUB',epsilon = 1e-4,max_constraint_violation = 0):
    def g(x):
        return torch.stack(constraints(x))


    GUB = torch.tensor(float("inf"))

    i = 0

    A,B = X.split_box_midpoint()

    mins,maxes = X.lower,X.upper

    converged = False

    A,B = rule_out_domains_cost(A,B,GUB,interval_cost)


    A,B = rule_out_domains_constraints(A,B,constraints)


    A,B = rule_out_domains_derivatives(sp_function,(sp_symbols),A,B,constraints,mins,maxes,constraint_map)
    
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

        if optimizer_rule == "points":

            local_min = feasibility_via_points(var_bounds, g,interval_cost,npoints = 4000)

        else:

            local_min = optim(interval_cost,g,var_bounds)

        if(isinstance(local_min,int)):

            GUB = GUB

        else:

            if interval_cost(local_min) < GUB:

                GUB = interval_cost(local_min)
                current_place = local_min
        mask[index] = False

        LB = LB[mask]

        A,B = A[mask],B[mask]

        mask = LB <= GUB
        
        A,B = A[mask],B[mask]

        new_A, new_B = var_bounds.split_box_multidim(n = 5)

        dL,dH = rule_out_domains_cost(new_A,new_B,GUB,interval_cost)

        dL2,dH2 = rule_out_domains_constraints(dL,dH,constraints)

        dlf,dhf = rule_out_domains_derivatives(sp_function,sp_symbols,dL2,dH2,constraints,mins,maxes,constraint_map)

        A = torch.vstack((A,dlf))

        B = torch.vstack((B,dhf))

        i+= 1

        if convergence_criterion == 'GUB':

            converged = torch.abs(GUB - m)/torch.abs(GUB) < epsilon

        else:

            converged = convergence_diameter(A,B,epsilon)

        if converged:

            C = IntervalTensor(A,B)

            U = C.union_interval()

            true_min = optim(interval_cost,g,U)

            if torch.any(g(true_min) > max_constraint_violation):

                return current_place,interval_cost(current_place)
            
            return true_min,interval_cost(true_min)
