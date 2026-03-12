from utils import *
torch.use_deterministic_algorithms(True)
torch.manual_seed(0)
import numpy as np
np.random.seed(0)

def feasibility_via_points(var_bounds,constraints,interval_cost,npoints = 3000000,max_constraint_violation: float = 0.0):
    def g(x):
        return torch.stack(constraints(x))
    domain = var_bounds.packed()
    points = torch.rand((npoints,domain.shape[0]))

    points = domain[:,0] + points*(domain[:,1] - domain[:,0])

    cst = interval_cost(points.T)

    if constraints is not None:
        fsb = g(points.T)
        tol = torch.as_tensor(
            max_constraint_violation, dtype=fsb.dtype, device=fsb.device
        )
        msk = torch.all(fsb <= tol, dim=0)
    else:
        msk = torch.ones(npoints,dtype = bool)

    pts_eval = points[msk]

    if(len(pts_eval) == 0):

        return -1

    _,ind = cst[msk].min(dim=0)

    return pts_eval[ind]

def optimize(X,sp_symbols,sp_function,interval_cost,constraints,constraint_map,optimizer_rule = 'points',convergence_criterion = 'GUB',epsilon = 1e-4,max_constraint_violation = 0, split_points: int = 1):
    
    def g(x):

        return torch.stack(constraints(x))
    def is_feasible_point(x):
        if constraints is None:
            return True
        vals = g(x)
        tol = torch.as_tensor(
            max_constraint_violation, dtype=vals.dtype, device=vals.device
        )
        return bool(torch.all(vals <= tol))


    GUB = torch.tensor(float("inf"))

    i = 0
    if int(split_points) < 1:
        raise ValueError(f"split_points must be >= 1, got {split_points}")

    A,B = split_boxes_multidim(X.lower,X.upper,3,20)
    mins,maxes = X.lower,X.upper

    converged = False

    A,B = rule_out_domains_derivatives(sp_function,sp_symbols,A,B,constraints,mins,maxes,constraint_map)
    A,B = rule_out_domains_constraints(A,B,constraints=constraints)
    C = interval_cost(create_tensor_tuple(A,B)).lower

    while converged != True:

        LB = C

        maskf = torch.isfinite(LB)

        m,lind = LB[maskf].min(dim = 0)

        n = torch.count_nonzero(maskf)

        index = torch.where(maskf)[0][lind]

        var_bounds = IntervalTensor(A[index],B[index])

        new_A, new_B = split_boxes_multidim(var_bounds.lower,var_bounds.upper,3,5)

        mask = torch.ones((len(LB)),dtype = bool)
        

        if optimizer_rule == "points":

            local_min = feasibility_via_points(
                var_bounds,
                constraints,
                interval_cost,
                npoints = 1000,
                max_constraint_violation=max_constraint_violation,
            )

        else:

            local_min = optim(interval_cost,g,var_bounds)

        if(isinstance(local_min,int)):

            GUB = GUB
        else:
            feasible_local = is_feasible_point(local_min)
            print(local_min,constraints(local_min))
            if feasible_local and interval_cost(local_min) < GUB:

                GUB = interval_cost(local_min)

                current_place = local_min

        mask[index] = False

        C = C[mask]

        A,B = A[mask],B[mask]

        mask = C <= GUB

        A,B,C = A[mask],B[mask],C[mask]


        if constraints is not None:

            dL2,dH2 = rule_out_domains_constraints(new_A,new_B,constraints)

            dlf,dhf = rule_out_domains_derivatives(sp_function,sp_symbols,dL2,dH2,constraints,mins,maxes,constraint_map)

        else:

            dlf,dhf = rule_out_domains_derivatives(sp_function,sp_symbols,new_A,new_B,constraints,mins,maxes,constraint_map)

        if len(dlf) > 0:

            new_C = interval_cost(create_tensor_tuple(dlf,dhf)).lower

            keep_new = new_C <= GUB

            dlf,dhf,new_C = dlf[keep_new],dhf[keep_new],new_C[keep_new]

            if len(dlf) > 0:

                A = torch.vstack((A,dlf,))

                B = torch.vstack((B,dhf,))

                C = torch.cat((C,new_C))
        print(constraints(create_tensor_tuple(A,B))[:5])
        if(len(A) == 1):

            print('uh oh ')

            converged = True

        if convergence_criterion == 'GUB':

            converged = torch.abs(GUB - m)/torch.abs(GUB) < epsilon

        else:
            converged = convergence_diameter(A,B,epsilon)
        i+= 1
        
        print(i,len(A),n,GUB,m)
            
        if converged:

            domains = IntervalTensor(A,B)

            U = domains.union_interval()

            #true_min = optim(interval_cost,g,U)

            #if torch.any(g(true_min) > max_constraint_violation):
            print(current_place,interval_cost(current_place))
            return current_place,interval_cost(current_place)
            
            #return true_min,interval_cost(true_min)
            ### EDIT THIS
