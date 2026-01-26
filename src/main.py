import torch
from interval_analysis import IntervalTensor
from typing import Callable
#def test_log():

#def test_sqrt():
def list_to_intervals(X: list):
    return [IntervalTensor.from_packed(x) for x in X]
def interval_cost(x1,x2):
    return (1 - x1)**2 + 100*(x2 - x1**2)**2
def create_tensor_tuple(lower,upper):
    n = lower.shape[1]
    return tuple(IntervalTensor(lower[:,i],upper[:,i]) for i in range(n))
def constraints(x1,x2):
    return [x1**2 + x2**2 - 2]
def rule_out_domains_cost(lower:torch.tensor,upper:torch.tensor,GUB: float) -> torch.tensor:
    #print(L.packed())
    L = create_tensor_tuple(lower,upper)
    costs = interval_cost(*L)
    rule_outs = costs.packed()
    mask = rule_outs[:,0] <= GUB
    
    return lower[mask],upper[mask]

def rule_out_domains_constraints(lower:torch.tensor,upper:torch.tensor,constraints: Callable) -> torch.tensor:
    L = create_tensor_tuple(lower,upper)
    #print(L)
    consts = constraints(*L)[0]
    #print(consts)
    rule_outs = consts.packed()
    mask = rule_outs[:,0] <= 0
    #print(lower,upper,mask)
    return lower[mask],upper[mask]
import sympy as sp
import torch

def sympy_grad_lambdas(expr, sym_vars,):
    """
    expr: sympy expression, e.g. x1*x2
    sym_vars: list/tuple of sympy Symbols, e.g. (x1, x2)

    Returns:
      grad_exprs: list of sympy expressions for the gradient
      grad_fns:   list of python callables, each accepting torch tensors
    """
    # symbolic gradient
    grad_exprs = [sp.diff(expr, v) for v in sym_vars]

    # lambdify each component for torch tensors
    # Note: passing 'torch' enables torch ops (mul, add, sin, exp, etc.)
    grad_fns = [sp.lambdify(sym_vars, g, modules="torch") for g in grad_exprs]

    return grad_exprs, grad_fns

# --- Example: f(x1, x2) = x1 * x2 ---

def rule_out_domains_derivatives(expr,vars,lower,upper,):
    L = create_tensor_tuple(lower,upper)
    grad_exprs,grad_fns = sympy_grad_lambdas(expr,vars)
    mask = torch.ones((len(lower)),dtype = bool)
    #print(grad_fns[0])
    for i,fn in enumerate(grad_fns):
        #print(fn)
        grad = fn(*L)
        lb = grad.lower
        ub = grad.upper
        mask = torch.where(lb > 0, torch.tensor(False),mask)
        mask = torch.where(ub < 0, torch.tensor(False),mask)
    #print(lower,upper,mask)
    return lower[mask],upper[mask]
import torch

def generate_constraints_variable_bounds(
    x: torch.Tensor,
    variable_bounds: torch.Tensor,
) -> torch.Tensor:
    """
    x: shape (n,)
    variable_bounds: shape (n, 2), columns are [lower, upper]

    returns: shape (n,), 0 if within bounds, 1 if violated
    """
    lower = variable_bounds[:, 0]
    upper = variable_bounds[:, 1]

    below_lower = x < lower
    above_upper = x > upper

    violated = below_lower | above_upper

    return violated.to(dtype=x.dtype)
def return_min_and_max(function: Callable,constraints:Callable,bounds: IntervalTensor):
    bounds_passed = bounds.packed()
    init_guess = torch.mean(bounds.packed(),axis = 1)
    nconsts = len(constraints(*init_guess))
    x = init_guess.requires_grad_()
    #print(len(constraints(*init_guess)))
    
    llambda = torch.ones((nconsts + len(init_guess),),dtype=torch.float64).requires_grad_()
    #print(llambda)
    def lambda_from_raw(llambda):
        return torch.nn.functional.softplus(llambda)
    optimizer_x = torch.optim.Adam([x,llambda],lr = 1e-2)
    lam = lambda_from_raw(llambda)
    n_steps = 100
    for step in range(n_steps):
        C = torch.cat((torch.as_tensor(constraints(*x.detach())),generate_constraints_variable_bounds(x.detach(),bounds_passed)),dim = -1)
        lam = lambda_from_raw(llambda)
        L = function(*x) + torch.dot(lam,C)
        optimizer_x.zero_grad()
        L.backward(retain_graph = True)
        with torch.no_grad():
            llambda.grad.mul_(-1)
        optimizer_x.step()
    local_min = x.detach().clone()
    n_steps = 100
    for step in range(n_steps):
        C = torch.cat((torch.as_tensor(constraints(*x.detach())),generate_constraints_variable_bounds(x.detach(),bounds_passed)),dim = -1)
        lam = lambda_from_raw(llambda)
        L = -function(*x) - torch.dot(lam,C)
        optimizer_x.zero_grad()
        L.backward(retain_graph = True)
        with torch.no_grad():
            llambda.grad.mul_(-1)
        optimizer_x.step()
    local_max= x
    #print(local_max,local_min)
    return local_min,local_max


#test_abs()
def main(X:IntervalTensor) -> "float":
    GUB = torch.tensor([float("inf")])
    i = 0
    A,B = X.split_box_midpoint()
    while i < 50:
        
        tensors = create_tensor_tuple(A,B)

        costvec = interval_cost(*tensors)
        lower = costvec.lower
        mask = torch.isfinite(lower)

        _,lind = lower[mask].min(dim = 0)
        index = torch.where(mask)[0][lind]

        var_bounds = IntervalTensor(A[index],B[index])
        #print(A,B)
        mask = torch.ones((len(lower)),dtype = bool)
        mask[index] = False
        #print(index)
        lower = lower[mask]
        A,B = A[mask],B[mask]
        #print(A,B)
        local_min,local_max = return_min_and_max(interval_cost,constraints,var_bounds)
        local_min = local_min.detach()
        local_max = local_max.detach()
        GUB = interval_cost(*local_min)
        mask = lower <= GUB
        #print(lower)
        #print(mask)
        A,B = A[mask],B[mask]
        #print(A,B)
        new_A,new_B = var_bounds.split_box_midpoint()
        print(new_A,new_B)
        #print(new_A,new_B)
        #print(create_tensor_tuple(new_A,new_B)[0])
        newcosts = interval_cost(*create_tensor_tuple(new_A,new_B))
        mask = newcosts.lower <= GUB
        new_A,new_B = new_A[mask],new_B[mask]
        #print(create_tensor_tuple(new_A,new_B)[0])
        dL,dH = rule_out_domains_cost(new_A,new_B,GUB)
        dL2,dH2 = (rule_out_domains_constraints(dL,dH,constraints))
        
        x1, x2 = sp.symbols("x1 x2", real=True)
        f = (1 - x1)**2 + 100*(x2 - x1**2)**2

        dlf,dhf = rule_out_domains_derivatives(f,(x1,x2),dL2,dH2)
        A = torch.vstack((A,dlf))
        B = torch.vstack((B,dhf))
        print("iteration complete")
        i+= 1
if __name__ == "__main__":
    s = 2
    X = IntervalTensor(-1.5*torch.ones(size = (s,)),1.5*torch.ones(size = (s,)))
    #print(X)
    main(X = X)
    #point = torch.tensor([.3,.5,.6])
    #main(X = X)    # print(interval_cost(x1,x2))
    # print(constraints(1.,2.))
    # return_min_and_max(interval_cost,constraints,bounds)
    # print(interval_cost(0,0))
    # Split the Box domain at the midpoint (so we need to think of a way to structure this properly)
    # Evaluate the cost function at each of the 2^n new domains
    # Select the domain with the current lowest (NON-Negative INF) bound as the incumbent interval
    # Local Optimization on the incumbent domain
    # Eliminate other domains! On the basis of: if their lower bound is higher than our incumbent upper bound, they have no feasible design
    # Eliminate other domains! On the basis of: the constraints cannot possibly be satisfied in this region
    # Eliminate other domains! On the basis of: The interval evaluation of the0 first order derivatves
    # Reinsert the remaining regions into the list of all possible incumbent domains
    # Evaluate stopping criterion
    # - Can use the diameter of the box or the distance between the local minima found! 