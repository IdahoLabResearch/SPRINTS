from mccormick.mccormick import create_mc_tuple
from utils import *
from optimizer.optimization_loop import *
torch.use_deterministic_algorithms(True)
torch.manual_seed(0)
torch.set_default_dtype(torch.float64)
torch.set_printoptions(precision = 16)


if __name__ == "__main__":

    X = params["X"]

    symbols = params["symbols"]

    function = params["function"]

    constraints = params["constraints"]

    cost = params["cost"]

    constraint_map = params["constraint_map"][0]

    optimizer_rule = params["optimizer_rule"]

    convergence_criterion = params["convergence_criterion"]
    
    epsilon = params["epsilon"]




    optimize(X = X,sp_symbols = symbols,sp_function = function,interval_cost = quadri_cost,constraints = constraints,constraint_map = constraint_map,optimizer_rule=optimizer_rule,convergence_criterion=convergence_criterion,epsilon = epsilon)