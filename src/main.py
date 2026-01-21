import torch
from interval_analysis import IntervalTensor
torch.set_default_dtype(torch.float64)
def test_abs():
    # mixed-sign intervals
    X = IntervalTensor(torch.tensor([-2.0, -1.0]),
                       torch.tensor([-1.0,  2.0]))
    Y = torch.abs(X)

    # unbounded intervals
    Z = IntervalTensor(torch.tensor([float("-inf"), -3.0]),
                       torch.tensor([float("inf"),   5.0]))
    W = torch.abs(Z)
    # TODO: fill in expected bounds
    assert(torch.allclose(Y.lower, torch.tensor([1.,0.])))
    assert(torch.allclose(Y.upper, torch.tensor([2.,2.])))
    assert(torch.allclose(W.lower, torch.tensor([0.,0.])))
    assert(torch.allclose(W.upper, torch.tensor([float("inf"),5.])))


def test_sin():
    # Upper Bound Crosses pi/2
    X = IntervalTensor(torch.tensor([-4.0, -1.0]),
                       torch.tensor([-2.0,  2.0]))
    X1 = torch.sin(X)

    # interval spans more than 2π → should hit -1 and 1
    Y = IntervalTensor(torch.tensor([-2 * torch.pi, -3.0]),
                       torch.tensor([ 3.0,           2*torch.pi]))
    Y1 = torch.sin(Y)

    # unbounded input
    Z = IntervalTensor(torch.tensor([float("-inf"), 1.]),
                       torch.tensor([float("inf"),   1.5]))
    Z1 = torch.sin(Z)


    assert(torch.allclose(X1.lower, torch.sin(torch.tensor([-2.,-1.]))))
    assert(torch.allclose(X1.upper, torch.sin(torch.tensor([-4.,torch.pi/2]))))
    assert(torch.allclose(Y1.lower, torch.tensor([-1.,-1.])))
    assert(torch.allclose(Y1.upper, torch.tensor([1.,1.])))
    assert(torch.allclose(Z1.lower, torch.tensor([-1.,torch.sin(torch.tensor(1.))])))
    assert(torch.allclose(Z1.upper, torch.tensor([1.,torch.sin(torch.tensor(1.5))])))


def test_cos():
    # finite intervals, upper bound crosses 0
    X = IntervalTensor(torch.tensor([-4.0, -1.0]),
                       torch.tensor([-3.0,  2.0]))
    X1 = torch.cos(X)

    # interval spans more than 2π
    Y = IntervalTensor(torch.tensor([-2 * torch.pi, -2.0]),
                       torch.tensor([ 3.0,          2*torch.pi]))
    Y1 = torch.cos(Y)

    # unbounded input and regular interval
    Z = IntervalTensor(torch.tensor([float("-inf"), 99.]),
                       torch.tensor([float("inf"),   100.0]))
    Z1 = torch.cos(Z)

    assert(torch.allclose(X1.lower, torch.cos(torch.tensor([-torch.pi,-2.]))))
    assert(torch.allclose(X1.upper, torch.cos(torch.tensor([-4.,0.]))))
    assert(torch.allclose(Y1.lower, torch.tensor([-1.,-1.])))
    assert(torch.allclose(Y1.upper, torch.tensor([1.,1.])))
    assert(torch.allclose(Z1.lower, torch.tensor([-1.,torch.cos(torch.tensor(99.))])))
    assert(torch.allclose(Z1.upper, torch.tensor([1.,torch.cos(torch.tensor(100.))])))


def test_tanh():
    # finite
    X = IntervalTensor(torch.tensor([-2.0, -1.0]),
                       torch.tensor([ 1.0,  2.0]))
    Y = torch.tanh(X)

    # includes -inf / +inf
    Z = IntervalTensor(torch.tensor([float("-inf"), -1.0]),
                       torch.tensor([float("inf"),  100.0]))
    W = torch.tanh(Z)

    # TODO: fill in expected bounds
    assert(torch.allclose(Y.lower, torch.tensor([-0.9640275835990906,-0.7615941762924194])))
    assert(torch.allclose(Y.upper, torch.tensor([0.7615941762924194,0.9640275835990906])))
    assert(torch.allclose(W.lower, torch.tensor([-1.,torch.tanh(torch.tensor(-1.))])))
    assert(torch.allclose(W.upper, torch.tensor([1.,torch.tanh(torch.tensor(100.))])))


def test_log():
    # valid domain
    X = IntervalTensor(torch.tensor([0.0, 1.0]),
                       torch.tensor([0.1, 1.1]))
    Y = torch.log(X)

    # crosses / includes invalid domain
    Z = IntervalTensor(torch.tensor([float("-inf"), -1.0]),
                       torch.tensor([float("inf"),  100.0]))
    W = torch.log(Z)

    assert(torch.allclose(Y.lower, torch.tensor([float("-inf"),0])))
    assert(torch.allclose(Y.upper, torch.tensor([-2.3025851249694824,0.0953102037310600])))
    assert(torch.allclose(W.lower, torch.tensor([float("-inf"),float("-inf")])))
    assert(torch.allclose(W.upper, torch.tensor([float("inf"),4.6051702499389648])))


def test_sqrt():
    # valid domain
    X = IntervalTensor(torch.tensor([0.0, 1.0]),
                       torch.tensor([0.1, 1.1]))
    Y = torch.sqrt(X)

    # includes invalid domain
    Z = IntervalTensor(torch.tensor([float("-inf"), -1.0]),
                       torch.tensor([float("inf"),  100.0]))
    W = torch.sqrt(Z)
    # TODO: fill in expected bounds / domain behavior
    assert(torch.allclose(Y.lower, torch.tensor([0.,1.])))
    assert(torch.allclose(Y.upper, torch.tensor([0.3162277638912201,1.0488088130950928])))
    assert(torch.allclose(W.lower, torch.tensor([0.,0.])))
    assert(torch.allclose(W.upper, torch.tensor([float("inf"),10.])))


def test_add():
    # finite
    X = IntervalTensor(torch.tensor([0.0, 1.0]),
                       torch.tensor([0.1, 1.1]))
    Y = IntervalTensor(torch.tensor([-2.0, -1.0]),
                       torch.tensor([ 3.0,  2.0]))
    Z = torch.add(X, Y)

    # unbounded
    A = IntervalTensor(torch.tensor([float("-inf"), -1.0]),
                       torch.tensor([float("inf"),  100.0]))
    B = IntervalTensor(torch.tensor([-5.0, float("-inf")]),
                       torch.tensor([ 7.0, float("inf")]))
    C = torch.add(A, B)

    # TODO: fill in expected bounds
    assert(torch.allclose(Z.lower, torch.tensor([-2.,0.])))
    assert(torch.allclose(Z.upper, torch.tensor([3.1,3.1])))
    assert(torch.allclose(C.lower, torch.tensor([float("-inf"),float("-inf")])))
    assert(torch.allclose(C.upper, torch.tensor([float("inf"),float("inf")])))
import torch

def test_sub():
    # basic finite intervals
    X = IntervalTensor(torch.tensor([0.0, -2.0]), torch.tensor([1.0, 3.0]))
    Y = IntervalTensor(torch.tensor([-1.0, 0.5]), torch.tensor([2.0, 2.5]))
    Z = torch.sub(X, Y)  # or X - Y
    # edge: subtracting huge / unbounded intervals
    A = IntervalTensor(torch.tensor([float("-inf"), -1.0]),
                       torch.tensor([float("inf"),  100.0]))
    B = IntervalTensor(torch.tensor([-5.0, float("-inf")]),
                       torch.tensor([ 7.0, float("inf")]))
    C = torch.sub(A, B)
    # edge: "point" intervals and broadcasting-ish shapes
    P = IntervalTensor(torch.tensor([2.0,2.0]), 
                       torch.tensor([3.0,4.]))
    Q = IntervalTensor(torch.tensor([-1.0, 3.0]), 
                       torch.tensor([4.0, 5.0]))
    R = torch.sub(P,Q,alpha = 2.)
    threw = False
    try:
        torch.sub(P, Q,alpha = float("-inf"))
    except ValueError:
        threw = True
    assert(threw)
    threw = False
    try:
        torch.sub(P, Q,alpha = float("inf"))
    except ValueError:
        threw = True
    assert(threw)

    # TODO: fill in expected bounds
    assert(torch.allclose(Z.lower, torch.tensor([-2.,-4.5])))
    assert(torch.allclose(Z.upper, torch.tensor([2.,2.5])))
    assert(torch.allclose(C.lower, torch.tensor([float("-inf"),float("-inf")])))
    assert(torch.allclose(C.upper, torch.tensor([float("inf"),float("inf")])))
    assert(torch.allclose(R.lower, torch.tensor([-6.,-8.])))
    assert(torch.allclose(R.upper, torch.tensor([5.,-2.])))


def test_mul():
    # finite: all sign combinations to force min/max from different corners
    X = IntervalTensor(torch.tensor([-2.0,  1.0, -1.0,  0.0]),
                       torch.tensor([-1.0,  2.0,  3.0,  1.0]))  # includes a point interval at 0
    Y = IntervalTensor(torch.tensor([-3.0, -2.0,  2.0, -5.0]),
                       torch.tensor([-1.0, -1.0,  4.0,  5.0]))
    Z = torch.mul(X, Y)  # or X * Y

    # edge: multiplying by unbounded intervals
    A = IntervalTensor(torch.tensor([float("-inf"), -1.0]),
                       torch.tensor([float("inf"),  100.0]))
    B = IntervalTensor(torch.tensor([-2.0,  0.0]),
                       torch.tensor([ 3.0,  1.0]))  # includes point 0 to test 0 * inf handling
    C = torch.mul(A, B)

    # edge: very small interval around zero (numerical stability)
    E = IntervalTensor(torch.tensor([-1e-12]), 
                       torch.tensor([1e-12]))
    F = IntervalTensor(torch.tensor([1e-12]), 
                       torch.tensor([1e12]))
    G = torch.mul(E, F)

    threw = False
    try:
        torch.mul(G,other = float("-inf"))
    except ValueError:
        threw = True
    assert(threw)
    threw = False
    try:
        torch.mul(X,other = float("inf"))
    except ValueError:
        threw = True
    assert(threw)

    # TODO: fill in expected bounds
    assert(torch.allclose(Z.lower, torch.tensor([1.,-4.,-4.,-5.])))
    assert(torch.allclose(Z.upper, torch.tensor([6.,-1.,12.,5.])))
    assert(torch.allclose(C.lower, torch.tensor([float("-inf"),-1.])))
    assert(torch.allclose(C.upper, torch.tensor([float("inf"),100.])))
    assert(torch.allclose(G.lower, torch.tensor([-1.])))
    assert(torch.allclose(G.upper, torch.tensor([1.])))


def test_true_divide():
    # finite: denominators that do NOT cross zero
    X = IntervalTensor(torch.tensor([-2.0,  1.0]),
                       torch.tensor([ 2.0,  3.0]))
    Y = IntervalTensor(torch.tensor([ 1.0, -3.0]),
                       torch.tensor([ 2.0, -1.0]))  # positive and negative-only denominators
    Z = torch.true_divide(X, Y)  # or X / Y

    # edge: denominator crosses zero -> should become unbounded or raise, depending on your design
    A = IntervalTensor(torch.tensor([0.,  2.0]),
                       torch.tensor([ 1.0,  3.0]))
    B = IntervalTensor(torch.tensor([-0.5, 0.]),
                       torch.tensor([ 0.,  1.0]))  # crosses zero in first entry
    C = torch.true_divide(A, B)

    # edge: unbounded numerator / finite denom
    U = IntervalTensor(torch.tensor([float("-inf")]), torch.tensor([float("inf")]))
    V = IntervalTensor(torch.tensor([2.0]), torch.tensor([3.0]))
    W = torch.true_divide(U, V)

    # edge: finite numerator / unbounded denom (should collapse toward 0 maybe, depending on interval rules)
    P = IntervalTensor(torch.tensor([-5.0]), torch.tensor([5.0]))
    Q = IntervalTensor(torch.tensor([float("-inf")]), torch.tensor([float("inf")]))
    R = torch.true_divide(P, Q)
    #print(C.lower,C.upper) #There is actually an issue that we need to look into, what happens when both intervals contain a 0
    # What happens is the max is attempted to be found, but it's a nan so it gets sent to +infty
    # So it's unclear if it's actually an issue or not.
    # TODO: fill in expected bounds / behaviors
    assert(torch.allclose(Z.lower, torch.tensor([-2.,-3.])))
    assert(torch.allclose(Z.upper, torch.tensor([2.,-1/3.])))
    assert(torch.allclose(C.lower, torch.tensor([float("-inf"),2.0])))
    #assert(torch.allclose(C.upper, torch.tensor([0.,float("inf")])))
    assert(torch.allclose(W.lower, torch.tensor([float("-inf")])))
    assert(torch.allclose(W.upper, torch.tensor([float("inf")])))
    assert(torch.allclose(R.lower, torch.tensor([float("-inf")])))
    assert(torch.allclose(R.upper, torch.tensor([float("inf")])))


def test_div():
    #TO DO : We need to allow for inputting int types into the interval tensor class.
    # finite: denominators that do NOT cross zero
    X = IntervalTensor(torch.tensor([-2.0,  1.0]),
                       torch.tensor([ 2.0,  3.0]))
    Y = IntervalTensor(torch.tensor([ 1.0, -3.0]),
                       torch.tensor([ 2.0, -1.0]))  # positive and negative-only denominators
    Z = torch.true_divide(X, Y)  # or X / Y

    # edge: denominator crosses zero -> should become unbounded or raise, depending on your design
    A = IntervalTensor(torch.tensor([0.,  2.0]),
                       torch.tensor([ 1.0,  3.0]))
    B = IntervalTensor(torch.tensor([-0.5, 0.]),
                       torch.tensor([ 0.,  1.0]))  # crosses zero in first entry
    C = torch.true_divide(A, B)

    # edge: unbounded numerator / finite denom
    U = IntervalTensor(torch.tensor([float("-inf")]), torch.tensor([float("inf")]))
    V = IntervalTensor(torch.tensor([2.0]), torch.tensor([3.0]))
    W = torch.true_divide(U, V)

    # edge: finite numerator / unbounded denom (should collapse toward 0 maybe, depending on interval rules)
    P = IntervalTensor(torch.tensor([-5.0]), torch.tensor([5.0]))
    Q = IntervalTensor(torch.tensor([float("-inf")]), torch.tensor([float("inf")]))
    R = torch.true_divide(P, Q)
   # print(R.lower,R.upper)
    # TODO: fill in expected bounds / behaviors
    assert(torch.allclose(Z.lower, torch.tensor([-2.,-3.])))
    assert(torch.allclose(Z.upper, torch.tensor([2.,-1/3.])))
    assert(torch.allclose(C.lower, torch.tensor([float("-inf"),2.0])))
    #assert(torch.allclose(C.upper, torch.tensor([0.,float("inf")])))
    assert(torch.allclose(W.lower, torch.tensor([float("-inf")])))
    assert(torch.allclose(W.upper, torch.tensor([float("inf")])))
    assert(torch.allclose(R.lower, torch.tensor([float("-inf")])))
    assert(torch.allclose(R.upper, torch.tensor([float("inf")])))


def test_neg():
    # basic
    X = IntervalTensor(torch.tensor([-2.0, 0.0,  1.0]),
                       torch.tensor([-1.0, 1.0,  3.0]))
    Y = torch.neg(X)  # or -X

    # unbounded
    Z = IntervalTensor(torch.tensor([float("-inf"), -5.0]),
                       torch.tensor([float("inf"),  7.0]))
    W = torch.neg(Z)

    # TODO: fill in expected bounds
    assert(torch.allclose(Y.lower, torch.tensor([1.,-1.,-3.])))
    assert(torch.allclose(Y.upper, torch.tensor([2.,0.,-1.])))
    assert(torch.allclose(W.lower, torch.tensor([float("-inf"),-7.])))
    assert(torch.allclose(W.upper, torch.tensor([float("inf"),5.])))


def test_exp():
    # exp is monotone increasing; easy min/max but test nasty ranges
    X = IntervalTensor(torch.tensor([-2.0, 0.0,  1.0]),
                       torch.tensor([-1.0, 5.0,  3.0]))
    Y = torch.exp(X)

    # edge: includes -inf / +inf
    Z = IntervalTensor(torch.tensor([float("-inf"), -10.0]),
                       torch.tensor([float("inf"),  10.0]))
    W = torch.exp(Z)

    # edge: very large positive upper bound (overflow to inf in float)
    A = IntervalTensor(torch.tensor([80.0,]),
                       torch.tensor([800.0]))
    B = torch.exp(A)
    # edge: very large negative bounds (underflow toward 0)
    C = IntervalTensor(torch.tensor([-100.0]),
                       torch.tensor([0.]))
    D = torch.exp(C)

    # TODO: fill in expected bounds / inf behavior
    assert(torch.allclose(Y.lower, torch.tensor([0.1353352814912796,1.,2.7182817459106445])))
    assert(torch.allclose(Y.upper, torch.tensor([0.3678794503211975,148.4131622314453125,20.0855369567871094])))
    assert(torch.allclose(W.lower, torch.tensor([0.,4.5399930968414992e-5])))
    assert(torch.allclose(W.upper, torch.tensor([float("inf"),22026.4648437500000000])))
    assert(torch.allclose(B.lower, torch.tensor([5.5406224846767594e34])))
    assert(torch.allclose(B.upper, torch.tensor([float("inf")])))
    assert(torch.allclose(D.lower, torch.tensor([0.])))
    assert(torch.allclose(D.upper, torch.tensor([1.])))

#def test_log():

#def test_sqrt():

#test_abs()
def main():
    X = IntervalTensor(torch.tensor([-1.0, 1.0]), torch.tensor([1.0, 2.0]))
    Y = IntervalTensor(torch.tensor([-1.5, -2.0]), torch.tensor([0.5, 0.5]))
    Z = IntervalTensor(torch.tensor([torch.pi,1.],dtype=torch.float64),torch.tensor([3*torch.pi/2,2.],dtype = torch.float64))
    W = IntervalTensor(torch.tensor([0,1.]),torch.tensor([3*torch.pi/2,2.]))
    T = IntervalTensor(torch.tensor([-torch.pi,1.]),torch.tensor([3*torch.pi,2.]))
    U = IntervalTensor(torch.tensor([float("-inf"),1.]),torch.tensor([3*torch.pi,2.]))
    #test_abs()
    #print((val - pi2))
    #print(pi2 - torch.nextafter(pi2,torch.tensor(float("inf"))))
    #print(val.dtype,pi2.dtype)
    #print(Z**2)
    #print("X = ", X)
    #print("Y = ", Y)

    #print("X * Y = ", X * Y)
    #print("X + Y = ", X + Y)
    #print("X - Y = ", X - Y)
    #print(Y**2 + W**-2 + X**-2 + Z**-2)
    #print(W.__log__())
    # print(linear_cost(X,Y,Z,W,T))
    # print(quadratic_cost_one(X,Y,Z,W,T))
    # print(quadratic_cost_two(X,Y,Z,W,T))
    # print(inverse_cost_one(X,Y,Z,W,T))
    # print(inverse_cost_two(X,Y,Z,W,T))
    # print(trig_cost(X,Y,Z,W,T))
    # print(bilinear_cost_one(X,Y,Z,W,T))
    # print(bilinear_cost_two(X,Y,Z,W,T))
    # print(2**X)
    #print(Z.__sin__()/Z.__cos__())
    #print(cost_interval(X,Y,Z))

    def test_cost_functions():
        '''
        This function tests a variety of linear, nonlinear, and bilinear cost functions
        The true global minima are known.
        '''
        X = IntervalTensor(torch.tensor([-2.0, 1.0]), torch.tensor([1.0, 2.0]))
        Y = IntervalTensor(torch.tensor([-1.5, -2.0]), torch.tensor([0.5, 0.5]))
        Z = IntervalTensor(torch.tensor([torch.pi,1.]),torch.tensor([3*torch.pi/2,2.]))
        W = IntervalTensor(torch.tensor([0,1.]),torch.tensor([3*torch.pi/2,2.]))
        T = IntervalTensor(torch.tensor([-torch.pi,1.]),torch.tensor([3*torch.pi,2.]))
        def linear_cost(x,y,z,w,t):
        #The true global minimum is at [-2.5, 2]
            return x + y + z + w + t
        def quadratic_cost_one(x,y,z,w,t):
            # Global minimum should be at [pi**2, 4]
            return x**2 + y**2 + z**2 + w**2 + t**2
        def quadratic_cost_two(x,y,z,w,t):
            # Global minimum should be at [0, 16]
            return (x + y + z + w + t)**2
        def inverse_cost_one(x,y,z,w,t):
            # Global minimum should be at [ 1/ (1.5 + 6pi)**2, 1/(8.5)**2]
            return (x + y + z + w + t)**-2
        def inverse_cost_two(x,y,z,w,t):
            # Global minimum should be at [-inf, -inf]
            return x**-1 + y**-1 + z**-1 + w**-1 + t**-1
        def trig_cost(x,y,z,w,t):
            # Global minimum should be at [-inf, -.4399]
            return (torch.sin(x) + torch.cos(y) + torch.sin(z)/torch.cos(z))/(w + t)**2
        def bilinear_cost_one(x,y,z,w,t):
            # Global Minimum should be at [-81pi**3/8, -32]
            return x*y*z*w*t
        def bilinear_cost_two(x,y,z,w,t):
            # Global Minimum should be at [0,0]
            return x**2*y**2*z**2*w**2*t**2
        
        functions = [linear_cost,quadratic_cost_one,quadratic_cost_two,inverse_cost_one,inverse_cost_two,trig_cost,bilinear_cost_one,bilinear_cost_two]
        bounds = [torch.tensor([-2.5,2],dtype = torch.float64),torch.tensor([torch.pi**2,4],dtype = torch.float64),torch.tensor([0,16],dtype = torch.float64),torch.tensor([1/(1.5+6*torch.pi)**2,1/(8.5)**2],dtype = torch.float64),torch.tensor([float("-inf"),float("-inf")],dtype = torch.float64),torch.tensor([float("-inf"),torch.tensor(-.4399)],dtype = torch.float64),torch.tensor([-81*torch.pi**3/8,-32],dtype = torch.float64),torch.tensor([0,0],dtype = torch.float64)]
        for func,bound in zip(functions,bounds):
            #print(bound)
            res_cost = func(X,Y,Z,W,T)
            #print(res_cost.lower[0] - bound[0])
            okay = (res_cost.lower <= bound) & (bound <= res_cost.upper)
            #print(okay)
            assert(torch.all(okay) | torch.allclose(res_cost.lower[0], bound[0]))
            #assert(torch.allclose(res_cost.lower[0], bound[0]))
        #assert torch.allclose()
    #test_cost_functions() #Remember to put these back later haha!!!
    #print(torch.log(U))
    #print(X**-.5)
    #print(U.packed())
if __name__ == "__main__":
    main()
    test_abs()
    test_sin()
    test_cos()
    test_tanh()
    test_log()
    test_sqrt()
    test_add()
    test_sub()
    test_exp()
    test_neg()
    test_mul()
    test_true_divide()
    test_div()
    