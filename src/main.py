import torch
from interval_analysis import IntervalTensor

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

    
            #assert(torch.allclose(res_cost.lower[0], bound[0]))
        #assert torch.allclose()
    #test_cost_functions() #Remember to put these back later haha!!!
    #print(torch.log(U))
    #print(X**-.5)
    #print(U.packed())
if __name__ == "__main__":
    main()