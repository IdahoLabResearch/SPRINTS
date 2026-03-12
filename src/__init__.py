
#T = torch.tensor([900.])
# R = torch.tensor([8.314])
# V70 = torch.tensor([187258.2])
# V71 =  torch.tensor(266.51073)
# V72 = torch.tensor(-31.08206)
# V73 = torch.tensor(3.3558*10**-3)
# V74 = torch.tensor(6.80382*10**-7)
# V75 = torch.tensor(382076.4)
# GUO = V70 + V71*T + V72*T*torch.log(T) + V73*T**2 + V74*T**3 + V75*(1/T)

# V11 = torch.tensor(1000000)
# G4VO = 2*GUO + V11
# G6VO = 2*GUO + V11
# G3VO = 2*GUO + V11

# V1 = torch.tensor(1680662)
# V2 = torch.tensor(244.203)
# V3 = torch.tensor(1873393)
# V4 = torch.tensor(295.669)
# V5 = torch.tensor(1194847)
# V6 = torch.tensor(209.893)
# V7 = torch.tensor(1713747)
# V8 = torch.tensor(301.572)
# V9 = torch.tensor(99409.77)

# V17 = torch.tensor(556545.7)


# G4OV = 3*GUO + V1 + V2*T
# G6OO = 4*GUO + V3 + V4*T
# G6OV = 3*GUO + V5 + V6*T
# G3OV = 4*GUO + V7 + V8*T
# G3VV = 3*GUO + V9


# G4OO = 4*GUO - torch.tensor(2788112) - torch.tensor(329.979)*T
# G3OO = G3OV + G4OO - G4OV
# G4VV = G3VV + V17
# G6VV = G3VV



# def interval_cost(x):
#     ### x[0] = y3
#     ### x[1] = yO
#     ### x[2] = y'O
#     ### x[3] = yv'
#     ### x[4] = yv
#     ### x[5] = y4
#     ### x[6] = y6

#     return x[0]*x[1]*x[2]*G3OO + x[0]*x[1]*x[3]*G3OV + x[0]*x[4]*x[2]*G3VO + \
#            x[0]*x[4]*x[3]*G3VV + x[5]*x[1]*x[2]*G4OO + x[5]*x[1]*x[3]*G4OV + \
#            x[5]*x[4]*x[2]*G4VO + x[5]*x[4]*x[3]*G4VV + x[6]*x[1]*x[2]*G6OO + \
#            x[6]*x[1]*x[3]*G6OV + x[6]*x[4]*x[2]*G6VO + x[6]*x[4]*x[3]*G6VV + \
#            R*T*(x[0]*torch.log(x[0]) + x[5]*torch.log(x[5]) + x[6]*torch.log(x[6])) + \
#            2*R*T*(x[1]*torch.log(x[1]) + x[4]*torch.log(x[4])) + \
#            R*T*(x[2]*torch.log(x[2]) + x[3]*torch.log(x[3])) + \
#            (x[0]*x[1]*(-67521+13.059*T) + x[5]*x[6]*(291812.2 - 30.8311*T) + x[0]*x[6]*(291812.2 - 30.8311*T))*x[1]*x[3]
# print(interval_cost(torch.ones(7)))

# import sympy as sp

# # decision variables (keep your x[0]..x[6] convention)
# x0, x1, x2, x3, x4, x5, x6 = sp.symbols('x0 x1 x2 x3 x4 x5 x6', positive=True, real=True)
# x = (x0, x1, x2, x3, x4, x5, x6)
# # predefined constants as SymPy numbers (use your given numeric values)
# T_  = sp.Float(900)
# R_  = sp.Float(8.314)

# V70_ = sp.Float(187258.2)
# V71_ = sp.Float(266.51073)
# V72_ = sp.Float(-31.08206)
# V73_ = sp.Float(3.3558e-3)
# V74_ = sp.Float(6.80382e-7)
# V75_ = sp.Float(382076.4)

# GUO_ = V70_ + V71_*T_ + V72_*T_*sp.log(T_) + V73_*T_**2 + V74_*T_**3 + V75_*(1/T_)

# V11_ = sp.Float(1000000)

# G4VO_ = 2*GUO_ + V11_
# G6VO_ = 2*GUO_ + V11_
# G3VO_ = 2*GUO_ + V11_

# V1_ = sp.Float(1680662)
# V2_ = sp.Float(244.203)
# V3_ = sp.Float(1873393)
# V4_ = sp.Float(295.669)
# V5_ = sp.Float(1194847)
# V6_ = sp.Float(209.893)
# V7_ = sp.Float(1713747)
# V8_ = sp.Float(301.572)
# V9_ = sp.Float(99409.77)

# V17_ = sp.Float(556545.7)

# G4OV_ = 3*GUO_ + V1_ + V2_*T_
# G6OO_ = 4*GUO_ + V3_ + V4_*T_
# G6OV_ = 3*GUO_ + V5_ + V6_*T_
# G3OV_ = 4*GUO_ + V7_ + V8_*T_
# G3VV_ = 3*GUO_ + V9_

# G4OO_ = 4*GUO_ - sp.Float(2788112) - sp.Float(329.979)*T_
# G3OO_ = G3OV_ + G4OO_ - G4OV_
# G4VV_ = G3VV_ + V17_
# G6VV_ = G3VV_

# # full SymPy expression (your interval_cost RHS)
# interval_cost_expr = (
#     x0*x1*x2*G3OO_ + x0*x1*x3*G3OV_ + x0*x4*x2*G3VO_ +
#     x0*x4*x3*G3VV_ + x5*x1*x2*G4OO_ + x5*x1*x3*G4OV_ +
#     x5*x4*x2*G4VO_ + x5*x4*x3*G4VV_+ x6*x1*x2*G6OO_ +
#     x6*x1*x3*G6OV_ + x6*x4*x2*G6VO_ + x6*x4*x3*G6VV_ +
#     R*T*(x0*sp.log(x0) + x5*sp.log(x5) + x6*sp.log(x6)) +
#     2*R*T*(x1*sp.log(x1) + x4*sp.log(x4)) +
#     R*T*(x2*sp.log(x2) + x3*sp.log(x3)) +
#     (x0*x1*(sp.Float(-67521) + sp.Float(13.059)*T)
#      + x5*x6*(sp.Float(291812.2) - sp.Float(30.8311)*T)
#      + x0*x6*(sp.Float(291812.2) - sp.Float(30.8311)*T)
#     )*x1*x3
# )

# # interval_cost_expr is the SymPy expression you want

# X = IntervalTensor(torch.zeros(7,) + 1e-16,torch.ones(7,))
# params = dict(X = X, 
#               symbols = x,
#               function = interval_cost_expr,
#               cost = interval_cost,
#               constraints = None,
#               constraint_map = None,
#                 optimizer_rule = "points",
#                 convergence_criterion = "GUB",
#                 epsilon = 1e-16,
#                 max_constraint_violation = 1e-5)
