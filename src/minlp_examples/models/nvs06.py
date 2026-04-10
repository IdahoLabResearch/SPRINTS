# MINLP written by GAMS Convert at 02/17/22 17:20:41
#
# Equation counts
#     Total        E        G        L        N        X        C        B
#         0        0        0        0        0        0        0        0
#
# Variable counts
#                  x        b        i      s1s      s2s       sc       si
#     Total     cont   binary  integer     sos1     sos2    scont     sint
#         2        0        0        2        0        0        0        0
# FX      0
#
# Nonzero counts
#     Total    const       NL
#         0        0        0
#
# Reformulation has removed 1 variable and 1 equation

from pyomo.environ import *

model = m = ConcreteModel()

m.i1 = Var(within=Integers, bounds=(1,200), initialize=1)
m.i2 = Var(within=Integers, bounds=(1,200), initialize=1)

m.obj = Objective(sense=minimize, expr= 0.1 * (m.i1**2 + (m.i2**2 + 1) / m.i1**
    2 + (m.i1**2 * m.i2**2 + 100) / (m.i1 * m.i2)**4) + 1.2)

