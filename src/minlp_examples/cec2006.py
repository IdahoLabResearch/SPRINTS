"""CEC 2006 constrained benchmark family encoded for the minlp_examples suite."""

from __future__ import annotations

import math
import sys
from functools import lru_cache
from pathlib import Path

import torch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from interval_analysis import IntervalTensor
from minlp_examples.adapter import LoadedMinlplibProblem
from utilities.utils import stack_symbolic_outputs

CEC2006_PAPER_URL = (
    "https://scispace.com/pdf/problem-deflnitions-and-evaluation-criteria-for-"
    "the-cec-2006-4bbdsn4npv.pdf?utm_source=chatgpt.com"
)
CEC2006_REFERENCE_URL = "https://raw.githubusercontent.com/esa/pagmo2/master/src/problems/cec2006.cpp"

CEC2006_BOUNDS: tuple[tuple[tuple[float, ...], tuple[float, ...]], ...] = (
    ((0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0), (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 100.0, 100.0, 100.0, 1.0)),
    ((0.0,) * 20, (10.0,) * 20),
    ((0.0,) * 10, (1.0,) * 10),
    ((78.0, 33.0, 27.0, 27.0, 27.0), (102.0, 45.0, 45.0, 45.0, 45.0)),
    ((0.0, 0.0, -0.55, -0.55), (1200.0, 1200.0, 0.55, 0.55)),
    ((13.0, 0.0), (100.0, 100.0)),
    ((-10.0,) * 10, (10.0,) * 10),
    ((0.0, 0.0), (10.0, 10.0)),
    ((-10.0,) * 7, (10.0,) * 7),
    ((100.0, 1000.0, 1000.0, 10.0, 10.0, 10.0, 10.0, 10.0), (10000.0, 10000.0, 10000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0)),
    ((-1.0, -1.0), (1.0, 1.0)),
    ((0.0, 0.0, 0.0), (10.0, 10.0, 10.0)),
    ((-2.3, -2.3, -3.2, -3.2, -3.2), (2.3, 2.3, 3.2, 3.2, 3.2)),
    ((0.0,) * 10, (10.0,) * 10),
    ((0.0, 0.0, 0.0), (10.0, 10.0, 10.0)),
    ((704.4148, 68.6, 0.0, 193.0, 25.0), (906.3855, 288.88, 134.75, 287.0966, 84.1988)),
    ((0.0, 0.0, 340.0, 340.0, -1000.0, 0.0), (400.0, 1000.0, 420.0, 420.0, 1000.0, 0.5236)),
    ((-10.0, -10.0, -10.0, -10.0, -10.0, -10.0, -10.0, -10.0, 0.0), (10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0, 20.0)),
    ((0.0,) * 15, (10.0,) * 15),
    ((0.0,) * 24, (10.0,) * 24),
    ((0.0, 0.0, 0.0, 100.0, 6.3, 5.9, 4.5), (1000.0, 40.0, 40.0, 300.0, 6.7, 6.4, 6.25)),
    ((0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 100.0, 100.0, 100.01, 100.0, 100.0, 0.0, 0.0, 0.0, 0.01, 0.01, -4.7, -4.7, -4.7, -4.7, -4.7),
     (20000.0, 1e6, 1e6, 1e6, 4e7, 4e7, 4e7, 299.99, 399.99, 300.0, 400.0, 600.0, 500.0, 500.0, 500.0, 300.0, 400.0, 6.25, 6.25, 6.25, 6.25, 6.25)),
    ((0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.01), (300.0, 300.0, 100.0, 200.0, 100.0, 300.0, 100.0, 200.0, 0.03)),
    ((0.0, 0.0), (3.0, 4.0)),
)

CEC2006_EQUALITY_COUNTS = (0, 0, 1, 0, 3, 0, 0, 0, 0, 0, 1, 0, 3, 3, 2, 0, 4, 0, 0, 14, 5, 19, 4, 0)
CEC2006_INEQUALITY_COUNTS = (9, 2, 0, 6, 2, 2, 8, 2, 4, 6, 0, 1, 0, 0, 0, 38, 0, 13, 5, 6, 1, 1, 2, 2)

CEC2006_BEST_KNOWN: tuple[tuple[float, ...], ...] = (
    (1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 3.0, 3.0, 3.0, 1.0),
    (3.16246061572185, 3.12833142812967, 3.09479212988791, 3.06145059523469, 3.02792915885555, 2.9938260670173, 2.95866871765285, 2.9218422731245, 0.49482511456933, 0.4883571100549, 0.48231642711865, 0.47664475092742, 0.47129550835493, 0.46623099264167, 0.46142004984199, 0.45683664767217, 0.45245876903267, 0.44826762241853, 0.4442470095876, 0.44038285956317),
    (0.3162435764728307, 0.31624357741433834, 0.3162435780123459, 0.3162435756640179, 0.31624357820552607, 0.3162435773885507, 0.3162435754729495, 0.31624357716488394, 0.3162435781559203, 0.3162435761473749),
    (78.0, 33.0, 29.9952560256816, 45.0, 36.77581290578821),
    (679.9451482970287, 1026.066976000047, 0.11887636909441043, -0.39623348521517826),
    (14.095000000000001, 0.8429607892154796),
    (2.17199634142692, 2.3636830416034, 8.77392573913157, 5.09598443745173, 0.990654756560493, 1.43057392853463, 1.32164415364306, 9.82872576524495, 8.2800915887356, 8.3759266477347),
    (1.227971352607526, 4.245373366122749),
    (2.3304993514740517, 1.951372368471146, -0.4775413995106158, 4.365726249236259, -0.624486959100389, 1.0381309941096217, 1.594226678067152),
    (579.3066850179796, 1359.970678079356, 5109.970657431333, 182.01769963061534, 295.6011737027468, 217.98230036938463, 286.4165259278685, 395.60117370274674),
    (-0.7070360700371706, 0.5000000043336068),
    (5.0, 5.0, 5.0),
    (-1.71714224003, 1.59572124049468, 1.8272502406271, -0.763659881912867, -0.76365986736498),
    (0.0406684113216282, 0.147721240492452, 0.783205732104114, 0.00141433931889084, 0.485293636780388, 0.000693183051556082, 0.0274052040687766, 0.0179509660214818, 0.0373268186859717, 0.0968844604336845),
    (3.5121281261179513, 0.21698751042955614, 3.552178549291799),
    (705.1745370700905, 68.6, 102.9, 282.3249315936603, 37.58411642580548),
    (201.78446721452366, 99.9999999999999, 383.07103485277327, 420.0, -10.907658451429265, 0.07314823120842871),
    (-0.6577761924279432, -0.15341877348243854, 0.32341387167524094, -0.9462576116513044, -0.6577761943767989, -0.7532134346326914, 0.323413874123577, -0.34646294796233173, 0.5997946628521754),
    (1.6699134132629134e-17, 3.953782292824565e-16, 3.945990451432338, 1.0603659747972121e-16, 3.283177345845416, 9.999999999999998, 1.1282941467160533e-17, 1.2026194599794709e-17, 2.507062760007697e-15, 2.2462412298797068e-15, 0.370764847417014, 0.27845602494295557, 0.5238384876722412, 0.3886201525103228, 0.2981567649746786),
    (1.2858234349852809e-18, 4.834603025261307e-34, 0.0, 0.0, 6.304599296607819e-18, 7.571925262011451e-34, 5.033506983728404e-34, 9.282680796166181e-34, 0.0, 1.7672338452554736e-17, 3.556861018229657e-34, 2.9941385008347135e-34, 0.15814337633758083, 2.2960177416169983e-19, 1.0610693861104295e-18, 1.3196834431950639e-18, 0.5309025250442095, 0.0, 2.8914831025777354e-18, 3.3489212618066616e-18, 0.0, 0.3109999741515773, 5.412446663178336e-05, 4.8499316524695955e-16),
    (193.72451007003497, 5.569441315533684e-27, 17.31918872940849, 100.04789780138684, 6.684451853623779, 5.991684284442648, 6.214516488860705),
    (236.43097550400105, 135.82847151732463, 204.81815254482458, 6446.546540594364, 3007540.839402156, 4074188.6577134193, 32918270.502895288, 130.07540839431417, 170.81729497052862, 299.92459160547855, 399.2581134235952, 330.81729497114276, 184.51831230897065, 248.64670239647424, 127.65854669454586, 269.1826275287467, 160.00001672409096, 5.297882881026806, 5.135297359039457, 5.595315264440688, 5.434444793144535, 5.075174535358344),
    (0.005100000000002595, 99.99470000000005, 9.019201629960459e-18, 99.99990000000005, 0.00010000000002708609, 2.7570068338958454e-14, 99.99999999999996, 200.0, 0.01000001000001),
    (2.32952019747762, 3.17849307411774),
)

CEC2006_OPERATORS: dict[str, tuple[str, ...]] = {
    "g02": ("abs", "cos", "sqrt"),
    "g05": ("sin",),
    "g08": ("div", "sin"),
    "g13": ("exp",),
    "g14": ("log",),
    "g16": ("div",),
    "g17": ("piecewise", "sin", "cos"),
    "g20": ("div",),
    "g21": ("log", "pow"),
    "g22": ("log", "pow"),
}


def _sin(value):
    if isinstance(value, IntervalTensor):
        return value.sin()
    if isinstance(value, torch.Tensor):
        return torch.sin(value)
    return math.sin(float(value))


def _cos(value):
    if isinstance(value, IntervalTensor):
        return value.cos()
    if isinstance(value, torch.Tensor):
        return torch.cos(value)
    return math.cos(float(value))


def _exp(value):
    if isinstance(value, IntervalTensor):
        return value.exp()
    if isinstance(value, torch.Tensor):
        return torch.exp(value)
    return math.exp(float(value))


def _log(value):
    if isinstance(value, IntervalTensor):
        return value.log()
    if isinstance(value, torch.Tensor):
        return torch.log(value)
    return math.log(float(value))


def _sqrt(value):
    if isinstance(value, IntervalTensor):
        return value.sqrt()
    if isinstance(value, torch.Tensor):
        return torch.sqrt(value)
    return math.sqrt(float(value))


def _extract_values(x, expected_dim: int):
    values = tuple(x[idx] for idx in range(expected_dim)) if isinstance(x, torch.Tensor) else tuple(x)
    if len(values) != expected_dim:
        raise ValueError(f"Expected {expected_dim} decision variables, received {len(values)}.")
    return values


def _stack_constraints(outputs, x):
    return stack_symbolic_outputs(outputs, x)


def _componentwise_min(values):
    first = values[0]
    if isinstance(first, IntervalTensor):
        lowers = torch.stack(tuple(value.lower for value in values), dim=0)
        uppers = torch.stack(tuple(value.upper for value in values), dim=0)
        return IntervalTensor(lowers.min(dim=0).values, uppers.min(dim=0).values)
    return torch.stack(tuple(values), dim=0).min(dim=0).values


def _normalize_constraints(eq_values, ineq_values):
    return tuple(ineq_values) + tuple(eq_values) + tuple(-value for value in eq_values)


def _identity_reconstruct(point):
    if isinstance(point, torch.Tensor):
        return point.clone()
    return point


def _g01_objective(x):
    value = 5.0 * (x[0] + x[1] + x[2] + x[3]) - 5.0 * (x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3])
    for j in range(4, 13):
        value = value - x[j]
    return value


def _g01_constraints(x):
    return (), (
        2.0 * x[0] + 2.0 * x[1] + x[9] + x[10] - 10.0,
        2.0 * x[0] + 2.0 * x[2] + x[9] + x[11] - 10.0,
        2.0 * x[1] + 2.0 * x[2] + x[10] + x[11] - 10.0,
        -8.0 * x[0] + x[9],
        -8.0 * x[1] + x[10],
        -8.0 * x[2] + x[11],
        -2.0 * x[3] - x[4] + x[9],
        -2.0 * x[5] - x[6] + x[10],
        -2.0 * x[7] - x[8] + x[11],
    )


def _g02_objective(x):
    f1 = 0.0
    f2 = 1.0
    f3 = 0.0
    for j in range(20):
        f1 = f1 + _cos(x[j]) ** 4
        f2 = f2 * _cos(x[j]) * _cos(x[j])
        f3 = f3 + float(j + 1) * x[j] * x[j]
    return -abs((f1 - 2.0 * f2) / _sqrt(f3))


def _g02_constraints(x):
    g1 = 1.0
    g2 = 0.0
    for j in range(20):
        g1 = g1 * x[j]
        g2 = g2 + x[j]
    return (), (0.75 - g1, g2 - 150.0)


def _g03_objective(x):
    value = 1.0
    scale = math.sqrt(10.0)
    for j in range(10):
        value = scale * value * x[j]
    return -value


def _g03_constraints(x):
    total = 0.0
    for j in range(10):
        total = total + x[j] * x[j]
    return (total - 1.0,), ()


def _g04_objective(x):
    return 5.3578547 * x[2] * x[2] + 0.8356891 * x[0] * x[4] + 37.293239 * x[0] - 40792.141


def _g04_constraints(x):
    return (), (
        85.334407 + 0.0056858 * x[1] * x[4] + 0.0006262 * x[0] * x[3] - 0.0022053 * x[2] * x[4] - 92.0,
        -85.334407 - 0.0056858 * x[1] * x[4] - 0.0006262 * x[0] * x[3] + 0.0022053 * x[2] * x[4],
        80.51249 + 0.0071317 * x[1] * x[4] + 0.0029955 * x[0] * x[1] + 0.0021813 * x[2] * x[2] - 110.0,
        -80.51249 - 0.0071317 * x[1] * x[4] - 0.0029955 * x[0] * x[1] - 0.0021813 * x[2] * x[2] + 90.0,
        9.300961 + 0.0047026 * x[2] * x[4] + 0.0012547 * x[0] * x[2] + 0.0019085 * x[2] * x[3] - 25.0,
        -9.300961 - 0.0047026 * x[2] * x[4] - 0.0012547 * x[0] * x[2] - 0.0019085 * x[2] * x[3] + 20.0,
    )


def _g05_objective(x):
    return 3.0 * x[0] + 1e-6 * (x[0] ** 3) + 2.0 * x[1] + (2e-6 / 3.0) * (x[1] ** 3)


def _g05_constraints(x):
    eq = (
        1000.0 * _sin(-x[2] - 0.25) + 1000.0 * _sin(-x[3] - 0.25) + 894.8 - x[0],
        1000.0 * _sin(x[2] - 0.25) + 1000.0 * _sin(x[2] - x[3] - 0.25) + 894.8 - x[1],
        1000.0 * _sin(x[3] - 0.25) + 1000.0 * _sin(x[3] - x[2] - 0.25) + 1294.8,
    )
    ineq = (-x[3] + x[2] - 0.55, -x[2] + x[3] - 0.55)
    return eq, ineq


def _g06_objective(x):
    return (x[0] - 10.0) ** 3 + (x[1] - 20.0) ** 3


def _g06_constraints(x):
    return (), (
        100.0 - (x[0] - 5.0) * (x[0] - 5.0) - (x[1] - 5.0) * (x[1] - 5.0),
        (x[0] - 6.0) * (x[0] - 6.0) + (x[1] - 5.0) * (x[1] - 5.0) - 82.81,
    )


def _g07_objective(x):
    return (
        x[0] * x[0]
        + x[1] * x[1]
        + x[0] * x[1]
        - 14.0 * x[0]
        - 16.0 * x[1]
        + (x[2] - 10.0) * (x[2] - 10.0)
        + 4.0 * (x[3] - 5.0) * (x[3] - 5.0)
        + (x[4] - 3.0) * (x[4] - 3.0)
        + 2.0 * (x[5] - 1.0) * (x[5] - 1.0)
        + 5.0 * x[6] * x[6]
        + 7.0 * (x[7] - 11.0) * (x[7] - 11.0)
        + 2.0 * (x[8] - 10.0) * (x[8] - 10.0)
        + (x[9] - 7.0) * (x[9] - 7.0)
        + 45.0
    )


def _g07_constraints(x):
    return (), (
        -105.0 + 4.0 * x[0] + 5.0 * x[1] - 3.0 * x[6] + 9.0 * x[7],
        10.0 * x[0] - 8.0 * x[1] - 17.0 * x[6] + 2.0 * x[7],
        -8.0 * x[0] + 2.0 * x[1] + 5.0 * x[8] - 2.0 * x[9] - 12.0,
        3.0 * (x[0] - 2.0) * (x[0] - 2.0) + 4.0 * (x[1] - 3.0) * (x[1] - 3.0) + 2.0 * x[2] * x[2] - 7.0 * x[3] - 120.0,
        5.0 * x[0] * x[0] + 8.0 * x[1] + (x[2] - 6.0) * (x[2] - 6.0) - 2.0 * x[3] - 40.0,
        x[0] * x[0] + 2.0 * (x[1] - 2.0) * (x[1] - 2.0) - 2.0 * x[0] * x[1] + 14.0 * x[4] - 6.0 * x[5],
        0.5 * (x[0] - 8.0) * (x[0] - 8.0) + 2.0 * (x[1] - 4.0) * (x[1] - 4.0) + 3.0 * x[4] * x[4] - x[5] - 30.0,
        -3.0 * x[0] + 6.0 * x[1] + 12.0 * (x[8] - 8.0) * (x[8] - 8.0) - 7.0 * x[9],
    )


def _g08_objective(x):
    return -(_sin(2.0 * math.pi * x[0]) ** 3) * _sin(2.0 * math.pi * x[1]) / ((x[0] ** 3) * (x[0] + x[1]))


def _g08_constraints(x):
    return (), (x[0] * x[0] - x[1] + 1.0, 1.0 - x[0] + (x[1] - 4.0) * (x[1] - 4.0))


def _g09_objective(x):
    return (
        (x[0] - 10.0) * (x[0] - 10.0)
        + 5.0 * (x[1] - 12.0) * (x[1] - 12.0)
        + x[2] ** 4
        + 3.0 * (x[3] - 11.0) * (x[3] - 11.0)
        + 10.0 * (x[4] ** 6)
        + 7.0 * x[5] * x[5]
        + x[6] ** 4
        - 4.0 * x[5] * x[6]
        - 10.0 * x[5]
        - 8.0 * x[6]
    )


def _g09_constraints(x):
    return (), (
        -127.0 + 2.0 * x[0] * x[0] + 3.0 * (x[1] ** 4) + x[2] + 4.0 * x[3] * x[3] + 5.0 * x[4],
        -282.0 + 7.0 * x[0] + 3.0 * x[1] + 10.0 * x[2] * x[2] + x[3] - x[4],
        -196.0 + 23.0 * x[0] + x[1] * x[1] + 6.0 * x[5] * x[5] - 8.0 * x[6],
        4.0 * x[0] * x[0] + x[1] * x[1] - 3.0 * x[0] * x[1] + 2.0 * x[2] * x[2] + 5.0 * x[5] - 11.0 * x[6],
    )


def _g10_objective(x):
    return x[0] + x[1] + x[2]


def _g10_constraints(x):
    return (), (
        -1.0 + 0.0025 * (x[3] + x[5]),
        -1.0 + 0.0025 * (x[4] + x[6] - x[3]),
        -1.0 + 0.01 * (x[7] - x[4]),
        -x[0] * x[5] + 833.33252 * x[3] + 100.0 * x[0] - 83333.333,
        -x[1] * x[6] + 1250.0 * x[4] + x[1] * x[3] - 1250.0 * x[3],
        -x[2] * x[7] + 1250000.0 + x[2] * x[4] - 2500.0 * x[4],
    )


def _g11_objective(x):
    return x[0] * x[0] + (x[1] - 1.0) * (x[1] - 1.0)


def _g11_constraints(x):
    return (x[1] - x[0] * x[0],), ()


def _g12_objective(x):
    return -(100.0 - (x[0] - 5.0) * (x[0] - 5.0) - (x[1] - 5.0) * (x[1] - 5.0) - (x[2] - 5.0) * (x[2] - 5.0)) / 100.0


def _g12_constraints(x):
    candidates = []
    for i in range(1, 10):
        for j in range(1, 10):
            for k in range(1, 10):
                candidates.append((x[0] - float(i)) * (x[0] - float(i)) + (x[1] - float(j)) * (x[1] - float(j)) + (x[2] - float(k)) * (x[2] - float(k)) - 0.0625)
    return (), (_componentwise_min(tuple(candidates)),)


def _g13_objective(x):
    return _exp(x[0] * x[1] * x[2] * x[3] * x[4])


def _g13_constraints(x):
    return (
        x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3] + x[4] * x[4] - 10.0,
        x[1] * x[2] - 5.0 * x[3] * x[4],
        x[0] ** 3 + x[1] ** 3 + 1.0,
    ), ()


def _g14_objective(x):
    coeffs = (-6.089, -17.164, -34.054, -5.914, -24.721, -14.986, -24.1, -10.708, -26.662, -22.179)
    sumlog = 0.0
    for i in range(10):
        sumlog = sumlog + x[i]
    total = 0.0
    for i in range(10):
        total = total + x[i] * (coeffs[i] + _log(x[i] / sumlog))
    return total


def _g14_constraints(x):
    return (
        x[0] + 2.0 * x[1] + 2.0 * x[2] + x[5] + x[9] - 2.0,
        x[3] + 2.0 * x[4] + x[5] + x[6] - 1.0,
        x[2] + x[6] + x[7] + 2.0 * x[8] + x[9] - 1.0,
    ), ()


def _g15_objective(x):
    return 1000.0 - x[0] * x[0] - 2.0 * x[1] * x[1] - x[2] * x[2] - x[0] * x[1] - x[0] * x[2]


def _g15_constraints(x):
    return (x[0] * x[0] + x[1] * x[1] + x[2] * x[2] - 25.0, 8.0 * x[0] + 14.0 * x[1] + 7.0 * x[2] - 56.0), ()


def _g16_intermediates(x):
    x1, x2, x3, x4, x5 = x
    c = [0.0] * 17
    y = [0.0] * 17
    y[0] = x2 + x3 + 41.6
    c[0] = 0.024 * x4 - 4.62
    y[1] = 12.5 / c[0] + 12.0
    c[1] = 0.0003535 * x1 * x1 + 0.5311 * x1 + 0.08705 * y[1] * x1
    c[2] = 0.052 * x1 + 78.0 + 0.002377 * y[1] * x1
    y[2] = c[1] / c[2]
    y[3] = 19.0 * y[2]
    c[3] = 0.04782 * (x1 - y[2]) + (0.1956 * (x1 - y[2]) * (x1 - y[2])) / x2 + 0.6376 * y[3] + 1.594 * y[2]
    c[4] = 100.0 * x2
    c[5] = x1 - y[2] - y[3]
    c[6] = 0.95 - c[3] / c[4]
    y[4] = c[5] * c[6]
    y[5] = x1 - y[4] - y[3] - y[2]
    c[7] = (y[4] + y[3]) * 0.995
    y[6] = c[7] / y[0]
    y[7] = c[7] / 3798.0
    c[8] = y[6] - (0.0663 * y[6] / y[7]) - 0.3153
    y[8] = 96.82 / c[8] + 0.321 * y[0]
    y[9] = 1.29 * y[4] + 1.258 * y[3] + 2.29 * y[2] + 1.71 * y[5]
    y[10] = 1.71 * x1 - 0.452 * y[3] + 0.58 * y[2]
    c[9] = 12.3 / 752.3
    c[10] = 1.75 * y[1] * 0.995 * x1
    c[11] = 0.995 * y[9] + 1998.0
    y[11] = c[9] * x1 + c[10] / c[11]
    y[12] = c[11] - 1.75 * y[1]
    y[13] = 3623.0 + 64.4 * x2 + 58.4 * x3 + 146312.0 / (y[8] + x5)
    c[12] = 0.995 * y[9] + 60.8 * x2 + 48.0 * x4 - 0.1121 * y[13] - 5095.0
    y[14] = y[12] / c[12]
    y[15] = 148000.0 - 331000.0 * y[14] + 40.0 * y[12] - 61.0 * y[14] * y[12]
    c[13] = 2324.0 * y[9] - 28740000.0 * y[1]
    y[16] = 14130000.0 - 1328.0 * y[9] - 531.0 * y[10] + c[13] / c[11]
    c[14] = y[12] / y[14] - y[12] / 0.52
    c[15] = 1.104 - 0.72 * y[14]
    c[16] = y[8] + x5
    return c, y


def _g16_objective(x):
    c, y = _g16_intermediates(x)
    value = (
        5.843e-7 * y[16]
        - 1.17e-4 * y[13]
        - 0.1365
        - 2.358e-5 * y[12]
        - 1.502e-6 * y[15]
        - 0.0321 * y[11]
        - 0.004324 * y[4]
        - 1e-4 * (c[14] / c[15])
        - 37.48 * (y[1] / c[11])
    )
    return -value


def _g16_constraints(x):
    _, y = _g16_intermediates(x)
    return (), (
        -y[3] + (0.28 / 0.72) * y[4],
        -1.5 * x[1] + x[2],
        -21.0 + 3496.0 * (y[1] / (0.995 * y[9] + 1998.0)),
        -(62212.0 / (y[8] + x[4])) + 110.6 + y[0],
        213.1 - y[0], y[0] - 405.23,
        17.505 - y[1], y[1] - 1053.6667,
        11.275 - y[2], y[2] - 35.03,
        214.228 - y[3], y[3] - 665.585,
        7.458 - y[4], y[4] - 584.463,
        0.961 - y[5], y[5] - 265.916,
        1.612 - y[6], y[6] - 7.046,
        0.146 - y[7], y[7] - 0.222,
        107.99 - y[8], y[8] - 273.366,
        922.693 - y[9], y[9] - 1286.105,
        926.832 - y[10], y[10] - 1444.046,
        18.766 - y[11], y[11] - 537.141,
        1072.163 - y[12], y[12] - 3247.039,
        8961.448 - y[13], y[13] - 26844.086,
        0.063 - y[14], y[14] - 0.386,
        71084.33 - y[15], y[15] - 140000.0,
        2802713.0 - y[16], y[16] - 12146108.0,
    )


def _g17_objective(x):
    x1, x2, x3, x4, _, x6 = x
    aux1 = 300.0 - (((x3 * x4) * _cos(1.48477 - x6)) - (0.90798 * (x3 ** 2) * _cos(1.47588))) / 131.078
    aux2 = -(((x3 * x4) * _cos(1.48477 + x6)) - (0.90798 * (x4 ** 2) * _cos(1.47588))) / 131.078
    f1 = torch.where(torch.logical_and(x1 >= 0.0, x1 < 300.0), 30.0 * aux1, 31.0 * aux1)
    f2 = torch.where(
        torch.logical_and(x2 >= 0.0, x2 < 100.0),
        28.0 * aux2,
        torch.where(torch.logical_and(x2 >= 100.0, x2 < 200.0), 29.0 * aux2, 30.0 * aux2),
    )
    return f1 + f2


def _g17_constraints(x):
    x1, x2, x3, x4, x5, x6 = x
    aux1 = 300.0 - (((x3 * x4) * _cos(1.48477 - x6)) - (0.90798 * (x3 ** 2) * _cos(1.47588))) / 131.078
    aux2 = -(((x3 * x4) * _cos(1.48477 + x6)) - (0.90798 * (x4 ** 2) * _cos(1.47588))) / 131.078
    aux5 = -(((x3 * x4) * _sin(1.48477 + x6)) - (0.90798 * (x4 ** 2) * _sin(1.47588))) / 131.078
    aux4 = 200.0 - (((x3 * x4) * _sin(1.48477 - x6)) - (0.90798 * (x3 ** 2) * _sin(1.47588))) / 131.078
    return (aux1 - x1, aux2 - x2, aux5 - x5, aux4), ()


def _g18_objective(x):
    return -0.5 * (x[0] * x[3] - x[1] * x[2] + x[2] * x[8] - x[4] * x[8] + x[4] * x[7] - x[5] * x[6])


def _g18_constraints(x):
    return (), (
        -1.0 + x[2] * x[2] + x[3] * x[3],
        -1.0 + x[8] * x[8],
        -1.0 + x[4] * x[4] + x[5] * x[5],
        -1.0 + x[0] * x[0] + (x[1] - x[8]) * (x[1] - x[8]),
        -1.0 + (x[0] - x[4]) * (x[0] - x[4]) + (x[1] - x[5]) * (x[1] - x[5]),
        -1.0 + (x[0] - x[6]) * (x[0] - x[6]) + (x[1] - x[7]) * (x[1] - x[7]),
        -1.0 + (x[2] - x[4]) * (x[2] - x[4]) + (x[3] - x[5]) * (x[3] - x[5]),
        -1.0 + (x[2] - x[6]) * (x[2] - x[6]) + (x[3] - x[7]) * (x[3] - x[7]),
        -1.0 + x[6] * x[6] + (x[7] - x[8]) * (x[7] - x[8]),
        -x[0] * x[3] + x[1] * x[2],
        -x[2] * x[8],
        x[4] * x[8],
        -x[4] * x[7] + x[5] * x[6],
    )


def _g19_objective(x):
    b = (-40.0, -2.0, -0.25, -4.0, -4.0, -1.0, -40.0, -60.0, 5.0, 1.0)
    c = (
        (30.0, -20.0, -10.0, 32.0, -10.0),
        (-20.0, 39.0, -6.0, -31.0, 32.0),
        (-10.0, -6.0, 10.0, -6.0, -10.0),
        (32.0, -31.0, -6.0, 39.0, -20.0),
        (-10.0, 32.0, -10.0, -20.0, 30.0),
    )
    d = (4.0, 8.0, 10.0, 6.0, 2.0)
    sum1 = 0.0
    for i in range(10):
        sum1 = sum1 + b[i] * x[i]
    sum2 = 0.0
    for i in range(5):
        for j in range(5):
            sum2 = sum2 + c[i][j] * x[10 + i] * x[10 + j]
    sum3 = 0.0
    for i in range(5):
        sum3 = sum3 + d[i] * (x[10 + i] ** 3)
    return -(sum1 - sum2 - 2.0 * sum3)


def _g19_constraints(x):
    a = (
        (-16.0, 2.0, 0.0, 1.0, 0.0),
        (0.0, -2.0, 0.0, 0.4, 2.0),
        (-3.5, 0.0, 2.0, 0.0, 0.0),
        (0.0, -2.0, 0.0, -4.0, -1.0),
        (0.0, -9.0, -2.0, 1.0, -2.8),
        (2.0, 0.0, -4.0, 0.0, 0.0),
        (-1.0, -1.0, -1.0, -1.0, -1.0),
        (-1.0, -2.0, -3.0, -2.0, -1.0),
        (1.0, 2.0, 3.0, 4.0, 5.0),
        (1.0, 1.0, 1.0, 1.0, 1.0),
    )
    c = (
        (30.0, -20.0, -10.0, 32.0, -10.0),
        (-20.0, 39.0, -6.0, -31.0, 32.0),
        (-10.0, -6.0, 10.0, -6.0, -10.0),
        (32.0, -31.0, -6.0, 39.0, -20.0),
        (-10.0, 32.0, -10.0, -20.0, 30.0),
    )
    d = (4.0, 8.0, 10.0, 6.0, 2.0)
    e = (-15.0, -27.0, -36.0, -18.0, -12.0)
    ineq = []
    for j in range(5):
        sum1 = 0.0
        for i in range(5):
            sum1 = sum1 + c[i][j] * x[10 + i]
        sum2 = 0.0
        for i in range(10):
            sum2 = sum2 + a[i][j] * x[i]
        ineq.append(-((2.0 * sum1) + (3.0 * d[j] * x[10 + j] * x[10 + j]) + e[j] - sum2))
    return (), tuple(ineq)


def _g20_objective(x):
    a = (0.0693, 0.0577, 0.05, 0.2, 0.26, 0.55, 0.06, 0.1, 0.12, 0.18, 0.1, 0.09) * 2
    total = 0.0
    for j in range(24):
        total = total + a[j] * x[j]
    return total


def _g20_constraints(x):
    b = (44.094, 58.12, 58.12, 137.4, 120.9, 170.9, 62.501, 84.94, 133.425, 82.507, 46.07, 60.097) * 2
    c = (123.7, 31.7, 45.7, 14.7, 84.7, 27.7, 49.7, 7.1, 2.1, 17.7, 0.85, 0.64)
    d = (31.244, 36.12, 34.784, 92.7, 82.7, 91.6, 56.708, 82.7, 80.8, 64.517, 49.4, 49.1)
    e = (0.1, 0.3, 0.4, 0.3, 0.6, 0.3)
    sum1 = 0.0
    for j in range(12):
        sum1 = sum1 + x[j] / b[j]
    sum2 = 0.0
    for j in range(12, 24):
        sum2 = sum2 + x[j] / b[j]
    eq = []
    for i in range(12):
        eq.append((x[i + 12] / (b[i + 12] * sum2)) - ((c[i] * x[i]) / (40.0 * b[i] * sum1)))
    sumtotal = 0.0
    for j in range(24):
        sumtotal = sumtotal + x[j]
    eq.append(sumtotal - 1.0)
    sum1 = 0.0
    for j in range(12):
        sum1 = sum1 + x[j] / d[j]
    sum2 = 0.0
    for j in range(12, 24):
        sum2 = sum2 + x[j] / b[j]
    eq.append(sum1 + (0.7302 * 530.0 * (14.7 / 40.0)) * sum2 - 1.671)
    ineq = []
    for j in range(3):
        ineq.append((x[j] + x[j + 12]) / (sumtotal + e[j]) - 1.0)
    for j in range(3, 6):
        ineq.append((x[j + 3] + x[j + 15]) / (sumtotal + e[j]) - 1.0)
    return tuple(eq), tuple(ineq)


def _g21_objective(x):
    return x[0]


def _g21_constraints(x):
    eq = (
        -300.0 * x[2] + 7500.0 * x[4] - 7500.0 * x[5] - 25.0 * x[3] * x[4] + 25.0 * x[3] * x[5] + x[2] * x[3],
        100.0 * x[1] + 155.365 * x[3] + 2500.0 * x[6] - x[1] * x[3] - 25.0 * x[3] * x[6] - 15536.5,
        -x[4] + _log(-x[3] + 900.0),
        -x[5] + _log(x[3] + 300.0),
        -x[6] + _log(-2.0 * x[3] + 700.0),
    )
    ineq = (-x[0] + 35.0 * (x[1] ** 0.6) + 35.0 * (x[2] ** 0.6),)
    return eq, ineq


def _g22_objective(x):
    return x[0]


def _g22_constraints(x):
    eq = (
        x[4] - 100000.0 * x[7] + 10000000.0,
        x[5] + 100000.0 * x[7] - 100000.0 * x[8],
        x[6] + 100000.0 * x[8] - 50000000.0,
        x[4] + 100000.0 * x[9] - 33000000.0,
        x[5] + 100000.0 * x[10] - 44000000.0,
        x[6] + 100000.0 * x[11] - 66000000.0,
        x[4] - 120.0 * x[1] * x[12],
        x[5] - 80.0 * x[2] * x[13],
        x[6] - 40.0 * x[3] * x[14],
        x[7] - x[10] + x[15],
        x[8] - x[11] + x[16],
        -x[17] + _log(x[9] - 100.0),
        -x[18] + _log(-x[7] + 300.0),
        -x[19] + _log(x[15]),
        -x[20] + _log(-x[8] + 400.0),
        -x[21] + _log(x[16]),
        -x[7] - x[9] + x[12] * x[17] - x[12] * x[18] + 400.0,
        x[7] - x[8] - x[10] + x[13] * x[19] - x[13] * x[20] + 400.0,
        x[8] - x[11] - 4.60517 * x[14] + x[14] * x[21] + 100.0,
    )
    ineq = (-x[0] + (x[1] ** 0.6) + (x[2] ** 0.6) + (x[3] ** 0.6),)
    return eq, ineq


def _g23_objective(x):
    return -9.0 * x[4] - 15.0 * x[7] + 6.0 * x[0] + 16.0 * x[1] + 10.0 * (x[5] + x[6])


def _g23_constraints(x):
    eq = (
        x[0] + x[1] - x[2] - x[3],
        0.03 * x[0] + 0.01 * x[1] - x[8] * (x[2] + x[3]),
        x[2] + x[5] - x[4],
        x[3] + x[6] - x[7],
    )
    ineq = (x[8] * x[2] + 0.02 * x[5] - 0.025 * x[4], x[8] * x[3] + 0.02 * x[6] - 0.015 * x[7])
    return eq, ineq


def _g24_objective(x):
    return -x[0] - x[1]


def _g24_constraints(x):
    return (), (
        -2.0 * (x[0] ** 4) + 8.0 * (x[0] ** 3) - 8.0 * (x[0] ** 2) + x[1] - 2.0,
        -4.0 * (x[0] ** 4) + 32.0 * (x[0] ** 3) - 88.0 * (x[0] ** 2) + 96.0 * x[0] + x[1] - 36.0,
    )


CEC2006_FUNCTIONS = {
    "g01": (_g01_objective, _g01_constraints),
    "g02": (_g02_objective, _g02_constraints),
    "g03": (_g03_objective, _g03_constraints),
    "g04": (_g04_objective, _g04_constraints),
    "g05": (_g05_objective, _g05_constraints),
    "g06": (_g06_objective, _g06_constraints),
    "g07": (_g07_objective, _g07_constraints),
    "g08": (_g08_objective, _g08_constraints),
    "g09": (_g09_objective, _g09_constraints),
    "g10": (_g10_objective, _g10_constraints),
    "g11": (_g11_objective, _g11_constraints),
    "g12": (_g12_objective, _g12_constraints),
    "g13": (_g13_objective, _g13_constraints),
    "g14": (_g14_objective, _g14_constraints),
    "g15": (_g15_objective, _g15_constraints),
    "g16": (_g16_objective, _g16_constraints),
    "g17": (_g17_objective, _g17_constraints),
    "g18": (_g18_objective, _g18_constraints),
    "g19": (_g19_objective, _g19_constraints),
    "g20": (_g20_objective, _g20_constraints),
    "g21": (_g21_objective, _g21_constraints),
    "g22": (_g22_objective, _g22_constraints),
    "g23": (_g23_objective, _g23_constraints),
    "g24": (_g24_objective, _g24_constraints),
}


def load_cec2006_problem(name: str) -> LoadedMinlplibProblem:
    if name not in CEC2006_FUNCTIONS:
        raise KeyError(f"Unknown CEC 2006 benchmark {name!r}.")

    problem_id = int(name[1:])
    lower_bounds, upper_bounds = CEC2006_BOUNDS[problem_id - 1]
    known_solution_values = CEC2006_BEST_KNOWN[problem_id - 1]
    equality_count = CEC2006_EQUALITY_COUNTS[problem_id - 1]
    inequality_count = CEC2006_INEQUALITY_COUNTS[problem_id - 1]
    variable_names = tuple(f"x{i + 1}" for i in range(len(lower_bounds)))
    objective_fn, constraint_fn = CEC2006_FUNCTIONS[name]

    def interval_cost(x):
        return objective_fn(_extract_values(x, len(variable_names)))

    def constraints(x):
        values = _extract_values(x, len(variable_names))
        eq_values, ineq_values = constraint_fn(values)
        outputs = _normalize_constraints(eq_values, ineq_values)
        return _stack_constraints(outputs, x)

    known_point = torch.tensor(known_solution_values, dtype=torch.float64)
    known_value = float(interval_cost(known_point).item())
    constraint_names = tuple(f"g{i + 1}" for i in range(inequality_count)) + tuple(
        name
        for i in range(equality_count)
        for name in (f"h{i + 1}_plus", f"h{i + 1}_minus")
    )

    return LoadedMinlplibProblem(
        name=name,
        parsed_model=None,
        instance_url=CEC2006_PAPER_URL,
        pyomo_url=CEC2006_REFERENCE_URL,
        solution_url=CEC2006_REFERENCE_URL,
        problem_type="NLP",
        objective_operands=CEC2006_OPERATORS.get(name, tuple()),
        variable_names=variable_names,
        full_variable_names=variable_names,
        lower_bounds=tuple(float(value) for value in lower_bounds),
        upper_bounds=tuple(float(value) for value in upper_bounds),
        integer_indices=tuple(),
        interval_cost=interval_cost,
        constraints=constraints,
        constraint_names=constraint_names,
        full_constraint_count=equality_count + inequality_count,
        equality_constraint_count=equality_count,
        eliminated_variable_names=tuple(),
        equality_substitutions=tuple(),
        known_solution_values=known_solution_values,
        known_full_solution_values=known_solution_values,
        known_official_objective=known_value,
        known_minimization_objective=known_value,
        reconstruct_full_point=_identity_reconstruct,
        pyomo_model_builder=lambda: None,
    )


@lru_cache(maxsize=1)
def load_cec2006_benchmarks() -> tuple[LoadedMinlplibProblem, ...]:
    return tuple(load_cec2006_problem(f"g{i:02d}") for i in range(1, 25))


if __name__ == "__main__":
    benchmarks = load_cec2006_benchmarks()
    print("cec2006 benchmark family")
    print(f"  benchmarks: {len(benchmarks)}")
    print(f"  source: {CEC2006_PAPER_URL}")
    print(f"  reference implementation: {CEC2006_REFERENCE_URL}")
