# Optimization problem with hard equality constraints. 
# Condensation is used to replace the equality constraints and replacing the hessian of the transformed problem to identity
import os
import operator
import pickle
import argparse
from pprint import pformat
from typing import List, Dict, Any
from collections import defaultdict, OrderedDict
from datetime import datetime
import inspect
import logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

import jax
from jax import config
config.update("jax_enable_x64", True)
import jax.numpy as jnp
import jax.scipy as jsp
import jax.random as jrandom
from jax import flatten_util, tree_util
from jax.example_libraries import optimizers
from tqdm import tqdm
from ddeint import ddeint

import diffrax 
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

parser = argparse.ArgumentParser("EqualityConstraintMultipleShooting")
parser.add_argument("--system", type = str, default = "LV", help = "The dynamic system to be simulated")
parser.add_argument("--hlayers", type = str, default = "32", help = "The dimensions of hidden layers")
parser.add_argument("--iterations", type = int, default = 1000, help = "The maximum number of iterations to be performed in parameter estimation")
parser.add_argument("--guess", type = str, default = "init", choices = ["init", "ones", "zeros", "expt", "rnd"], help = "Initialization type for the states")
parser.add_argument("--lr", type = float, default = 0.001, help = "The learning rate of adam optimizer")
parser.add_argument("--msg", type = str, default = "", help = "Short description of the simulation")
parser.add_argument("--id", type = str, default = "", help = "Slurm job id")
parser.add_argument("--partition", type = str, default = "", help = "The partition this job is assigned to")
parser.add_argument("--aug", type = int, default = 0, help = "The dimension of the augmented network")
parser.add_argument("--window", type = int, default = 5, help = "The number of points in a shooting interval")
parser.add_argument("--load_dir", type = str, default = ".", help = "Upload parameters from")
parser.add_argument("--optimize", type = int, default = 1, help = "Whether to optimize or simulate MS-NODE")
parser.add_argument("--scale", type = int, default = 0, help = "Whether to apply max scaling or not")
parser.add_argument("--method", type = str, choices = ["CG", "LS"], default = "CG", help = "The inverse method")
parser.add_argument("--auto", type = int, default = 1, help = "Autonomous differential equation ?")
parser.add_argument("--reg", type = float, default = 1., help = "Equality constraint regularization")
parser.add_argument("--sch", type = str, default = "1000000", help = "The step change learning rate schedule")
parser.add_argument("--node", type = int, default = 0, help = "Whether to train node or not")

pargs = parser.parse_args()


_dir = os.path.join("log", pargs.system, str(datetime.now()))
if not os.path.exists(_dir) : os.makedirs(_dir)
divider = "--"*50 # printing separater
logfile = logging.FileHandler(os.path.join(_dir, "training.txt"))
logger.addHandler(logfile)
logger.info(f"devices : {jax.local_devices()}")
logger.info(f"default backend : {jax.default_backend()} \n{divider}")
logger.info(f"{pformat(pargs.__dict__)} \n{divider}")

hlayers = list(map(int, pargs.hlayers.split(", ")))

def save_params(obj, filename : str) -> None :

    with open(os.path.join(_dir, filename), "wb") as file:
        pickle.dump(obj, file)

def load_params(path : str) -> Any :
    with open(path, "rb") as file : 
        data = pickle.load(file)
    return data

def init_params(key : jnp.ndarray, dimensions : List, scale : float = 0.01) -> Dict[str, List[jnp.ndarray]]:
    """
    Initialize parameters that are normally distributed and scaled 
    """
    parameters = defaultdict(list)
    keys = jrandom.split(key, len(dimensions) - 1)
    for m, n, key in zip(dimensions[:-1], dimensions[1:], keys):
        key_weight, key_bias, key_alpha, key_beta, key_gamma = jrandom.split(key, 5)
        sigma =  1./jnp.sqrt(m)
        parameters["weights"].append(scale * jrandom.uniform(key_weight, minval = -sigma, maxval = sigma, shape = (n, m)))
        parameters["bias"].append(scale * jrandom.uniform(key_bias, minval = -sigma, maxval = sigma, shape = (n, )))

        # parameters["alpha"].append(scale * jrandom.uniform(key_alpha, minval = -sigma, maxval = sigma, shape = (n, )))
        # parameters["beta"].append(scale * jrandom.uniform(key_beta, minval = -sigma, maxval = sigma, shape = (n, )))
        # parameters["gamma"].append(scale * jrandom.uniform(key_gamma, minval = -sigma, maxval = sigma, shape = (n, )))

    return parameters


def odeint(afunc, x0, time_span, p):
    # odeint compatible with forward and reverse mode automatic differentiation 
    solution = diffrax.diffeqsolve(
        diffrax.ODETerm(afunc),
        diffrax.Dopri5(),
        t0 = time_span[0], # make sure that initial conditions are at time_span[0]
        t1 = time_span[-1],
        dt0 = None, 
        saveat = diffrax.SaveAt(ts = time_span), 
        y0 = x0, 
        args = p,
        stepsize_controller = diffrax.PIDController(rtol = 1e-6, atol = 1e-8, pcoeff = 0.4, icoeff = 1, dcoeff = 0),
        adjoint = diffrax.DirectAdjoint(),
        max_steps = 10_000
    ).ys

    # return last and total solution
    return solution

def kinetic_osc(t, x, p):
    # https://softwaredominos.com/home/science-technology-and-other-fascinating-topics/the-brusselator-a-mathematical-model-of-chemical-reaction-dynamics/
    a, b, c = 0.8, 2, 0.8
    return jnp.array([
        (a - (b + 1) * x[0] + c * x[0]**2 * x[1]),
        (b * x[0] - c * x[0]**2 * x[1])
    ])

def lotka_volterra(t, x, p):
    return jnp.array([
        p[0] * x[0] - p[1] * x[0] * x[1],
        - p[2] * x[1] + p[4] * x[1] * x[0]
    ])

def osc(t, x, p):
    return jnp.array([
        -0.1 * x[0]**3 + 2 * x[1]**3,
        -2 * x[0]**3 - 0.1 * x[1]**3
    ])

def van_der_pol(t, x, p):
    # https://github.com/dynamicslab/pysindy/blob/master/pysindy/utils/odes.py
    p = [0.5]
    return jnp.array([
        x[1], 
        p[0] * (1 - x[0] ** 2) * x[1] - x[0]
    ])

def goodwin(t, x, p):
    # https://utoronto.scholaris.ca/server/api/core/bitstreams/f557ed43-1f11-4949-854d-feb192355263/content
    a, A, b, alpha, beta, gamma, sigma, delta = 3.4884, 2.15, 0.0969, 0.0969, 0.0581, 0.0969, 10, 0.0775       
    return jnp.array([
        a / (A + x[2]**sigma) - b * x[0],
        alpha * x[0] - beta * x[1],
        gamma * x[1] - delta * x[2]
    ])

def calcium(t, x, p):
    # https://utoronto.scholaris.ca/server/api/core/bitstreams/f557ed43-1f11-4949-854d-feb192355263/content
    (
        k1, k2, k3, k4, k5, k6, 
        k7, k8, k9, k10, k11, km1, 
        km2, km3, km4, km5, km6
    ) = 0.09, 2, 1.27, 3.73, 1.27, 32.24, 2, 0.05, 13.58, 153, 4.85, 0.19, 0.73, 29.09, 2.67, 0.16, 0.05
    
    return jnp.array([
        k1 + k2 * x[0] - k3 * x[1] * x[0] / (x[0] + km1) - k4 * x[2] * x[0] / (x[0] + km2),
        k5 * x[0] - k6 * x[1] / (x[1] + km3),
        k7 * x[1] * x[2] * x[3] / (x[3] + km4) + k8 * x[1] + k9 * x[0] - k10 * x[2] / (x[2] + km5) - k11 * x[2] / (x[2] + km6),
        -k7 * x[1] * x[2] * x[3] / (x[3] + km4) + k11 * x[2] / (x[2] + km6)
    ])

def km(_x, t) -> jnp.ndarray :
    # https://utoronto.scholaris.ca/server/api/core/bitstreams/f557ed43-1f11-4949-854d-feb192355263/content

    tau1, tau2 = 1, 10

    x = _x(t)
    x1 = _x(t - tau1)
    x2 = _x(t - tau2)

    return jnp.array([
        - x[0] * x1[1] + x2[1],
        x[0] * x1[1] - x[1],
        x[1] - x2[1]
    ])

def zebra(t, x, p):
    # https://utoronto.scholaris.ca/server/api/core/bitstreams/f557ed43-1f11-4949-854d-feb192355263/content
    a, b = 0.7934, 0.0411
    p1, p2, p3, p4, p5, p6, p7 = 5, 0.286, -5.095e-3, -3.748e-4, -1.255e-1, -5.919e-3, -5.737e-3
    return jnp.array([
        p1 + p2 * x[0] + p3 * x[0]**2 + p4 * x[0]**3 + p5 * x[1] + p6 * x[0] * x[1], 
        a + b * x[0] + p7 * x[1]
    ])

def cstr(t, x, p):

    V = 100 # L
    q = 100 # L/min
    c_inlet = 1 # mol /L
    T_inlet = 350 # K
    density = 1000 # g/L
    heat_capacity = 0.239 # J /g /K
    enthalpy = -5*10**4 # j /mol
    activation = 8750 # K (E/R)
    rate = 7.2*10**10 # min-1
    heat_transfer = 5*10**4 # j/min/K
    
    return jnp.array([
        q * (c_inlet - x[0]) / V - rate * jnp.exp(-activation / x[1]) * x[0],
        q * (T_inlet - x[1]) / V - enthalpy * rate * jnp.exp(-activation / x[1]) * x[0] / (density*heat_capacity) + heat_transfer * (x[2] - x[1]) / (V * density * heat_capacity), 
        305 * jnp.cos(jnp.pi * t / 5) * jnp.pi / 5 / 125
    ])

def oregonator(t, x, p):
    epsilon, f, q, phi = 0.1, 1.4, 0.002, 0.1
    u, v, w = x
    return jnp.array([
        (1 / epsilon) * (u * (1 - u) - f * v * (u - q) / (u + q)), 
        u - v,
        phi * (v - w)
    ])

def mhd(t, x, p):
    # https://github.com/dynamicslab/pysindy/blob/master/pysindy/utils/odes.py#L352
    # Carbone and Veltri triadic MHD model
    nu, mu, sigma = 0, 0, 0
    return jnp.array([
        -2 * nu * x[0] + 4.0 * (x[1] * x[2] - x[4] * x[5]),
        -5 * nu * x[1] - 7.0 * (x[0] * x[2] - x[3] * x[5]),
        -9 * nu * x[2] + 3.0 * (x[0] * x[1] - x[3] * x[4]),
        -2 * mu * x[4] + 2.0 * (x[5] * x[1] - x[2] * x[4]),
        -5 * mu * x[4] + sigma * x[5] + 5.0 * (x[2] * x[3] - x[0] * x[5]),
        -9 * mu * x[5] + sigma * x[4] + 9.0 * (x[4] * x[0] - x[1] * x[3]),
    ])

def double_pendulum(t, x, p) : 
    # https://github.com/dynamicslab/pysindy/blob/master/pysindy/utils/odes.py#L352
    m1, m2, a1, a2, L1, L2, I1, I2, g, k1, k2 = 0.2704, 0.2056, 0.191, 0.1621, 0.2667, 0.2667, 0.003, 0.0011, 9.81, 0, 0
    return jnp.array([
        x[2],
        x[3],
        (
            L1 * a2**2 * g * m2**2 * jnp.sin(x[0])
            - 2 * L1 * a2**3 * x[3] ** 2 * m2**2 * jnp.sin(x[0] - x[1])
            + 2 * I2 * L1 * g * m2 * jnp.sin(x[0])
            + L1 * a2**2 * g * m2**2 * jnp.sin(x[0] - 2 * x[1])
            + 2 * I2 * a1 * g * m1 * jnp.sin(x[0])
            - (L1 * a2 * x[2] * m2) ** 2 * jnp.sin(2 * (x[0] - x[1]))
            - 2 * I2 * L1 * a2 * x[3] ** 2 * m2 * jnp.sin(x[0] - x[1])
            + 2 * a1 * a2**2 * g * m1 * m2 * jnp.sin(x[0])
        )
        / (
            2 * I1 * I2
            + (L1 * a2 * m2) ** 2
            + 2 * I2 * L1**2 * m2
            + 2 * I2 * a1**2 * m1
            + 2 * I1 * a2**2 * m2
            - (L1 * a2 * m2) ** 2 * jnp.cos(2 * (x[0] - x[1]))
            + 2 * (a1 * a2) ** 2 * m1 * m2
        ),
        (
            a2 * m2 * (
                2 * I1 * g * jnp.sin(x[1])
                + 2 * L1**3 * x[2] ** 2 * m2 * jnp.sin(x[0] - x[1])
                + 2 * L1**2 * g * m2 * jnp.sin(x[1])
                + 2 * I1 * L1 * x[2] ** 2 * jnp.sin(x[0] - x[1])
                + 2 * a1**2 * g * m1 * jnp.sin(x[1])
                + L1**2 * a2 * x[3] ** 2 * m2 * jnp.sin(2 * (x[0] - x[1]))
                + 2 * L1 * a1**2 * x[2] ** 2 * m1 * jnp.sin(x[0] - x[1])
                - 2 * L1**2 * g * m2 * jnp.cos(x[0] - x[1]) * jnp.sin(x[0])
                - 2 * L1 * a1 * g * m1 * jnp.cos(x[0] - x[1]) * jnp.sin(x[0])
            )
        )
        / (
            2 * (
                I1 * I2 + (L1 * a2 * m2) ** 2 + I2 * L1**2 * m2
                + I2 * a1**2 * m1 + I1 * a2**2 * m2
                - (L1 * a2 * m2) ** 2 * jnp.cos(x[0] - x[1]) ** 2
                + a1**2 * a2**2 * m1 * m2
            )
        ),
    ])

def FitzHughNagumo(t, x, p):
    # https://utoronto.scholaris.ca/server/api/core/bitstreams/f557ed43-1f11-4949-854d-feb192355263/content
    a, b, c = 0.2, 0.2, 3.5
    return jnp.array([
        c * (x[0] - x[0]**3 / 3 + x[1]),
        - (x[0] - a + b * x[2]) / c
    ])

def glycolysis(t, S, p):
    # https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1007575
    
    (
        J0, k1, k2, k3, k4, k5, k6, k, kappa, q, K1, psi, N, A
    ) = 2.5, 100, 6, 16, 100, 1.28, 12, 1.8, 13, 4, 0.52, 0.1, 1, 4 

    S1, S2, S3, S4, S5, S6, S7 = S
    phi = k1 * S1 * S6 / (1 + (S6 / K1)**q)
    
    return jnp.array([
        J0 - phi,
        2 * phi - k2 * S2 * (N - S5) - k6 * S2 * S5,
        k2 * S2 * (N - S5) - k3 * S3 * (A - S6),
        k3 * S3 * (A - S6) - k4 * S4 * S5 - kappa * (S4 - S7),
        k2 * S2 * (N - S5) - k4 * S4 * S5 - k6 * S2 * S5,
        -2 * phi + 2 * k3 * S3 * (A - S6) - k5 * S6,
        psi * kappa * (S4 - S7) - k * S7,
    ])

def HodgkinHuxley(t, x, p):
    # https://shanferns.github.io/Tutorial_file/Tutorial_1/Action_potentials_tut_part_2.html

    Vm, n, m, h = x  # Unpack state variables
    
    # Model parameters
    Cm = 1.0     # μF/cm^2
    gNa = 120.0  # mS/cm^2
    gK = 36.0    # mS/cm^2
    gL = 0.3     # mS/cm^2
    ENa = 50.0   # mV
    EK = -77.0   # mV
    EL = -50.0   # mV
    I_ext = 10

    # Gating kinetics
    alpha_n = 0.01 * (Vm + 55) / (1 - jnp.exp(-(Vm + 55) / 10))
    beta_n = 0.125 * jnp.exp(-(Vm + 65) / 80)
    alpha_m = 0.1 * (Vm + 40) / (1 - jnp.exp(-(Vm + 40) / 10))
    beta_m = 4 * jnp.exp(-(Vm + 65) / 18)
    alpha_h = 0.07 * jnp.exp(-(Vm + 65) / 20)
    beta_h = 1 / (1 + jnp.exp(-(Vm + 35) / 10))
    
    # Ionic currents
    I_Na = gNa * m**3 * h * (Vm - ENa)
    I_K = gK * n**4 * (Vm - EK)
    I_L = gL * (Vm - EL)
    
    return jnp.array([
        (1 / Cm) * (-I_Na - I_K - I_L + I_ext),
        alpha_n * (1 - n) - beta_n * n,
        alpha_m * (1 - m) - beta_m * m,
        alpha_h * (1 - h) - beta_h * h
    ])

def Aizawa(t, x, p):
    # https://arxiv.org/pdf/2310.05573
    return jnp.array([
        - 3.5 * x[1] + x[0] * (-0.7 + x[2]), 
        3.5 * x[0] + x[1] * (-0.7 + x[2]), 
        0.95 * x[2] + 0.65 + 0.1 * x[0]**3 * x[2] - x[2]**3 / 3 - (x[0]**2 + x[1]**2) * (0.25 * x[2] + 1)
    ]) 

def DampedDoubleWellOscillator(t, x, p):
    # https://arxiv.org/pdf/2310.05573
    return jnp.array([
        x[1], 
        - 0.18 * x[1] - x[0]**3 + x[0]
    ])

def RosslerAttractorPeriodic(t, x, p):
    # https://arxiv.org/pdf/2310.05573 
    return jnp.array([
        5 * (-x[1] - x[2]), 
        5 * (0.1 * x[1] + x[0]),
        5 * (0.2 + x[2] * (- 5.7 + x[0]))
    ])

def CellCycleTyson(t, x, p):
    # https://arxiv.org/pdf/2310.05573 
    return jnp.array([
        15.3 * (0.001 + x[0]**2) * (- x[0] + x[1]) - x[0], 
        0.3 - x[0]
    ])

def ChlorineDioxideReaction(t, x, p):
    # https://arxiv.org/pdf/2310.05573 
    return jnp.array([
        8.9 - 4 * x[0] * x[1] / (x[0]**2 + 1) - x[0], 
        1.4 * x[0] * (- x[1] / (x[0]**2 + 1) + 1)
    ])

def RotationalShearFlow(t, x, p):
    # https://arxiv.org/pdf/2310.05573 
    return jnp.array([
        jnp.cos(x[0]) * jnp.cos(x[1]) / jnp.sin(x[1]), 
        (4.2 * jnp.sin(x[1])**2 + jnp.cos(x[1])**2) * jnp.sin(x[0])
    ])


if pargs.system == "KOSC" :
    nx = 2
    system = kinetic_osc
    xinit = jnp.array([2., 1.])
    time_span = jnp.arange(0, 20, 0.1)
elif pargs.system == "GW" : 
    nx = 3
    system = goodwin
    xinit = jnp.array([0.3617, 0.9137, 1.3934])
    time_span = jnp.arange(0, 80, 0.1)
elif pargs.system == "CAL" : 
    nx = 4
    system = calcium 
    xinit = jnp.array([0.12, 0.31, 0.0058, 4.3])
    time_span = jnp.arange(0, 30, 0.1)
elif pargs.system == "LV" : 
    nx = 2
    system = lotka_volterra 
    # xinit = jnp.array([1., 1.])
    xinit = jnp.array([2, 2.])
    time_span = jnp.arange(0, 20, 0.1)
elif pargs.system == "VDP" :
    nx = 2 
    system = van_der_pol 
    xinit = jnp.array([1., 1.])
    time_span = jnp.arange(0, 20., 0.1)
elif pargs.system == "OSC" : 
    nx = 2
    system = osc 
    xinit = jnp.array([1., 1.])
    time_span = jnp.arange(0, 40., 0.1)
elif pargs.system == "ZF" : 
    nx = 2
    system = zebra 
    xinit = jnp.array([-20.5693, 28.1786])
    time_span = jnp.arange(0, 500., 1)
elif pargs.system == "KM" :
    # DDE system
    nx = 3
    system = km
    xinit = jnp.array([5, 0.1, 1])
    time_span = jnp.arange(0, 40, 0.1)
elif pargs.system == "CSTR" : 
    nx = 3
    system = cstr
    xinit = jnp.array([0.5, 350, 305])
    time_span = jnp.arange(0, 20, 0.1)
elif pargs.system == "ORG" : 
    nx = 3
    system = oregonator
    xinit = jnp.array([0.1, 0.1, 0.1])
    time_span = jnp.arange(0, 20, 0.1)
elif pargs.system == "MHD" :
    nx = 6
    system = mhd
    xinit = 0.1 * jnp.array([1, 2, 3, 4, 5, 6.])
    time_span = jnp.arange(0, 20, 0.1)
elif pargs.system == "DP" :
    nx = 4
    system = double_pendulum
    xinit = jnp.array([jnp.pi+1.2, jnp.pi-0.6, 0, 0])
    time_span = jnp.arange(0, 10, 0.1)
elif pargs.system == "FHN" : 
    nx = 2
    system = FitzHughNagumo
    xinit = jnp.array([-1, 1])
    time_span = jnp.arange(0, 20, 0.1)
elif pargs.system == "GLY" : 
    nx = 7
    system = glycolysis
    xinit = jnp.array([0.501, 1.955, 0.198, 0.148, 0.161, 0.161, 0.064])
    time_span = jnp.arange(0, 5, 0.1)
elif pargs.system == "HH" :
    nx = 4
    system = HodgkinHuxley
    xinit = jnp.array([-5, 0.317, 0.05, 0.6])
    time_span = jnp.arange(0, 40, 0.1)
elif pargs.system == "AZ" :
    nx = 3
    system = Aizawa
    xinit = jnp.array([0.1, 0.05, 0.05])
    time_span = jnp.arange(0, 40, 0.1)
elif pargs.system == "DW" :
    nx = 2
    system = DampedDoubleWellOscillator
    xinit = jnp.array([-1.8, -1.8])
    time_span = jnp.arange(0, 20, 0.1)
elif pargs.system == "RAP" :
    nx = 3
    system = RosslerAttractorPeriodic
    xinit = jnp.array([2.3, 1.1, 0.8])
    time_span = jnp.arange(0, 10, 0.1)
elif pargs.system == "CCT" :
    nx = 2
    system = CellCycleTyson
    xinit = jnp.array([0.8, 0.3])
    time_span = jnp.arange(0, 20, 0.1)
elif pargs.system == "CDR" :
    nx = 2
    system = ChlorineDioxideReaction
    xinit = jnp.array([0.2, 0.35])
    time_span = jnp.arange(0, 20, 0.1)
elif pargs.system == "RSF" :
    nx = 2
    system = RotationalShearFlow
    xinit = jnp.array([1.13, - 0.3])
    time_span = jnp.arange(0, 10, 0.1)
else : 
    assert False, f"System {pargs.system} undefined"

# Divide time_span into intervals with window points
window = pargs.window
ntotal = len(time_span)
intervals = (ntotal + window - 1 ) // window
splits = jnp.array_split(time_span, jnp.arange(window, ntotal, window)) # divide the array into equal parts except the last one
splits[-1] = jnp.pad(splits[-1], (0, window - len(splits[-1])), "maximum") # pad the last array with last time point
time_intervals = jnp.vstack(splits)
time_intervals = jnp.column_stack((
    jnp.concatenate((time_intervals[0, :1], time_intervals[:-1, -1])), 
    time_intervals))

p_actual = jnp.array([1.5, 1.0, 1.0, 1.0])
if pargs.system == "KM" :
    target = ddeint(system, lambda *args : xinit , time_span)
else : 
    target = odeint(system, xinit, time_span, p_actual)

scaling = jnp.max(target, axis = 0) if pargs.scale else jnp.ones(nx) 
target /= scaling

# testing data
time_extra = time_span[-1] + time_span # jnp.arange(0, 100, 0.1) # 
time_stack = jnp.concatenate((time_span, time_extra[1:]))
extra_pts = len(time_extra)

if pargs.system == "KM" : 
    target_stack = ddeint(system, lambda * args : xinit, time_stack)
    target_stack /= scaling
else : 
    target_extra = odeint(system, target[-1] * scaling, time_extra, p_actual)
    target_extra /= scaling
    target_stack = jnp.vstack((target, target_extra[1:]))


# plot solution
fig, ax = plt.subplots(round(nx/2), 2)
ax = ax.flatten()
for i in range(nx) :
    ax[i].plot(time_span, target[:, i], label = f"y{i}")
    ax[i].legend()

plt.savefig(os.path.join(_dir, "Target"))
plt.close()


def mlp(x, p):
    n = len(p["weights"])
    for i, (weight, bias) in enumerate(zip(p["weights"], p["bias"])):
        x = jnp.dot(weight, x) + bias
        if i < n - 1 :
            # x = jnp.where(x <= 0, 0., x)
            x = jnp.tanh(x)
            # x = alpha * jnp.tanh(beta * x) + gamma 
    return x

def foo(t, x, p) : 
    if not pargs.auto : x = jnp.concatenate((x, jnp.atleast_1d(t)))
    if naug > 0 : 
        return jnp.concatenate([mlp(x, p[f"nx{i + 1}"]) for i in range(nx)] + [- 0.01 * x[-naug:]]) # return mlp(x, p) # 
    else : 
        return jnp.concatenate([mlp(x, p[f"nx{i + 1}"]) for i in range(nx)])
    
key = jrandom.PRNGKey(20)
*keys, key = jrandom.split(key, 10)
naug = pargs.aug

# shape = (intervals + 1, nx + naug)
if pargs.load_dir == "." :
    
    if pargs.guess == "rnd" : 
        x_guess = jnp.column_stack((jrandom.normal(key, shape = (intervals + 1, nx )), jnp.zeros(shape = (intervals + 1, naug)))) # random initialization 
    elif pargs.guess == "init" : 
        x_guess = jnp.tile(jnp.concatenate((target[0], jnp.zeros(shape = (naug, )))), (intervals + 1, 1)) # initial conditions
    elif pargs.guess == "expt" : 
        x_guess = jnp.column_stack((jnp.vstack((target[::pargs.window], target[-1])), jnp.zeros(shape = (intervals + 1, naug)))) # initialize with measurements
    elif pargs.guess == "ones" : 
        x_guess = jnp.column_stack((1 * jnp.ones(shape = (intervals + 1, nx)), jnp.zeros(shape = (intervals + 1, naug)))) # initilialize as ones

    p_guess = {f"nx{i + 1}" : init_params(keys[0], [nx + naug + (0 if pargs.auto else 1), *hlayers, 1], scale = 0.01) for i in range(nx)}
    # p_guess = init_params(keys[0], [nx + naug + (0 if pargs.auto else 1), *hlayers, nx], scale = 0.01)

    lam_guess = jnp.ones_like(x_guess)
    opt_state = None

else : 
    data = load_params(pargs.load_dir)
    x_guess = data["xopt"]
    p_guess = data["popt"]
    lam_guess = data["lamopt"]
    opt_state = data["opt_state"]


flatten_x, unravel_x = flatten_util.ravel_pytree(x_guess)
flatten_p, unravel_p = flatten_util.ravel_pytree(p_guess)
flatten_lam, unravel_lam = flatten_util.ravel_pytree(lam_guess)

logger.info(f"{divider} \n{inspect.getsource(system)}")
logger.info(f"{divider} \n{inspect.getsource(mlp)}")
logger.info(f"{divider} \n{inspect.getsource(foo)}")
logger.info(f"{divider} \nInitial states : {x_guess}")
logger.info(f"{divider} \nInitial parameters shapes : {tree_util.tree_map(operator.attrgetter('shape'), p_guess)}")


def equality_constraints(x, p, time_intervals, target):
    # x and p are unravelled
    sol = jax.vmap(lambda x0, ts : odeint(foo, x0, ts, p))(x[:-1], time_intervals)
    return jnp.vstack([x[0] - jnp.concatenate((target[0], jnp.zeros(shape = (naug, )))), *(x[1:] - sol[:, -1, :])]), sol # the order in which equality constraints are written matters

def objective_equality_constraints(x, p, time_intervals, target):
    x, p = unravel_x(x), unravel_p(p)
    g, sol = equality_constraints(x, p, time_intervals, target)
    return jnp.mean((jnp.vstack(sol[:, 1:, :])[:ntotal, :nx] - target)**2), g.flatten(), sol

def gradient(x, p, lam, time_intervals, target):
    
    N = intervals

    def _eq(x, p):
        g = equality_constraints(unravel_x(x), unravel_p(p), time_intervals, target)[0]
        return g.flatten()

    def lagrangian(x, p):
        f, g, _ = objective_equality_constraints(x, p, time_intervals, target)
        return f + pargs.reg * jnp.dot(lam, g), (f, g)
    
    _, (f, g) = lagrangian(x, p)
    L_x, L_p = jax.jacobian(lagrangian, argnums = (0, 1), has_aux = True)(x, p)[0]

    # jvp_L_zz = lambda xv, pv : jax.jvp(jax.grad(lambda _x, _p : lagrangian(_x, _p)[0], argnums = (0, 1)), (x, p), (xv, pv))[-1]
    # jvp_Lxx = lambda v : jax.jvp(jax.grad(lambda _x : lagrangian(_x, p)[0]), (x, ), (v, ))[-1]

    def _odeint(afunc, x0, time_span, p):
        # x is unraveled but p is not
        return odeint(afunc, x0, time_span, unravel_p(p))[-1]

    """
    def left_solve(v):
        # Computes - (v.T g_x^{-1} g_p).T using reverse mode automatic differentiation.
        # O(T) algorithm, where T is the number of intervals 
        # v shape (nx*T, )
        _x, v = tree_util.tree_map(unravel_x, (x, v))
        yinit = - v[-1]
        winit = jnp.zeros_like(p)

        def scan_fun(carry, xs):
            _y, _w = carry
            _x, _time, _v = xs
            _, f_vjp = jax.vjp(lambda _x0, _p : _odeint(foo, _x0, _time, _p), _x, p)
            dy, dw = f_vjp(_y)
            return (dy - _v, _w + dw), None
        
        final, _ = jax.lax.scan(scan_fun, (yinit, winit), (_x[:-1], time_intervals, v[:-1]), reverse = True)
        return final[-1] # shape = (p, )

    def right_solve(v):
        # Computes - g_x^{-1} g_p v using forward mode automatic differentiation. 
        # O(T) algorithm, where T is the number of intervals
        # v shape (p, )
        _x = unravel_x(x)
        yinit = jnp.zeros_like(_x[0])
        
        def scan_fun(carry, xs):
            _x, _time = xs
            tangent = jax.jvp(lambda _x0, _p : _odeint(foo, _x0, _time, _p), (_x, p), (carry, - v))[-1]             
            return tangent, tangent
        
        _, sol = jax.lax.scan(scan_fun, yinit, (_x[:-1], time_intervals))
        
        return jnp.vstack([yinit, *sol]).flatten() # shape (nx*T, ) 

    def _right_solve(v):
        # Computes - g_x^{-1} v using forward mode automatic differentiation (jvps). 
        # O(T) algorithm, where T is the number of intervals
        # v shape (nx*T, )
        _x, v = tree_util.tree_map(unravel_x, (x, v))
        yinit = - v[0]
        
        def scan_fun(carry, xs):
            _x, _time, _v = xs
            tangent = jax.jvp(lambda _x0 : _odeint(foo, _x0, _time, p), (_x, ), (carry, ))[-1] - _v             
            return tangent, tangent
        
        _, sol = jax.lax.scan(scan_fun, yinit, (_x[:-1], time_intervals, v[1:]))
        
        return jnp.vstack([yinit, *sol]).flatten() # shape (nx*T, ) 
    
    def _left_solve(v):
        # Computes - (v.T g_x^{-1}).T using reverse mode automatic differentiation (vjps).
        # O(T) algorithm, where T is the number of intervals
        # v shape (nx*T, )
        _x, v = tree_util.tree_map(unravel_x, (x, v))
        yinit = - v[-1]
        
        def scan_fun(carry, xs):
            _x, _time, _v = xs
            _, f_vjp = jax.vjp(lambda _x0 : _odeint(foo, _x0, _time, p), _x)
            y = f_vjp(carry)[0] - _v
            return y, y
            
        _, sol = jax.lax.scan(scan_fun, yinit, (_x[:-1], time_intervals, v[:-1]), reverse = True)
        return jnp.vstack([sol, yinit]).flatten() # shape (nx*T, ) 
    
    a = _right_solve(g)

    def hvp_sgd(v):
        # v shape (p, )
        _v = right_solve(v)
        return left_solve(_v) + v

    if False : 
        dp_cg =  - jsp.sparse.linalg.cg(hvp_sgd, left_solve(a + L_x) + L_p )[0] # conjugate gradient solve
        A = right_solve(dp_cg)
        dx_cg = A + a
        dlam_cg = _left_solve(A + a + L_x) # lxp dp
    """ 

    g, g_jvp = jax.linearize(_eq, x, p)
    g_vjp = jax.vjp(_eq, x, p)[-1]
    
    def hvp(v):
        v_gx, v_gp = g_vjp(v)
        return g_jvp(v_gx, v_gp)

    if pargs.method == "LS" : 
        g_p = jax.jacrev(_eq, argnums = 1)(x, p)
        # g_x = jax.jacfwd(_eq, argnums = 0)(x, p) # naive approach
        
        # sparsity exploiting approach
        def sparse_jacfwd(x):
            V = jnp.tile(jnp.eye(nx), (1, N + 1))
            _jac_x_sparse = jax.vmap(lambda v : g_jvp(v, jnp.zeros_like(p)))(V)
            I = jnp.eye((N + 1) * nx)
            return jnp.roll(jsp.linalg.block_diag(*jnp.array_split(_jac_x_sparse.T, N + 1)) - I, - nx, axis = 1) + I

        g_x = sparse_jacfwd(x)
        # jax.debug.print("All close {}", jnp.allclose(g_x, _g_x))
        dlam_cg = jsp.linalg.solve(g_x @ g_x.T + g_p @ g_p.T, g - g_jvp(L_x, L_p), assume_a = "sym")
    else : 
        dlam_cg = jsp.sparse.linalg.cg(hvp, g - g_jvp(L_x, L_p))[0]
    
    gx_dlam, gp_dlam = g_vjp(dlam_cg)
    dx_cg = - L_x - gx_dlam
    dp_cg = - L_p - gp_dlam

    return dx_cg, dp_cg, dlam_cg

logger.info(f"{divider} \n{inspect.getsource(equality_constraints)}")
logger.info(f"{divider} \n{inspect.getsource(objective_equality_constraints)}")
logger.info(f"{divider} \n{inspect.getsource(gradient)}")
_gradient = jax.jit(lambda _x, _p, _lam : gradient(_x, _p, _lam, time_intervals, target))

def steps(flatten_x, flatten_p, flatten_lam, lr, maxiter, opt_state = None):

    # Lists to store resutls 
    alist_obj, alist_con, alist_test = [], [], OrderedDict()

    iteration = 0
    x, p, lam = flatten_x, flatten_p, flatten_lam

    boundaries = list(map(int, pargs.sch.split(", ")))
    values = [lr] + [0.1**(i + 1) * lr for i, _ in enumerate(boundaries)]
    _opt_init, _opt_update, _get_params = optimizers.adam(optimizers.piecewise_constant(boundaries, values))
    if opt_state is None : 
        opt_state = _opt_init((x, p, lam))
    
    progress_bar = tqdm(range(maxiter), file = open(os.devnull, "w"))
    logger.info(f"{divider} \nStarting Optimization")
    for iteration in progress_bar :
        
        if iteration % 50 == 0 : logger.info(str(progress_bar))
        # implement adam steps
        x, p, lam = _get_params(opt_state)
        f, g, sol = objective_equality_constraints(x, p, time_intervals, target)

        gnorm = jnp.linalg.norm(g, jnp.inf)
        alist_obj.append(f)
        alist_con.append(gnorm)
        logger.info(f"iteration {iteration} : objective, {f}, equality constraint loss {gnorm}, Lagrangian {f + pargs.reg * jnp.dot(lam, g)}")
        
        if iteration % 50 == 0 and pargs.system != "KM" :  
            try : 
                traj_extra = odeint(foo, sol[-1, -1], time_extra, unravel_p(p))
            except : 
                traj_extra = None
            else : 
                if traj_extra is not None :
                    test_loss = jnp.mean((target_stack[-extra_pts :, :] - traj_extra)**2)
                    logger.info(f"Test loss {test_loss}")
                    alist_test[iteration] = test_loss

        dx, dp, dlam = _gradient(x, p, lam)
        logger.info(f"Gradient norm x : {jnp.linalg.norm(dx)}, p : {jnp.linalg.norm(dp)}, lam : {jnp.linalg.norm(dlam)}")
        opt_state =  _opt_update(iteration, (-dx, -dp, -dlam), opt_state)
        logger.info(f"{divider}")


    with plt.style.context(["science", "notebook", "bright"]):
        
        fig, ax = plt.subplots(1, 3, figsize = (20, 5)) 
        fig.subplots_adjust(wspace = 0.4)
        ax[0].plot(range(maxiter), alist_obj, "o", markersize = 2)
        ax[1].plot(range(maxiter), alist_con, "o", markersize = 2)
        ax[2].plot(list(alist_test.keys()), list(alist_test.values()), "o", markersize = 2)

        ax[0].set(xlabel = "Iteration", ylabel = "Training Loss")
        ax[1].set(xlabel = "Iteration", ylabel = "Constraint Violation")
        ax[2].set(xlabel = "Iteration", ylabel = "Testing Loss")

        formatter = mticker.FuncFormatter(lambda x, pos : f'{x:.2e}')
        ax[0].set_yscale("symlog", linthresh = 1)
        ax[0].yaxis.set_major_formatter(formatter)
        
        ax[1].set_yscale("symlog", linthresh = 1)
        ax[1].yaxis.set_major_formatter(formatter)

        ax[2].set_yscale("symlog", linthresh = 1)
        ax[2].yaxis.set_major_formatter(formatter)
        
        plt.savefig(os.path.join(_dir, "Training"))

    logger.info(f"{divider} \nEnding Optimization")
    return x, p, lam, opt_state


learning = pargs.lr
iterations = pargs.iterations
logger.info(f"{divider} \n{inspect.getsource(steps)}")
logger.info(f"Intervals : {intervals}")
logger.info(f"Learning rate : {learning}, Max Iterations {iterations}")

if pargs.optimize : 

    xopt, popt, lamopt, opt_state = steps(
        flatten_x, 
        flatten_p, 
        flatten_lam, 
        learning, 
        iterations,
        opt_state
    )

else : 
    xopt, popt, lamopt = flatten_x, flatten_p, flatten_lam


# saving parameters
save_params({"xopt" : unravel_x(xopt), "popt" : unravel_p(popt), "lamopt" : unravel_lam(lamopt), "opt_state" : opt_state}, "params")

# plotting results
loss, g, traj = objective_equality_constraints(xopt, popt, time_intervals, target)
logger.info(f"{divider}")
logger.info(f"Training (MSE) : {loss}, Primal infeasibility {jnp.linalg.norm(g, jnp.inf)}")
traj = jnp.vstack(traj[:, 1:, :])[:ntotal]

# predictions 
with plt.style.context(["science", "notebook", "bright"]):
    rows = round(nx / 2)
    fig, ax = plt.subplots(rows, 2, figsize = (14, 5 * rows))
    ax = ax.flatten()
    alist = ["x", "y", "z", "w", "a", "b", "c"]
    for i in range(nx) :
        ax[i].plot(time_span, target[:, i], "o", label = "Data", markersize = 2)
        ax[i].plot(time_span, traj[:, i], label = "MS-NODE")
        ax[i].axvline(time_span[-1], color = "k")
        
        # zoomout by a factor
        ylim = ax[i].get_ylim()
        factor = 0.3
        ax[i].set_ylim((ylim[0] + ylim[1])/2 + jnp.array((-0.5, 0.5)) * (ylim[1] - ylim[0]) * (1 + factor))

        ax[i].set(ylabel = alist[i], xlabel = "Time")
        ax[i].legend(loc = "upper right", fontsize = "medium")

    plt.savefig(os.path.join(_dir, "Predictions"))

# extrapolating to unseeen timepoints
x_end = traj[-1, :nx]
traj_extra = odeint(foo, x_end, time_extra, unravel_p(popt))
traj_stack = jnp.vstack((traj, traj_extra[1:]))

logger.info(f"Testing (MSE) : {jnp.mean((target_stack[-extra_pts : , :] - traj_stack[-extra_pts : , :])**2)}")
logger.info(f"{divider}")

with plt.style.context(["science", "notebook", "bright"]):
    rows = round(nx / 2)
    fig, ax = plt.subplots(rows, 2, figsize = (14, 5 * rows))
    ax = ax.flatten()
    alist = ["x", "y", "z", "w", "a", "b", "c"]
    for i in range(nx) :
        ax[i].plot(time_stack, target_stack[:, i], "o", label = "Data", markersize = 2)
        ax[i].plot(time_stack, traj_stack[:, i], label = "MS-NODE")
        ax[i].axvline(time_span[-1], color = "k")
        
        # zoomout by a factor
        ylim = ax[i].get_ylim()
        factor = 0.3
        ax[i].set_ylim((ylim[0] + ylim[1])/2 + jnp.array((-0.5, 0.5)) * (ylim[1] - ylim[0]) * (1 + factor))

        ax[i].set(ylabel = alist[i], xlabel = "Time")
        ax[i].legend(loc = "upper right", fontsize = "medium")

    plt.savefig(os.path.join(_dir, "PredictionsExtrapolation"))


##########################################################################################################################################################################
# Training NODE for comparison
if pargs.node : 

    logger.info(f"{'--'*20}")
    logger.info("Training NODE")

    def naive_objective(p):
        sol = odeint(foo, target[0], time_span, p) # initial conditions are always known
        return jnp.mean((sol - target)**2), sol
        

    p = {f"nx{i + 1}" : init_params(keys[0], [nx + naug + (0 if pargs.auto else 1), *hlayers, 1], scale = 0.01) for i in range(nx)}
    _gradient_naive = jax.jit(jax.value_and_grad(naive_objective, has_aux = True))

    lr = pargs.lr
    boundaries = list(map(int, pargs.sch.split(", ")))
    values = [lr] + [0.1**(i + 1) * lr for i, _ in enumerate(boundaries)]
    _opt_init, _opt_update, _get_params = optimizers.adam(optimizers.piecewise_constant(boundaries, values))
    opt_state = _opt_init(p)

    iteration = 0
    while iteration < pargs.iterations : 

        p = _get_params(opt_state)
        (f, _), dp = _gradient_naive(p)
        logger.info(f"iteration {iteration} : objective, {f}")
        opt_state =  _opt_update(iteration, dp, opt_state)
        iteration += 1
        logger.info(f"{divider}")


    # extrapolating to unseeen timepoints
    popt_naive = p
    traj_naive_stack = odeint(foo, target[0], time_stack, popt_naive)

    logger.info(f"Training (MSE) : {jnp.mean((target_stack[: len(time_span), :] - traj_naive_stack[: len(time_span), :])**2)}")
    logger.info(f"Testing (MSE) : {jnp.mean((target_stack[-extra_pts : , :] - traj_naive_stack[-extra_pts : , :])**2)}")
    logger.info(f"{divider}")

    with plt.style.context(["science", "notebook", "bright"]):
        rows = round(nx / 2)
        fig, ax = plt.subplots(rows, 2, figsize = (14, 5 * rows))
        ax = ax.flatten()
        alist = ["x", "y", "z", "w", "a", "b", "c"]
        for i in range(nx) :
            ax[i].plot(time_stack, target_stack[:, i], "o", label = "Data", markersize = 2)
            ax[i].plot(time_stack, traj_stack[:, i], label = "MS-NODE")
            ax[i].plot(time_stack, traj_naive_stack[:, i], label = "NODE")
            ax[i].axvline(time_span[-1], color = "k")

            # zoomout by a factor
            ylim = ax[i].get_ylim()
            factor = 0.3
            ax[i].set_ylim((ylim[0] + ylim[1])/2 + jnp.array((-0.5, 0.5)) * (ylim[1] - ylim[0]) * (1 + factor))
            
            ax[i].set(ylabel = alist[i], xlabel = "Time")
            ax[i].legend(loc = "upper right", fontsize = "medium")

        plt.savefig(os.path.join(_dir, "PredictionsComparison"))
