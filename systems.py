import jax.numpy as jnp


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


def kuramoto(t, x, p):
    N = 50
    K = 0.3
    omega = jnp.array([
         1.6437e+00, -3.6673e-01,  2.1516e+00,  1.1842e+00, -2.4349e+00,
         2.8537e+00,  1.5668e+00,  1.7164e+00, -2.2313e+00, -2.9768e-01,
        -7.7521e-01,  2.5606e+00,  8.6319e-01,  1.9366e+00, -3.3951e-01,
        -1.6366e+00,  3.2751e-01, -2.6171e+00,  1.9658e+00,  7.8999e-01,
         1.5485e+00, -8.7284e-01,  2.8242e+00,  2.3587e+00,  1.6703e+00,
        -1.8322e+00, -1.9967e-01, -2.7372e+00, -2.0743e+00,  1.0983e+00,
         1.4686e+00,  2.8051e+00, -1.0450e+00, -7.7724e-01, -1.8267e-01,
        -1.8632e+00, -2.2205e+00, -1.4577e-01, -1.6385e+00,  1.0189e+00,
        -3.7709e-01,  1.9961e+00,  1.2016e+00, -1.1258e+00,  1.9936e+00,
         1.8286e+00, -6.7513e-01, -1.2700e+00,  1.0950e+00, -2.1615e+00,
    ])
    s = x[:N]
    c = x[N:2*N]
    coupling = (K / N) * (jnp.sum(s) * c - jnp.sum(c) * s)
    dtheta = omega + coupling
    ds = c * dtheta
    dc = -s * dtheta
    return jnp.concatenate([ds, dc])


def get_system(name):
    """Return (nx, system_fn, xinit, time_span) for the named system."""
    if name == "KOSC":
        return 2, kinetic_osc, jnp.array([2., 1.]), jnp.arange(0, 20, 0.1)
    elif name == "GW":
        return 3, goodwin, jnp.array([0.3617, 0.9137, 1.3934]), jnp.arange(0, 80, 0.1)
    elif name == "CAL":
        return 4, calcium, jnp.array([0.12, 0.31, 0.0058, 4.3]), jnp.arange(0, 30, 0.1)
    elif name == "LV":
        return 2, lotka_volterra, jnp.array([2., 2.]), jnp.arange(0, 20, 0.1)
    elif name == "VDP":
        return 2, van_der_pol, jnp.array([1., 1.]), jnp.arange(0, 20., 0.1)
    elif name == "OSC":
        return 2, osc, jnp.array([1., 2.]), jnp.arange(0, 20., 0.1)
    elif name == "ZF":
        return 2, zebra, jnp.array([-20.5693, 28.1786]), jnp.arange(0, 600., 1)
    elif name == "CSTR":
        return 3, cstr, jnp.array([0.5, 350., 305.]), jnp.arange(0, 40, 0.1)
    elif name == "ORG":
        return 3, oregonator, jnp.array([0.1, 0.1, 0.08]), jnp.arange(0, 20, 0.1)
    elif name == "MHD":
        return 6, mhd, 0.1 * jnp.array([1., 2., 3., 4., 5., 6.]), jnp.arange(0, 20, 0.1)
    elif name == "DP":
        return 4, double_pendulum, jnp.array([jnp.pi + 1.2, jnp.pi - 0.6, 0., 0.]), jnp.arange(0, 10, 0.1)
    elif name == "FHN":
        return 2, FitzHughNagumo, jnp.array([-1., 1.]), jnp.arange(0, 20, 0.1)
    elif name == "GLY":
        return 7, glycolysis, jnp.array([0.501, 1.955, 0.198, 0.148, 0.161, 0.161, 0.064]), jnp.arange(0, 5, 0.05)
    elif name == "HH":
        return 4, HodgkinHuxley, jnp.array([-5., 0.317, 0.05, 0.6]), jnp.arange(0, 40, 0.1)
    elif name == "AZ":
        return 3, Aizawa, jnp.array([0.1, 0.05, 0.05]), jnp.arange(0, 40, 0.1)
    elif name == "DW":
        return 2, DampedDoubleWellOscillator, jnp.array([-1.8, -1.8]), jnp.arange(0, 20, 0.1)
    elif name == "RAP":
        return 3, RosslerAttractorPeriodic, jnp.array([2.3, 1.1, 0.8]), jnp.arange(0, 10, 0.1)
    elif name == "CCT":
        return 2, CellCycleTyson, jnp.array([0.8, 0.3]), jnp.arange(0, 20, 0.1)
    elif name == "CDR":
        return 2, ChlorineDioxideReaction, jnp.array([0.2, 0.35]), jnp.arange(0, 20, 0.1)
    elif name == "RSF":
        return 2, RotationalShearFlow, jnp.array([1.13, -0.3]), jnp.arange(0, 10, 0.1)
    elif name == "KUR":
        x0 = jnp.array([
            0.950878, 0.046242, -0.973208, -0.860265, -0.960583, -0.981419, 0.255282, -0.418610, 0.769700, 0.659094,
            -0.871428, 0.180611, -0.398509, -0.995563, -0.748939, -0.330326, -0.363488, 0.943095, 0.192426, 0.387222,
            0.975344, 0.543609, -0.796265, 0.994913, 0.358188, 0.980621, 0.962721, -0.850719, -0.350724, -0.977404,
            -0.858538, 0.554855, -0.920182, 0.866986, 0.142220, 0.536081, -0.984957, 0.237248, 0.848583, -0.006564,
            0.817470, -0.943659, 0.331893, 0.679856, 0.948078, -0.730183, 0.763204, 0.523301, 0.675360, -0.237124,
            0.309565, 0.998930, 0.229927, -0.509848, -0.277993, 0.191879, -0.966867, -0.908166, 0.638406, 0.752060,
            -0.490523, -0.983555, -0.917164, 0.094101, -0.662638, -0.943867, -0.931599, -0.332524, 0.981311, -0.921987,
            0.220689, -0.839338, 0.604948, 0.100740, 0.933649, -0.195915, -0.270495, -0.525621, -0.936479, 0.211382,
            -0.512749, -0.831947, 0.391492, 0.498333, 0.989835, 0.844167, -0.172800, -0.971449, 0.529063, -0.999978,
            0.575971, -0.330921, -0.943317, -0.733346, -0.318039, -0.683252, -0.646158, 0.852148, 0.737488, 0.971479,
        ])
        return 100, kuramoto, x0, jnp.arange(0, 30, 0.1)
    else:
        raise ValueError(f"System {name} undefined")
