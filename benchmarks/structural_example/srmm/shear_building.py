# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026, E. Taciroglu. See LICENSE.
"""The shear building: a template that writes an OpenSeesPy model.

Rigid floors that move sideways without rotating; a lumped mass at each floor; each story resisting in shear
through one spring, bilinear with kinematic hardening. One story is a single-degree-of-freedom oscillator.

What this model leaves out, by its nature: columns and beams as separate members, overturning and axial
forces in the columns, and any deformation that is not story shear. It is not a frame analysis.

The model is written in one dimension with one degree of freedom per floor. Units are whatever the numbers
are given in, used consistently; the default is metres, kilonewtons, tonnes and seconds.
"""
import math

DEFAULT_UNITS = {"length": "m", "force": "kN", "mass": "t", "time": "s"}
DEFAULT_G = 9.80665


def _per_story(value, n, name):
    if isinstance(value, (int, float)):
        value = [float(value)] * n
    value = [float(v) for v in value]
    if len(value) != n:
        raise ValueError(f"{name} needs one value, or one per story ({n}); {len(value)} were given.")
    return value


def parameters(stories, heights, masses, stiffnesses, yield_strengths, hardening=0.02, damping_ratio=0.05, p_delta=False,
               units=None, g=DEFAULT_G, name="Shear building"):
    """Check and complete the description of a shear building. Per-story values run from the bottom story up."""
    n = int(stories)
    if n < 1 or n > 100:
        raise ValueError("The number of stories must be between 1 and 100.")
    p = {"kind": "shear-building", "name": name, "stories": n, "heights": _per_story(heights, n, "Story heights"),
         "masses": _per_story(masses, n, "Floor masses"), "stiffnesses": _per_story(stiffnesses, n, "Story stiffnesses"),
         "yield_strengths": _per_story(yield_strengths, n, "Story yield strengths"), "hardening": float(hardening),
         "damping_ratio": float(damping_ratio), "p_delta": bool(p_delta), "units": dict(units or DEFAULT_UNITS), "g": float(g)}
    for key in ("heights", "masses", "stiffnesses", "yield_strengths"):
        if any(not (v > 0) for v in p[key]):
            raise ValueError(f"Every value of {key.replace('_', ' ')} must be positive.")
    if not (0 <= p["hardening"] < 1):
        raise ValueError("The hardening ratio must be at least 0 and less than 1.")
    if not (0 <= p["damping_ratio"] < 1):
        raise ValueError("The damping ratio must be at least 0 and less than 1.")
    if p["p_delta"]:
        for i in range(n):
            weight_above = p["g"] * sum(p["masses"][i:])
            if weight_above / p["heights"][i] >= p["stiffnesses"][i]:
                raise ValueError(f"With second-order effects, story {i + 1} has no lateral stiffness left: its weight above divided by its height exceeds its stiffness.")
    return p


def uniform_stiffness_for_period(stories, mass, period):
    """The story stiffness that gives a uniform shear building (equal masses, equal stiffnesses) a chosen first period.

    For such a building the first circular frequency is 2 sqrt(k/m) sin(pi / (2 (2n + 1))).
    """
    if not (period > 0 and mass > 0):
        raise ValueError("The period and the mass must be positive.")
    return mass * (2 * math.pi / period) ** 2 / (4 * math.sin(math.pi / (2 * (2 * stories + 1))) ** 2)


def from_period(stories, height, mass, period, yield_coefficient, **more):
    """A uniform shear building defined by its first period and a yield strength.

    yield_coefficient is the base shear at first yield divided by the building's weight. Each story's yield
    strength is set so that all stories yield together under lateral forces proportional to mass times height,
    the usual first-mode pattern. Other arguments are passed to parameters().
    """
    n = int(stories)
    g = more.get("g", DEFAULT_G)
    k = uniform_stiffness_for_period(n, mass, period)
    floor_height = [height * (i + 1) for i in range(n)]
    total = sum(mass * h for h in floor_height)
    weight = g * mass * n
    strengths = [yield_coefficient * weight * sum(mass * h for h in floor_height[i:]) / total for i in range(n)]
    p = parameters(n, height, mass, k, strengths, **more)
    p["defined_by"] = {"first_period_s": float(period), "yield_coefficient": float(yield_coefficient),
                       "note": "uniform stiffness chosen for the period; story strengths proportional to the story shears of a mass-times-height load pattern"}
    return p


MODEL_TEMPLATE = (
    '"""{{NAME}}: a shear building with {{STORIES}}, written by SR-ModelMaker.\n'
    '\n'
    'Rigid floors that move sideways without rotating, a lumped mass at each floor, and one bilinear spring per\n'
    'story resisting in shear. It is not a frame analysis: there are no separate columns and beams, and no\n'
    'overturning. Units: {{UNITS_TEXT}}.\n'
    '"""\n'
    'import math\n'
    '\n'
    'import openseespy.opensees as ops\n'
    '\n'
    '# One value per story, from the bottom story up\n'
    'HEIGHTS = {{HEIGHTS}}\n'
    'MASSES = {{MASSES}}\n'
    'STIFFNESSES = {{STIFFNESSES}}\n'
    'YIELD_STRENGTHS = {{YIELD_STRENGTHS}}\n'
    'HARDENING = {{HARDENING}}          # post-yield stiffness as a fraction of the initial stiffness\n'
    'DAMPING_RATIO = {{DAMPING_RATIO}}\n'
    'P_DELTA = {{P_DELTA}}            # second-order effects, as a negative spring of (weight above) / (story height)\n'
    'G = {{G}}\n'
    'UNITS = {{UNITS}}\n'
    '\n'
    '\n'
    'def build():\n'
    '    """Build the model in OpenSees and return what the run script needs to know about it."""\n'
    '    n = len(MASSES)\n'
    '    ops.model("basic", "-ndm", 1, "-ndf", 1)\n'
    '    ops.node(0, 0.0)\n'
    '    ops.fix(0, 1)\n'
    '    for i in range(n):\n'
    '        ops.node(i + 1, 0.0)\n'
    '        ops.mass(i + 1, MASSES[i])\n'
    '        ops.uniaxialMaterial("Steel01", i + 1, YIELD_STRENGTHS[i], STIFFNESSES[i], HARDENING)\n'
    '        material = i + 1\n'
    '        if P_DELTA:\n'
    '            weight_above = G * sum(MASSES[i:])\n'
    '            ops.uniaxialMaterial("Elastic", 1000 + i + 1, -weight_above / HEIGHTS[i])\n'
    '            ops.uniaxialMaterial("Parallel", 2000 + i + 1, i + 1, 1000 + i + 1)\n'
    '            material = 2000 + i + 1\n'
    '        ops.element("zeroLength", i + 1, i, i + 1, "-mat", material, "-dir", 1, "-doRayleigh", 1)\n'
    '    # periods, and damping: at the first and third modes; with two stories, at both modes; with one, at its only mode\n'
    '    if n == 1:\n'
    '        k = STIFFNESSES[0] - (G * MASSES[0] / HEIGHTS[0] if P_DELTA else 0.0)\n'
    '        omegas = [math.sqrt(k / MASSES[0])]\n'
    '        ops.rayleigh(2.0 * DAMPING_RATIO * omegas[0], 0.0, 0.0, 0.0)\n'
    '    else:\n'
    '        solver = "-fullGenLapack" if n <= 3 else "-genBandArpack"      # the usual solver cannot return every mode of a very small model\n'
    '        omegas = [math.sqrt(v) for v in ops.eigen(solver, min(n, 3))]\n'
    '        w1, w2 = omegas[0], omegas[-1]\n'
    '        ops.rayleigh(2.0 * DAMPING_RATIO * w1 * w2 / (w1 + w2), 0.0, 2.0 * DAMPING_RATIO / (w1 + w2), 0.0)\n'
    '    return {"direction": 1, "base_nodes": [0], "floor_nodes": list(range(1, n + 1)), "story_heights": list(HEIGHTS),\n'
    '            "periods_s": [2.0 * math.pi / w for w in omegas], "g": G, "units": UNITS}\n'
)


def model_source(p):
    """The text of model.py for these parameters: an ordinary OpenSeesPy script that can be read and edited."""
    n, u = p["stories"], p["units"]
    fill = {"NAME": p["name"], "STORIES": f"{n} stories" if n > 1 else "one story", "UNITS_TEXT": f"{u['length']}, {u['force']}, {u['mass']}, {u['time']}",
            "HEIGHTS": repr(p["heights"]), "MASSES": repr(p["masses"]), "STIFFNESSES": repr(p["stiffnesses"]), "YIELD_STRENGTHS": repr(p["yield_strengths"]),
            "HARDENING": repr(p["hardening"]), "DAMPING_RATIO": repr(p["damping_ratio"]), "P_DELTA": repr(p["p_delta"]), "G": repr(p["g"]), "UNITS": repr(u)}
    out = MODEL_TEMPLATE
    for key, value in fill.items():
        out = out.replace("{{" + key + "}}", value)
    return out
