"""
ECE 470 Final Project -- Safe Slews
Student controller.  THIS IS THE ONLY FILE YOU SUBMIT.

You may import numpy, the Python standard library, envelope.so3, and the
Modern Robotics library (modern_robotics).  Put any helper functions you
need in this file.
"""
import numpy as np

from envelope.so3 import log_so3  # also available: hat, vee, exp_so3, Rx, Ry, Rz, ...

GROUP = ["netid1", "netid2"]      # NetIDs of the members of your group


def compute_torque(state, mission, memory):
    """
    Return the body-frame torque to apply for the next control period.

    Inputs
    ------
    state : dict (a fresh copy every call)
        "t"            float     time (s)
        "R"            (3, 3)    attitude: maps body to world coordinates
        "omega"        (3,)      body angular velocity (rad/s)
        "target_index" int       index of the target currently being acquired
        "dwell"        float     time the acquisition tolerances have held (s)
        "n_targets"    int       number of targets in the mission
        "step"         int       control-step counter (0 on the first call)

    mission : dict (the complete mission, known from the first call)
        "inertia" (3,3), "tau_max" (3,), "omega_max", "sensor_axis" (3,),
        "cones" [{"name", "axis" (3,), "half_angle"}], "R0" (3,3),
        "targets" [ (3,3), ... ], "tol_angle", "tol_rate", "dwell_time",
        "T_max", "T_ref", "dt" (control period), "name", "family".
        See envelope/missions.py for units.

    memory : dict
        Your controller's memory between calls.  This function is called
        afresh every control period; anything you need to remember from one
        call to the next (a plan made at the first call, the time a leg
        started, an integrator state, ...) goes in this dictionary.  Modify it
        in place, e.g.  memory["plan"] = ...  ; you get the same dictionary
        back on the next call.  It is emptied at the start of every mission.
        A controller that needs no memory (like this one) ignores it.  Do not
        use global variables instead: missions run one after another in the
        same Python process.

    Returns
    -------
    tau : (3,) array      body-frame torque (N m).  Each component is clipped
                          by the simulator to [-tau_max[i], tau_max[i]].

    The baseline below is a plain PD law on the attitude error.  It ignores
    the forbidden cones and the speed limit, and it is slow.  Replace it.
    """
    R = state["R"]
    omega = state["omega"]
    k = state["target_index"]
    Rd = mission["targets"][k]
    I = mission["inertia"]

    # attitude error as a rotation vector in the body frame: R exp([e]) = Rd
    e = log_so3(R.T @ Rd)

    # naive PD gains (natural frequency 0.04 rad/s, critically damped)
    wn = 0.04
    kp, kd = wn ** 2, 2.0 * wn
    tau = I @ (kp * e - kd * omega)

    return tau
