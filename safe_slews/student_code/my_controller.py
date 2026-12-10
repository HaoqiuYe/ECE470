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
    from envelope.so3 import exp_so3, rotation_between

    R = state["R"]
    omega = state["omega"]
    target_index = state["target_index"]
    target = mission["targets"][target_index]
    inertia = mission["inertia"]

    # Plan once per target and store the current leg's reference in memory.
    if memory.get("target_index") != target_index:
        sensor = mission["sensor_axis"]
        cones = mission["cones"]
        cone_axes = np.array([cone["axis"] for cone in cones]).reshape(-1, 3)
        cone_limits = np.cos([cone["half_angle"] + np.deg2rad(5.0) for cone in cones])

        def clears_cones(start, rotation):
            angle = np.linalg.norm(rotation)
            axes_in_start = cone_axes @ start
            if angle < 1e-9:
                return np.all(axes_in_start @ sensor <= cone_limits)

            # Along this turn the cone dot product has the form
            # offset + cosine * cos(phi) + sine * sin(phi).
            axis = rotation / angle
            parallel = axis * (axis @ sensor)
            offset = axes_in_start @ parallel
            cosine = axes_in_start @ (sensor - parallel)
            sine = axes_in_start @ np.cross(axis, sensor)
            peak = np.maximum(cosine, cosine * np.cos(angle) + sine * np.sin(angle))
            peak_angle = np.arctan2(sine, cosine) % (2.0 * np.pi)
            peak = np.where(peak_angle <= angle, np.hypot(cosine, sine), peak)
            return np.all(offset + peak <= cone_limits)

        direct = log_so3(R.T @ target)
        path = [(R, direct)] if clears_cones(R, direct) else []
        if not path:
            # Sample evenly spread sensor directions in the starting body frame.
            # Choose the shortest two-turn route with both turns clear.
            best_angle = np.inf
            sample_count = 80
            golden_angle = np.pi * (3.0 - np.sqrt(5.0))
            for sample in range(sample_count):
                z = 1.0 - 2.0 * (sample + 0.5) / sample_count
                radius = np.sqrt(1.0 - z * z)
                azimuth = sample * golden_angle
                direction = np.array([radius * np.cos(azimuth), radius * np.sin(azimuth), z])
                waypoint = R @ rotation_between(sensor, direction)
                first = log_so3(R.T @ waypoint)
                if not clears_cones(R, first):
                    continue
                second = log_so3(waypoint.T @ target)
                total_angle = np.linalg.norm(first) + np.linalg.norm(second)
                if total_angle < best_angle and clears_cones(waypoint, second):
                    path = [(R, first), (waypoint, second)]
                    best_angle = total_angle

        segments = []
        for start, rotation in path:
            angle = np.linalg.norm(rotation)
            if angle < 1e-9:
                continue
            axis_inertia = inertia @ (rotation / angle)
            gyroscopic = np.cross(rotation / angle, axis_inertia)
            # For the cubic profile, peak speed is 1.5*angle/duration.
            # Bound acceleration and gyroscopic torque independently.
            torque_bound = 6.0 * angle * np.abs(axis_inertia)
            torque_bound += (1.5 * angle) ** 2 * np.abs(gyroscopic)
            torque_duration = np.sqrt(np.max(torque_bound / (0.8 * mission["tau_max"])))
            speed_duration = 1.5 * angle / (0.9 * mission["omega_max"])
            segments.append((start, rotation, max(torque_duration, speed_duration)))

        memory["target_index"] = target_index
        memory["leg_start_time"] = state["t"]
        memory["segments"] = segments
        # If no tested route is clear, hold the current attitude.
        memory["hold_attitude"] = target if path else R

    # Evaluate the current segment's rest-to-rest reference at this timestep.
    elapsed = state["t"] - memory["leg_start_time"]
    reference = memory["hold_attitude"]
    desired_rate = np.zeros(3)
    desired_acceleration = np.zeros(3)
    for start, rotation, duration in memory["segments"]:
        if elapsed < duration:
            s = elapsed / duration
            reference = start @ exp_so3((3.0 * s**2 - 2.0 * s**3) * rotation)
            rate_in_body = R.T @ reference @ rotation
            desired_rate = (6.0 * s * (1.0 - s) / duration) * rate_in_body
            desired_acceleration = ((6.0 - 12.0 * s) / duration**2) * rate_in_body
            break
        elapsed -= duration

    # attitude error as a rotation vector in the body frame: R exp([e]) = Rd
    # Here the desired attitude is the trajectory reference for this timestep.
    error = log_so3(R.T @ reference)

    # naive PD gains (natural frequency 0.04 rad/s, critically damped)
    # For trajectory tracking, use 0.16 rad/s and include reference acceleration.
    natural_frequency = 0.16
    acceleration = desired_acceleration - np.cross(omega, desired_rate)
    acceleration += natural_frequency**2 * error + 2.0 * natural_frequency * (desired_rate - omega)
    return inertia @ acceleration + np.cross(omega, inertia @ omega)
