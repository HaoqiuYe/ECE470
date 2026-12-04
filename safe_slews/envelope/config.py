"""
Simulation settings.  Grading uses the values below.

DT is part of the problem (the rate at which the flight computer runs your
controller).  SUBSTEPS only sets the accuracy of the integration; you may
increase it to check that your results do not depend on it.
"""

# Control period (s): compute_torque is called once every DT seconds and
# the returned torque is held constant until the next call.
DT = 0.1

# Integration substeps per control period.  Constraints are checked at
# every substep.
SUBSTEPS = 5

# Relative tolerance on the angular-speed limit (numerical slack only).
RATE_LIMIT_SLACK = 1e-3

# Wall-clock budget (s) for all compute_torque calls of ONE mission,
# including any planning you do on the first call.  The grader enforces it.
COMPUTE_BUDGET_S = 60.0

# Enforce the compute budget in local runs as well (False: warn only).
ENFORCE_COMPUTE_BUDGET = False

# Default mission file used by run_all.py
DEFAULT_MISSIONS = "missions/public_missions.json"

# Default output directory
RESULTS_DIR = "results"
