"""
Ablation: student_code/my_controller.py with the torque-loss adaptation off.

    python3 run_all.py --controller tools/controller_no_adapt.py \
        --missions missions/loss070.json --out results_noadapt_loss070
"""
import importlib.util
import os

_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "student_code", "my_controller.py")
_spec = importlib.util.spec_from_file_location("my_controller_no_adapt", _path)
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
_mod.ADAPT_TORQUE = False

compute_torque = _mod.compute_torque
