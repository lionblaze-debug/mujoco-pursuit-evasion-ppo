"""Bootstrap shim for this machine's Python 3.9 environment.

The global site-packages here mix numpy 2.0.2 (needed because the saved PPO models were
pickled under numpy 2) with several extensions compiled against numpy 1.x
(matplotlib 3.7.2, sklearn). stable_baselines3 imports torch.utils.tensorboard, which
eagerly pulls in tensorflow -> keras -> sklearn and therefore crashes at import time.

Import this module BEFORE stable_baselines3 (or before anything that imports it).
It replaces torch.utils.tensorboard with a no-op stub, which is all sb3 needs unless you
actually write TensorBoard logs (this project does not).
"""

# --- repo path bootstrap: makes these scripts runnable from any cwd -----------
import pathlib as _pathlib
import sys as _sys

_HERE = _pathlib.Path(__file__).resolve()
_CORE = "curriculum_speed_train.py"
_SRC = _HERE.parent if (_HERE.parent / _CORE).exists() else _HERE.parents[1]
_sys.path[:0] = [str(_SRC)] + [str(_SRC / _d) for _d in (
    "training", "evaluation", "diagnostics", "visualization", "tools")]

import sys
import types
import warnings

# pandas (imported by sb3's logger) probes optional extensions compiled for numpy 1.x
# (numexpr / bottleneck) and prints a full traceback as a warning when they fail to load.
# They are optional and unused here, so keep the console readable.
warnings.filterwarnings("ignore")


def _install_tensorboard_stub():
    if "torch.utils.tensorboard" in sys.modules:
        return
    import torch  # noqa: F401  (ensures torch.utils exists)

    shim = types.ModuleType("torch.utils.tensorboard")

    class SummaryWriter:
        def __init__(self, *args, **kwargs):
            pass

        def add_scalar(self, *args, **kwargs):
            pass

        def add_text(self, *args, **kwargs):
            pass

        def add_figure(self, *args, **kwargs):
            pass

        def add_histogram(self, *args, **kwargs):
            pass

        def flush(self, *args, **kwargs):
            pass

        def close(self, *args, **kwargs):
            pass

    shim.SummaryWriter = SummaryWriter
    shim.FileWriter = SummaryWriter
    sys.modules["torch.utils.tensorboard"] = shim
    sys.modules["torch.utils.tensorboard.writer"] = shim
    setattr(torch.utils, "tensorboard", shim)


_install_tensorboard_stub()
