from .task_ae_fsq_3d import FSQAE3DSystem
from .task_phaedra_ae_3d import PhaedraAE3DSystem
from .task_phaedra_multires_3d import PhaedraMultiRes3DSystem

__all__ = ["FSQAE3DSystem", "PhaedraAE3DSystem", "PhaedraMultiRes3DSystem"]


# Optional registry so train.py can pick a system from a config string.
SYSTEM_REGISTRY = {
    "FSQAE3DSystem": FSQAE3DSystem,
    "PhaedraAE3DSystem": PhaedraAE3DSystem,
    "PhaedraMultiRes3DSystem": PhaedraMultiRes3DSystem,
}
