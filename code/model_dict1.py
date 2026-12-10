import importlib
import importlib.util
import os
import sys


PACKAGE_NAME = "_pinnmamba_root_models1"
PACKAGE_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "models1",
)
PACKAGE_INIT = os.path.join(PACKAGE_DIR, "__init__.py")

if PACKAGE_NAME not in sys.modules:
    spec = importlib.util.spec_from_file_location(
        PACKAGE_NAME,
        PACKAGE_INIT,
        submodule_search_locations=[PACKAGE_DIR],
    )
    package_module = importlib.util.module_from_spec(spec)
    sys.modules[PACKAGE_NAME] = package_module
    spec.loader.exec_module(package_module)

QRes = importlib.import_module(f"{PACKAGE_NAME}.QRes")
KAN = importlib.import_module(f"{PACKAGE_NAME}.KAN")
PINNsFormer = importlib.import_module(f"{PACKAGE_NAME}.PINNsFormer")
PINNMamba = importlib.import_module(f"{PACKAGE_NAME}.PINNMamba")


def get_model(args):
    model_dict = {
        'QRes': QRes,
        'KAN': KAN,
        'PINNsFormer': PINNsFormer,
        'PINNMamba': PINNMamba,
    }
    return model_dict[args.model]
