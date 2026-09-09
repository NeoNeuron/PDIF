from pathlib import Path

c_program = Path(__file__).parent/'bin'/'calPDIF'

import pkgutil
import importlib
for importer, modname, ispkg in pkgutil.iter_modules(__path__):
    importlib.import_module(f".{modname}", __package__)