"""Script to check if python modules can be imported."""

import random
import string
import sys
import traceback
from importlib.util import module_from_spec, spec_from_file_location

if __name__ == "__main__":
    files = sys.argv[1:]
    has_failure = False
    for file in files:
        try:
            module_name = "".join(
                random.choice(string.ascii_letters) for _ in range(20)
            )
            spec = spec_from_file_location(module_name, file)
            assert spec is not None
            module = module_from_spec(spec)
            sys.modules[module_name] = module
            assert spec.loader is not None
            spec.loader.exec_module(module)
        except Exception:
            has_failure = True
            print(file)
            traceback.print_exc()
            print()

    sys.exit(1 if has_failure else 0)
