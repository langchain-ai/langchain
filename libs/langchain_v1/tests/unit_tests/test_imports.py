import importlib
import warnings
from pathlib import Path

from pydantic import VERSION as PYDANTIC_VERSION

# Attempt to recursively import all modules in langchain
PKG_ROOT = Path(__file__).parent.parent.parent

# `langchain.mcp` needs the optional `mcp` extra, which requires pydantic 2.12.
# The pydantic compatibility run pins an older pydantic after resolution, so skip
# only those modules there, as tests/unit_tests/mcp/conftest.py does for its tests.
_SKIP_MCP = tuple(int(part) for part in PYDANTIC_VERSION.split(".")[:2]) < (2, 12)


def _skipped(module_name: str) -> bool:
    return _SKIP_MCP and (
        module_name == "langchain.mcp" or module_name.startswith("langchain.mcp.")
    )


def test_import_all() -> None:
    """Generate the public API for this package."""
    with warnings.catch_warnings():
        warnings.filterwarnings(action="ignore", category=UserWarning)
        library_code = PKG_ROOT / "langchain"
        for path in library_code.rglob("*.py"):
            # Calculate the relative path to the module
            module_name = path.relative_to(PKG_ROOT).with_suffix("").as_posix().replace("/", ".")
            if module_name.endswith("__init__"):
                # Without init
                module_name = module_name.rsplit(".", 1)[0]
            if _skipped(module_name):
                continue

            mod = importlib.import_module(module_name)

            all_attrs = getattr(mod, "__all__", [])

            for name in all_attrs:
                # Attempt to import the name from the module
                try:
                    obj = getattr(mod, name)
                    assert obj is not None
                except Exception as e:
                    msg = f"Could not import {module_name}.{name}"
                    raise AssertionError(msg) from e


def test_import_all_using_dir() -> None:
    """Generate the public API for this package."""
    library_code = PKG_ROOT / "langchain"
    for path in library_code.rglob("*.py"):
        # Calculate the relative path to the module
        module_name = path.relative_to(PKG_ROOT).with_suffix("").as_posix().replace("/", ".")
        if module_name.endswith("__init__"):
            # Without init
            module_name = module_name.rsplit(".", 1)[0]
        if _skipped(module_name):
            continue

        try:
            mod = importlib.import_module(module_name)
        except ModuleNotFoundError as e:
            msg = f"Could not import {module_name}"
            raise ModuleNotFoundError(msg) from e
        attributes = dir(mod)

        for name in attributes:
            if name.strip().startswith("_"):
                continue
            # Attempt to import the name from the module
            getattr(mod, name)
