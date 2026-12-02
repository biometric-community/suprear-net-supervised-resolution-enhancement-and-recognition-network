"""Every module in the suprear package imports.

A module that fails only because a third-party dependency is not installed is skipped,
not failed. A broken import inside the package itself always fails.
"""

from __future__ import annotations

import importlib

import pytest

PACKAGE = "suprear"
MODULES = [
    "suprear.eval",
    "suprear.losses",
    "suprear.plot_style",
    "suprear.predict",
    "suprear.report",
    "suprear.train",
    "suprear.data.celeba",
    "suprear.data.celeba_lrhr",
    "suprear.models.embedder",
    "suprear.models.sure_gan",
]


@pytest.mark.parametrize("module", MODULES)
def test_module_imports(module):
    try:
        importlib.import_module(module)
    except ModuleNotFoundError as exc:
        if exc.name and exc.name.split(".")[0] == PACKAGE:
            raise
        pytest.skip(f"missing third-party dependency: {exc.name}")
