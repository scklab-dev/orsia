"""Build the native transfer kernels against the shared ForwardDiff header."""

import sys

from pybind11.setup_helpers import Pybind11Extension
from setuptools import setup

from orsia_foundations import get_include

setup(
    ext_modules=[
        Pybind11Extension(
            "orsia_radiative._transfer",
            ["src/orsia_radiative/native/transfer.cpp"],
            include_dirs=[get_include()],
            depends=[
                f"src/orsia_radiative/native/{name}.h"
                for name in ("buffers", "products", "propagation", "solar")
            ],
            cxx_std=17,
            extra_compile_args=(
                ["/O2", "/fp:strict"]
                if sys.platform == "win32"
                else ["-O3", "-fno-fast-math", "-ffp-contract=off"]
            ),
        )
    ]
)
