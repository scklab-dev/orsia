"""Build the shared native differentiation core without a Python fallback."""

import sys

from pybind11.setup_helpers import Pybind11Extension
from setuptools import setup

setup(
    ext_modules=[
        Pybind11Extension(
            "orsia_foundations.native.forwarddiff_native",
            ["src/orsia_foundations/native/forwarddiff_native.cpp"],
            include_dirs=["src/orsia_foundations/native/include"],
            depends=["src/orsia_foundations/native/include/orsia_foundations/forwarddiff.h"],
            cxx_std=17,
            extra_compile_args=(
                ["/O2", "/fp:strict"]
                if sys.platform == "win32"
                else ["-O3", "-fno-fast-math", "-ffp-contract=off"]
            ),
        )
    ]
)
