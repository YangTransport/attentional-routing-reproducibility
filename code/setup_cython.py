# SPDX-License-Identifier: MIT
"""Build script for the mtdosp_core Cython extension.

Usage:
    python setup_cython.py build_ext --inplace
"""
from setuptools import setup, Extension
import numpy as np
from Cython.Build import cythonize

ext = Extension(
    name="mtdosp_core",
    sources=["mtdosp_core.pyx"],
    include_dirs=[np.get_include()],
    extra_compile_args=["-O3", "-ffast-math"],
)

setup(
    name="mtdosp_core",
    ext_modules=cythonize(
        [ext],
        compiler_directives={
            "language_level": "3",
            "boundscheck": False,
            "wraparound": False,
            "nonecheck": False,
            "cdivision": True,
        },
        annotate=False,
    ),
)
