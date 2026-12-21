import os

from setuptools import Extension, setup


extensions = []
if os.environ.get("SPARSE_WOW_BUILD_NATIVE", "1") != "0":
    extensions = [
        Extension(
            "sparse_wow._kernels",
            ["src/sparse_wow/_kernels.c"],
            libraries=["m"] if os.name != "nt" else [],
            optional=True,
        )
    ]

setup(ext_modules=extensions)
