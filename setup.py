import os

from setuptools import Extension, setup


setup(
    ext_modules=[
        Extension(
            "sparse_wow._kernels",
            ["src/sparse_wow/_kernels.c"],
            libraries=["m"] if os.name != "nt" else [],
            optional=True,
        )
    ],
)
