import os

from setuptools import Extension, setup


extensions = []
if os.environ.get("SPARSE_WOW_BUILD_NATIVE", "1") != "0":
    extensions = [
        Extension(
            "wasserstein_over_wasserstein._kernels",
            ["src/wasserstein_over_wasserstein/_kernels.c"],
            libraries=["m"] if os.name != "nt" else [],
            optional=True,
        )
    ]

setup(ext_modules=extensions)
