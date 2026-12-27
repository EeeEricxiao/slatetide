"""Build the same C kernel as the standalone and WebAssembly targets."""

import sys

from setuptools import Extension, setup

# The compensated sums rely on the source order of floating-point operations.
flags = (
    ["/std:c11", "/O2", "/fp:strict", "/utf-8"]
    if sys.platform == "win32"
    else ["-std=c11", "-O3", "-fno-fast-math", "-ffp-contract=off"]
)
setup(
    ext_modules=[
        Extension(
            "slatetide._core",
            ["native/slatetide.c", "native/python.c"],
            depends=["native/slatetide.h"],
            define_macros=[("Py_LIMITED_API", "0x030B0000")],
            py_limited_api=True,
            extra_compile_args=flags,
            libraries=[] if sys.platform == "win32" else ["m"],
        )
    ],
    options={"bdist_wheel": {"py_limited_api": "cp311"}},
)
