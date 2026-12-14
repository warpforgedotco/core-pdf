# SPDX-License-Identifier: AGPL-3.0-only

import os
import shutil
import subprocess
from pathlib import Path

from setuptools import setup
from setuptools.command.build_ext import build_ext

CONTRACTION_FLAGS = {
    "unix": ["-ffp-contract=off"],
    "mingw32": ["-ffp-contract=off"],
    "msvc": ["/fp:precise"],
}

OPTIMIZATION_FLAGS = {"unix": ["-O3"], "mingw32": ["-O3"], "msvc": ["/O2"]}

# Profile-guided optimisation, opt-in: scripts/build_pgo_kernels.py sets this to
# "generate:<directory>" for an instrumented build, then to "use:<profile>" with what the
# training run recorded (clang: a merged .profdata file; GCC: the directory of .gcda files).
# Profiles steer inlining, block layout and branch weights only; with -ffp-contract=off and no
# fast-math the arithmetic the golden vectors describe is unchanged.
PGO_VARIABLE = "CORE_PDF_CYTHONIZED_PGO"

# Launchers a CC of "ccache clang" puts before the compiler: the PGO flags follow the compiler.
COMPILER_WRAPPERS = {"ccache", "sccache", "distcc", "icecc"}

# Pure Python mode sources: every module but a package's __init__ is a kernel.
# Remaining .pyx files (if any) compile alongside them.
SOURCES = sorted(
    str(path)
    for pattern in ("*.py", "*.pyx")
    for path in Path("src").rglob(pattern)
    if path.name != "__init__.py"
)


# The kernels are independent modules, so they compile side by side: one process each.
JOBS = os.cpu_count() or 1


class BuildExtWithStrictFloats(build_ext):
    def finalize_options(self) -> None:
        super().finalize_options()
        if self.parallel is None:
            self.parallel = JOBS

    def build_extensions(self) -> None:
        compiler_type = self.compiler.compiler_type
        flags = CONTRACTION_FLAGS.get(compiler_type)
        if flags is None:
            raise RuntimeError(
                f"unknown compiler {compiler_type!r}: refusing to build "
                "without a float-contraction flag, because the kernels would compile "
                "with semantics the golden vectors do not describe"
            )
        flags = [*OPTIMIZATION_FLAGS[compiler_type], *flags]
        pgo_compile, pgo_link = self.pgo_flags()
        for extension in self.extensions:
            extension.extra_compile_args = [*extension.extra_compile_args, *flags, *pgo_compile]
            extension.extra_link_args = [*extension.extra_link_args, *pgo_link]
        super().build_extensions()

    def pgo_flags(self) -> tuple[list[str], list[str]]:
        setting = os.environ.get(PGO_VARIABLE, "")
        if not setting:
            return [], []
        mode, _, location = setting.partition(":")
        if mode not in {"generate", "use"} or not os.path.isabs(location):
            raise RuntimeError(
                f"{PGO_VARIABLE} must be generate:<absolute directory> or use:<absolute path>, "
                f"not {setting!r}"
            )
        if self.compiler.compiler_type != "unix":
            raise RuntimeError(f"{PGO_VARIABLE} supports clang and GCC only")
        compiler = next(
            token
            for token in self.compiler.compiler_so
            if os.path.basename(token) not in COMPILER_WRAPPERS
        )
        version = subprocess.run(
            [compiler, "--version"], capture_output=True, text=True, check=True
        ).stdout
        if "clang" in version:
            if mode == "generate":
                return [f"-fprofile-generate={location}"], [f"-fprofile-generate={location}"]
            # A kernel the training never ran keeps its unprofiled code.
            return [
                f"-fprofile-use={location}",
                "-Wno-profile-instr-unprofiled",
                "-Wno-profile-instr-out-of-date",
            ], []
        # GCC names each .gcda after its object's absolute path (it applies -fprofile-prefix-path
        # to relative paths only, and setuptools passes absolute ones), and an isolated build
        # compiles in a new temporary directory each time: compile both builds in one fixed
        # directory beside the profile, emptied first so no instrumented object is reused.
        self.build_temp = os.path.join(os.path.dirname(location), "build-temp")
        shutil.rmtree(self.build_temp, ignore_errors=True)
        if mode == "generate":
            return [f"-fprofile-generate={location}"], [f"-fprofile-generate={location}"]
        self.check_gcc_profiles(location)
        # A kernel the training never ran keeps its unprofiled code.
        return [f"-fprofile-use={location}", "-fprofile-partial-training"], []

    def check_gcc_profiles(self, location: str) -> None:
        """Fail unless some .gcda sits where GCC will look for it: a profile GCC cannot find
        costs only a -Wmissing-profile warning, which a build frontend does not show."""
        objects = [
            path
            for extension in self.extensions
            for path in self.compiler.object_filenames(
                extension.sources, output_dir=self.build_temp
            )
        ]
        expected = [
            os.path.join(location, os.path.splitext(path)[0].lstrip(os.sep) + ".gcda")
            for path in objects
        ]
        if not any(os.path.isfile(path) for path in expected):
            raise RuntimeError(
                f"no .gcda in {location} matches this build's objects, such as {expected[0]}"
            )


def extensions() -> list:
    import numpy
    from Cython.Build import cythonize
    from setuptools import Extension

    return cythonize(
        [
            Extension(
                ".".join(Path(source).relative_to("src").with_suffix("").parts),
                [source],
                include_dirs=[numpy.get_include()],
                define_macros=[("NPY_NO_DEPRECATED_API", "NPY_2_0_API_VERSION")],
            )
            for source in SOURCES
        ],
        language_level="3",
        nthreads=JOBS,
        compiler_directives={"boundscheck": False, "wraparound": False, "cdivision": True},
        quiet=True,
    )


setup(ext_modules=extensions(), cmdclass={"build_ext": BuildExtWithStrictFloats})
