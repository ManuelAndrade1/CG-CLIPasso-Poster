"""Build the original CPU renderer without CUDA or a Git/submodule checkout."""
import os
from pathlib import Path
import subprocess
import sys

import pybind11
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class BuildCPU(build_ext):
    def build_extension(self, ext):
        source = Path(__file__).resolve().parent
        build = Path(self.build_temp).resolve()
        build.mkdir(parents=True, exist_ok=True)
        output = Path(self.get_ext_fullpath(ext.name)).resolve().parent
        subprocess.check_call([
            "cmake", "-S", str(source), "-B", str(build),
            "-DCMAKE_BUILD_TYPE=Release", f"-DCMAKE_LIBRARY_OUTPUT_DIRECTORY={output}",
            f"-DPython_EXECUTABLE={sys.executable}", f"-Dpybind11_DIR={pybind11.get_cmake_dir()}",
        ])
        subprocess.check_call(["cmake", "--build", str(build), "--parallel", os.environ.get("CG_BUILD_JOBS", "4")])


setup(name="cg-diffvg-cpu", version="0.1.0", packages=["pydiffvg"],
      ext_modules=[Extension("diffvg", sources=[])], cmdclass={"build_ext": BuildCPU})
