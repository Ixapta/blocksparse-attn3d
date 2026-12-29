"""Build hooks; the metadata is in pyproject.toml.

The native sources and the ComfyUI nodes are outside the package, so a wheel gets copies
of them in _native and _comfyui_nodes.  Only the build directory is written.  A wheel also
has the nodes as the subpackage comfyui_nodes, never as a top-level comfyui_nodes, which
any other distribution of ComfyUI nodes could collide with.
"""

from pathlib import Path
from shutil import copyfile

try:
    from setuptools import setup
    from setuptools.command.build_py import build_py as _BASE_BUILD_PY
except ModuleNotFoundError:  # imported for its tables, where nothing is to be built
    setup = None
    _BASE_BUILD_PY = object

ROOT = Path(__file__).resolve().parent
PACKAGE = "blocksparse_attn3d"
NODES = "comfyui_nodes"
NODES_INIT = Path("_comfyui_nodes", "__init__.py")
ASSETS = (  # source directory, directory in the package, patterns that must each match
    ("native", "_native", ("CMakeLists.txt", "include/bsa/*.h", "include/bsa/*.hpp",
                           "src/*.cu", "src/*.cpp")),
    (NODES, "_comfyui_nodes", ("blocksparse_attn3d_nodes.py",)),
)


def bundled_assets():
    """Maps each path in the package to its source file."""
    assets = {}
    for source, bundled, patterns in ASSETS:
        for pattern in patterns:
            found = sorted((ROOT / source).glob(pattern))
            if not found:
                raise FileNotFoundError(f"no {source}/{pattern} to bundle")
            assets |= {Path(bundled, path.relative_to(ROOT / source)): path for path in found}
    return assets


class BuildPyWithAssets(_BASE_BUILD_PY):
    def run(self):
        super().run()
        package = Path(self.build_lib, PACKAGE)
        for name, source in bundled_assets().items():
            target = package / name
            target.parent.mkdir(parents=True, exist_ok=True)
            copyfile(source, target)
        (package / NODES_INIT).write_text('"""Bundled copy of the ComfyUI nodes."""\n')

    def get_outputs(self, include_bytecode=True):
        package = Path(self.build_lib, PACKAGE)
        copied = [str(package / name) for name in (*bundled_assets(), NODES_INIT)]
        return [*super().get_outputs(include_bytecode=include_bytecode), *copied]


def build_setup_kwargs():
    """The layout of a checkout, where the nodes are the top-level comfyui_nodes."""
    return {
        "cmdclass": {"build_py": BuildPyWithAssets},
        "packages": [PACKAGE, NODES],
        "package_dir": {PACKAGE: f"src/{PACKAGE}", NODES: NODES},
    }


def build_distribution_kwargs():
    """The layout of a wheel or an install: the nodes are in the package's namespace."""
    nodes = f"{PACKAGE}.{NODES}"
    return {
        "cmdclass": {"build_py": BuildPyWithAssets},
        "packages": [PACKAGE, nodes],
        "package_dir": {PACKAGE: f"src/{PACKAGE}", nodes: NODES},
    }


if __name__ == "__main__":
    setup(**build_distribution_kwargs())
