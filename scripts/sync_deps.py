from __future__ import annotations

import ast
import sys
from pathlib import Path

try:
    import tomllib  # Python 3.11+
except ImportError:
    raise RuntimeError("Python >=3.11 required")

try:
    import tomli_w
except ImportError:
    print("Install tomli-w:")
    print("uv add --dev tomli-w")
    sys.exit(1)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC = PROJECT_ROOT / "src" / "mlutils"
PYPROJECT = PROJECT_ROOT / "pyproject.toml"

# Mapping from imported module -> PyPI package
PACKAGE_MAP = {
    "sklearn": "scikit-learn",
    "cv2": "opencv-python",
    "PIL": "Pillow",
    "yaml": "PyYAML",
    "bs4": "beautifulsoup4",
    "Crypto": "pycryptodome",
}


STDLIB = set(sys.stdlib_module_names)


def extract_imports(file: Path) -> set[str]:
    tree = ast.parse(file.read_text(encoding="utf8"))

    imports = set()

    for node in ast.walk(tree):

        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name.split(".")[0])

        elif isinstance(node, ast.ImportFrom):

            # ignore relative imports
            if node.level > 0:
                continue

            if node.module:
                imports.add(node.module.split(".")[0])

    return imports


all_imports = set()

for file in SRC.rglob("*.py"):
    all_imports |= extract_imports(file)

# remove stdlib
all_imports -= STDLIB

# remove your own package
all_imports.discard("mlutils")

# map package names
deps = sorted(PACKAGE_MAP.get(pkg, pkg) for pkg in all_imports)

print("Detected dependencies:")
for dep in deps:
    print("  ", dep)

with open(PYPROJECT, "rb") as f:
    data = tomllib.load(f)

project = data.setdefault("project", {})
project["dependencies"] = deps

with open(PYPROJECT, "wb") as f:
    tomli_w.dump(data, f)

print("\nUpdated pyproject.toml")