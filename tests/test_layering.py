"""Which folder may import which. The arrows only point one way:

    core  <-  data, game, model_a  <-  learn, live  <-  experiments

so core knows nothing of the models, the models nothing of the live board, and nothing depends on a
script in experiments/. Imports inside functions count too. web/ runs on its own; tests may import anything.
"""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAY_IMPORT = {
    "core": set(),
    "data": {"core"},
    "game": {"core"},
    "model_a": {"core"},
    "learn": {"core", "model_a"},
    "live": {"core", "model_a"},
    "experiments": {"core", "data", "game", "model_a", "learn", "live"},
}


def imported(path: Path) -> set[str]:
    """The top-level packages a file imports, anywhere in it."""
    found = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            found |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            found.add(node.module.split(".")[0])
    return found


def test_no_folder_imports_from_one_above_it():
    wrong = sorted(f"{path.relative_to(ROOT)} imports {name}"
                   for folder, allowed in MAY_IMPORT.items() for path in (ROOT / folder).rglob("*.py")
                   for name in imported(path) & MAY_IMPORT.keys() - {folder} - allowed)
    assert wrong == []
