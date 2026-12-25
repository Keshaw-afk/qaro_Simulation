"""This project must not load code from other projects of the repository (rule 2 in ../AGENTS.md):  python tests/test_independent.py"""
import ast
import importlib
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
REPO = ROOT.parent
sys.path.insert(0, str(ROOT / "search_rescue"))
import scenario  # noqa: E402,F401  (first: selects the big arena, adds borrowed/)

for m in ("brain", "planners", "sim2d", "run2d", "slam", "decisions", "viz", "vision", "gen_world"):
    importlib.import_module(m)
foreign = [m.__file__ for m in list(sys.modules.values()) if getattr(m, "__file__", None)
           and REPO in (f := pathlib.Path(m.__file__).resolve()).parents and ROOT not in f.parents and ".venv" not in f.parts and "site-packages" not in f.parts]
assert not foreign, f"loaded from another project: {foreign}"
assert "gymnasium" not in sys.modules and "torch" not in sys.modules, "the training packages should not be needed"
# files that need ROS or Gazebo cannot be imported here: no other project's path may appear in their code (comments and docstrings may name one)
others = [p.name for p in REPO.iterdir() if p.is_dir() and (p / "AGENTS.md").exists() and p != ROOT]
for f in ROOT.rglob("*.py"):
    if ".venv" in f.parts or f == pathlib.Path(__file__).resolve():
        continue
    tree = ast.parse(f.read_text(encoding="utf-8"))
    docs = {id(n.value) for n in ast.walk(tree) if isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)}
    bad = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs and any(o in n.value for o in others)]
    assert not bad, f"{f.relative_to(ROOT)} lines {bad} use another project's path"
print("independence test passed")
