"""Architecture as a test: the layer map in docs/ARCHITECTURE.md, enforced.

Two ratchets:
1. **Registration completeness** — every ``quantlib`` module must appear in
   ``MODULE_LAYERS``. Adding a module without registering it (and, per the
   same-commit rule, updating docs/ARCHITECTURE.md) fails the suite.
2. **Layer DAG** — a module may import only *strictly lower* ranks. An upward
   import means the abstraction is in the wrong module; move the shared piece
   down instead of adding the edge.

Keep ``MODULE_LAYERS`` in sync with the table in docs/ARCHITECTURE.md §3 — this
dict is the machine-readable version of that table.
"""
import ast
import os
import unittest

QUANTLIB = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "quantlib")

MODULE_LAYERS = {
    # rank 0 — utilities importable by everyone
    "metrics": 0,
    # rank 1 — data platform, analytics primitives, run utilities
    "data": 1, "edgar": 1, "features": 1, "weights": 1, "decay": 1,
    "validation": 1, "crossval": 1, "simulate": 1, "breakeven": 1, "project": 1,
    # rank 2 — estimators & engines
    "covariance": 2, "engines": 2, "capacity": 2,
    # rank 3 — structural models, backtest audit
    "riskmodel": 3, "regime": 3, "audit": 3,
    # rank 4 — research referee, portfolio analytics, dataset orchestration
    "research": 4, "shadow": 4, "attribution": 4, "datasets": 4, "reporting": 4,
    "optimize": 4, "alphas": 4,
    # rank 5 — construction, independent risk view (read-only consumer of weights)
    "construction": 5, "risk": 5,
    # rank 6 — execution; rank 7 — broker adapters (implement execution's ABC)
    "execution": 6, "brokers": 7,
}


def _modules():
    out = []
    for f in sorted(os.listdir(QUANTLIB)):
        p = os.path.join(QUANTLIB, f)
        if f.endswith(".py") and f != "__init__.py":
            out.append((f[:-3], p))
        elif os.path.isdir(p) and os.path.exists(os.path.join(p, "__init__.py")):
            out.append((f, os.path.join(p, "__init__.py")))
    return out


def _intra_imports(path: str) -> set:
    """Names of quantlib modules imported by the file at ``path``."""
    tree = ast.parse(open(path).read())
    deps = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.level >= 1 and node.module:            # from .x import y
                deps.add(node.module.split(".")[0])
            elif node.level >= 1:                          # from . import x, y
                deps.update(a.name.split(".")[0] for a in node.names)
            elif node.module and node.module.startswith("quantlib."):
                deps.add(node.module.split(".")[1])
            elif node.module == "quantlib":
                deps.update(a.name for a in node.names)
        elif isinstance(node, ast.Import):
            for a in node.names:
                if a.name.startswith("quantlib."):
                    deps.add(a.name.split(".")[1])
    return {d for d in deps if d in MODULE_LAYERS or d != "__init__"}


class ArchitectureTests(unittest.TestCase):
    def test_every_module_is_registered(self):
        unregistered = [m for m, _ in _modules() if m not in MODULE_LAYERS]
        self.assertEqual(
            unregistered, [],
            f"quantlib module(s) {unregistered} missing from MODULE_LAYERS — "
            "register them here AND in docs/ARCHITECTURE.md §3 (same-commit rule).")

    def test_no_upward_or_lateral_imports(self):
        violations = []
        for mod, path in _modules():
            rank = MODULE_LAYERS.get(mod)
            if rank is None:
                continue
            for dep in _intra_imports(path):
                if dep == mod:                 # package importing own submodules
                    continue
                dep_rank = MODULE_LAYERS.get(dep)
                if dep_rank is None:
                    continue
                if dep_rank >= rank:
                    violations.append(f"{mod}(r{rank}) imports {dep}(r{dep_rank})")
        self.assertEqual(
            violations, [],
            "layer violations (modules may import strictly LOWER ranks only): "
            + "; ".join(violations))

    def test_registry_has_no_ghosts(self):
        present = {m for m, _ in _modules()}
        ghosts = [m for m in MODULE_LAYERS if m not in present]
        self.assertEqual(
            ghosts, [],
            f"MODULE_LAYERS lists module(s) {ghosts} that no longer exist — "
            "remove them here and from docs/ARCHITECTURE.md §3.")


if __name__ == "__main__":
    unittest.main()
