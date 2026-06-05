#!/usr/bin/env python
"""Patch basicsr for modern torchvision.

basicsr==1.4.2 imports `torchvision.transforms.functional_tensor`, which was removed
in torchvision >= 0.17. Rewrite that import to `torchvision.transforms.functional`
in the installed package so it works with the cu130 torch stack on the Spark.

Idempotent; safe to run if basicsr isn't installed (it just reports and exits 0).
"""
import pathlib
import sys

try:
    import basicsr  # noqa: F401
except Exception as e:  # noqa: BLE001
    print(f"basicsr not importable ({e}); nothing to patch")
    sys.exit(0)

pkg = pathlib.Path(basicsr.__file__).parent
hits = 0
for f in pkg.rglob("*.py"):
    txt = f.read_text(encoding="utf-8")
    if "functional_tensor" in txt:
        f.write_text(
            txt.replace(
                "torchvision.transforms.functional_tensor",
                "torchvision.transforms.functional",
            ),
            encoding="utf-8",
        )
        hits += 1
        print(f"patched {f}")
print(f"done: patched {hits} file(s)")
