import ast
import sys
from pathlib import Path
from pkg_resources import require

root = Path(sys.argv[1])
swin = root / "detection/al3d_det/models/image_modules/swin_model"
for name in ("build", "runtime"):
    for line in (swin / ("requirements/" + name + ".txt")).read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            print("Swin", line, require(line))
for path in (root / "utils/setup.py", root / "detection/setup.py"):
    declarations = [ast.literal_eval(node.value) for node in ast.walk(ast.parse(path.read_text()))
                    if isinstance(node, ast.keyword) and node.arg == "install_requires"]
    assert len(declarations) == 1
    for dependency in declarations[0]:
        if dependency == "spconv":
            print(path, dependency, "approved equivalent:", require("spconv-cu111==2.1.25"))
            assert not any(item.key == "spconv" for item in __import__("pkg_resources").working_set)
        else:
            print(path, dependency, require(dependency))
print("Declared develop dependencies verified")
