"""Keep the previous file intact if an export fails or is cancelled."""
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def atomic_output(destination):
    dest = Path(destination)
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Match the extension for format detection. Close the handle before the writer opens it on Windows.
    with tempfile.NamedTemporaryFile(dir=dest.parent, prefix=".omni-", suffix=dest.suffix, delete=False) as f:
        temp = Path(f.name)
    try:
        yield temp
        os.replace(temp, dest)
    finally:
        temp.unlink(missing_ok=True)


def protect_inputs(inputs, outputs):
    used = {Path(item).resolve() for item in inputs if item}
    for out in outputs:
        if not out:
            continue
        path = Path(out).resolve()
        if path in used or (path.exists() and any(p.exists() and p.samefile(path) for p in used)):
            raise ValueError(f"Choose a different output name. {path.name} is already in use for this run.")
        used.add(path)

