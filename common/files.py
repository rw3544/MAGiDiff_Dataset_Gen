"""Publish a complete output file only after its writer has closed it."""

import os
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4


@contextmanager
def atomic_path(destination):
    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Keep the suffix for NumPy and FITS and stay on the destination filesystem.
    temporary = path.with_name(f".{path.stem}.{uuid4().hex}{path.suffix}")
    try:
        yield str(temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
