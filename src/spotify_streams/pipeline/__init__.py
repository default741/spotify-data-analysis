"""The course pipeline: one module per stage, imported by the notebooks."""

import os
import tempfile
from pathlib import Path

# Windows may shorten the temporary folder's name (ABCDEF~1). joblib then prints
# harmless but alarming clean-up errors, so it is given the full name.
os.environ.setdefault("JOBLIB_TEMP_FOLDER", str(Path(tempfile.gettempdir()).resolve()))
