# Common setup of the notebooks:  sys.path.insert(0, "../python"); from nbsetup import *
# Builds the C++ module pypic for the Python running the notebook (cmake, quiet
# unless it fails), then imports numpy, matplotlib, pandas, pypic and the helpers.

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build"

for cmd in (["cmake", "-S", str(ROOT), "-B", str(BUILD), f"-DPython_EXECUTABLE={sys.executable}"],
            ["cmake", "--build", str(BUILD)]):
    out = subprocess.run(cmd, capture_output=True, text=True)
    if out.returncode:
        raise RuntimeError(f"{' '.join(cmd)} failed:\n{out.stdout}\n{out.stderr}")
sys.path.insert(0, str(BUILD))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pypic  # noqa: E402

from config import SPECIES, load_cases, load_run, run_config  # noqa: E402,F401
from nbtools import compare, report  # noqa: E402,F401
from pictools import M, Q, plasma, push, run_pic, unit  # noqa: E402,F401

plt.rcParams.update({"figure.dpi": 130,          # sharper figures in the notebook
                     "savefig.dpi": 200,
                     "font.size": 11})
pd.set_option("display.max_columns", 20)
pd.set_option("display.float_format", "{:.6g}".format)
