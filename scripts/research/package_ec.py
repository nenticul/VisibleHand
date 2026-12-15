"""Create a deterministic, anonymous verification bundle locally. Never publish."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[2]
DOC = ROOT / "docs" / "research" / "ec27"
OUTPUT = ROOT / "output" / "pdf" / "verification.zip"
README = """# Aggregate verification supplement

Run `python -I verify.py` from the extracted directory with Python 3, NumPy and
SciPy installed. No network access or model weights are used. Tested with
Python 3.12.10, NumPy 2.5.0 and SciPy 1.18.0.

The script checks the reported asymptotic contrasts against feasible paths,
evaluates the finite threshold by explicit binomial summation, and obtains an
upper bound by optimizing over every possible count payment in a relaxation.
It also recomputes the coordinate padding needed to include the
tree control and verifies the signed exposure weights by direct least squares.

Inputs in study.json are aggregates from the paper. Probabilities are clipped
to [0.001, 0.999]. Gains are in nats except the Brier sensitivity. Limits are
fractions before conversion to percentages. Menu labels follow the paper.

The study file includes the annual counts, cutoff sensitivity simulations,
ranking thresholds and delay refits for inspection. Verification starts at
those aggregate inputs. This bundle contains no individual forecasts or raw
source data and cannot reproduce the fits, check dataset provenance or
establish anything about production language models. No claim is made that
a numerical check independently validates a proof.
"""


def build():
    r = json.loads((DOC/"generated"/"results.json").read_text(encoding="utf-8"))
    if r["synthetic"]:
        raise ValueError("the bundle requires the historical analysis")
    selected = {k:r[k] for k in ("calibration","ladder_stress","rankings","refits","stress")}
    data = {"README.md":README.encode(), "verify.py":(DOC/"verify.py").read_text(encoding="utf-8").encode(),
            "study.json":(json.dumps(selected, sort_keys=True, indent=2, allow_nan=False)+"\n").encode()}
    with tempfile.TemporaryDirectory() as work:
        for name,raw in data.items():
            (Path(work)/name).write_bytes(raw)
        subprocess.run([sys.executable,"-I","verify.py"],cwd=work,check=True)
    OUTPUT.parent.mkdir(parents=True,exist_ok=True)
    with ZipFile(OUTPUT,"w") as archive:
        for name,raw in data.items():
            archive.writestr(ZipInfo(name,(1980,1,1,0,0,0)),raw,compress_type=ZIP_DEFLATED)
    print(hashlib.sha256(OUTPUT.read_bytes()).hexdigest(),OUTPUT)


if __name__ == "__main__":
    build()
