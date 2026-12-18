"""Exercise the actual operator scripts locally with no network, scheduler or GPU."""
import json
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tarfile

import pytest

SONIC = Path(__file__).resolve().parents[2] / "scripts/sonic"
KEY = "qwen3.8-27b-nothink"


@pytest.fixture
def shell(tmp_path):
    bash = r"C:\Program Files\Git\bin\bash.exe" if os.name == "nt" else shutil.which("bash")
    if not bash or not Path(bash).exists():
        pytest.skip("requires Bash")
    folder = tmp_path / "scripts/sonic"
    folder.mkdir(parents=True)
    for f in SONIC.iterdir():
        if f.suffix in (".sh", ".sbatch"):
            (folder/f.name).write_bytes(f.read_bytes().replace(b"\r\n", b"\n"))
    prefix = r"""
set -eu
export APPTAINER_TMPDIR=$PWD/cache APPTAINER_CACHEDIR=$PWD/cache SLURM_SUBMIT_DIR=$PWD
unset SONIC_NET BASH_ENV
module() { :; }
nvidia-smi() { :; }
sbatch() { echo "$*" >> submitted; echo 12; return "$submit_status"; }
apptainer() {
    echo "$*" >> calls
    case "$1" in
      run) return "$run_status";;
      exec) printf 'Inter-| Receive\n face |bytes\n'; printf '%6s: 0 0\n' $interfaces; return "$net_status";;
    esac
    return 0
}
export -f module nvidia-smi sbatch apptainer
export interfaces=lo net_status=0 run_status=0 submit_status=0
"""
    def execute(command, rc=0):
        proc = subprocess.run([bash, "--noprofile", "--norc", "-c", prefix+command], cwd=tmp_path,
                              capture_output=True, timeout=40, env={k:v for k,v in os.environ.items()
                                                                    if k.upper() != "BASH_ENV"})
        assert proc.returncode == rc, (proc.stdout,proc.stderr)
        return proc.stdout
    execute("""for f in scripts/sonic/*; do bash -n "$f"; done
mkdir -p data/crisisbench/requests
echo test > data/crisisbench/requests/raw.jsonl
echo image > bench.sif
sha256sum bench.sif > bench.sif.sha256""")
    return execute


def test_sonic_jobs_match_the_scheduler():
    """Sonic's gpu partition includes V100s, which the pinned vLLM cannot use, and its scheduler
    rejects any job that requests memory."""
    for name, gpus, kind in (("dryrun", 1, '"h100|a100|l40s"'), ("model", 2, "h100"), ("implant", 2, "h100")):
        text = (SONIC/f"{name}.sbatch").read_text(encoding="utf-8")
        for line in ("--partition=gpu", f"--constraint={kind}", f"--gres=gpu:{gpus}"):
            assert f"#SBATCH {line}\n" in text, (name, line)
    for script in SONIC.glob("*.sbatch"):
        assert "#SBATCH --mem" not in script.read_text(encoding="utf-8"), script.name


def test_sonic_setup_keeps_stop_on_error(shell):
    """Loading the module relaxes the strict flags briefly. They must come back, or a failed
    inference step would be logged as finished."""
    out = shell("set -euo pipefail; source scripts/sonic/common.sh; set -o | grep -E 'errexit|nounset|pipefail'")
    assert out.decode().split()[1::2] == ["on", "on", "on"]


def test_sonic_submit(shell, tmp_path):
    cmd = "bash scripts/sonic/submit.sh "
    for args in ("-- raw", "--released --keys -- raw", "--released -- missing",
                 "--released --keys bad -- raw", "--released -- ../raw"):
        shell(cmd+args, 2)
    assert not (tmp_path/"submitted").exists()
    shell(cmd+"--released --keys "+KEY+" -- raw")
    assert "model.sbatch "+KEY+" raw" in (tmp_path/"submitted").read_text()
    shell("submit_status=7; "+cmd+"--released -- raw", 7)
    assert len((tmp_path/"submitted").read_text().splitlines()) == 2
    shell("echo corrupt > bench.sif; "+cmd+"--released -- raw", 2)


def test_sonic_overnight_chain(shell, tmp_path):
    cmd = "bash scripts/sonic/overnight.sh"
    shell(cmd, 2)                                            # no snapshot: not an unpacked bundle
    shell("rm bench.sif; echo x > snapshot.txt; "+cmd)
    sent = (tmp_path/"submitted").read_text().splitlines()
    assert [next(w for w in line.split() if w.endswith(".sbatch")).split("/")[-1] for line in sent[:4]] == [
        "build.sbatch", "fetch.sbatch", "dryrun.sbatch", "fetch.sbatch"]
    assert "dependency" not in sent[0] and all("--dependency=afterok:12 " in line for line in sent[1:4])
    assert sent[3].endswith("--sonic") and all("/proc/driver" in line for line in sent[4:])
    assert not any("model.sbatch" in line or "implant" in line for line in sent)
    shell(cmd, 2)                                            # never queue the chain twice


def test_sonic_fetch_job_retries_then_fails(shell, tmp_path):
    (tmp_path/"scripts/sonic/fetch_weights.sh").write_text('echo "$@" >> tries; [ "$(wc -l < tries)" -ge "$need" ]\n', newline="\n")
    shell("export FETCH_PAUSE=0 need=3; bash scripts/sonic/fetch.sbatch --dryrun")
    assert (tmp_path/"tries").read_text() == "--dryrun\n"*3
    shell("rm tries; export FETCH_PAUSE=0 need=9; bash scripts/sonic/fetch.sbatch --sonic", 1)
    shell("bash scripts/sonic/fetch.sbatch", 2)


def test_sonic_no_fallback_or_reuse(shell, tmp_path):
    cmd = "bash scripts/sonic/model.sbatch "+KEY+" raw"
    shell("net_status=3; "+cmd, 2)
    shell("export SONIC_NET=host; "+cmd, 2)
    shell("export interfaces='lo enp2s0f0'; "+cmd, 2)          # a flag that isolates nothing
    shell("export interfaces=enp2s0f0; "+cmd, 2)
    calls = tmp_path/"calls"
    assert "run --" not in calls.read_text()
    shell(cmd)
    assert "run --" in calls.read_text() and "--network none --env" in calls.read_text()
    shell("echo next > bench.sif; sha256sum bench.sif > bench.sif.sha256; "+cmd, 2)
    shell("mkdir -p data/crisisbench/implant/corpus; "+cmd, 2)
    shell("run_status=7; bash scripts/sonic/dryrun.sbatch", 7)
    assert "dryrun check" not in calls.read_text()
    shell("bash scripts/sonic/dryrun.sbatch")
    assert "dryrun check" in calls.read_text()


def test_sonic_implant_release_and_smoke(shell, tmp_path):
    cmd = "bash scripts/sonic/implant.sbatch --released "
    shell("mkdir -p data/crisisbench/implant; touch data/crisisbench/implant/{manifest,assignment}.json")
    shell(cmd+"bad smoke", 2)
    shell(cmd+"a"*64+" "+KEY, 2)
    shell("run_status=7; "+cmd+"a"*64+" smoke", 7)
    shell(cmd+"a"*64+" "+KEY, 2)
    shell(cmd+"a"*64+" smoke")
    shell(cmd+"b"*64+" "+KEY, 2)
    shell(cmd+"a"*64+" "+KEY)
    assert (tmp_path/"calls").read_text().count("implant.train --family "+KEY) == 8


def test_sonic_pack_allowlist(tmp_path):
    ps = shutil.which("powershell") or shutil.which("pwsh")
    if not ps or not shutil.which("tar"):
        pytest.skip("requires PowerShell and tar")
    # Fake only the clean Git snapshot in an isolated folder. Exercise the real hashes and tar.
    digest = hashlib.sha256(b"x").hexdigest()
    d = "data/crisisbench/"
    expected = [d+"requests/raw.jsonl",d+"dryrun/requests/raw.jsonl",d+"dryrun/manifest.json"]
    for path in expected + [d+"dryrun/keys.json",d+"requests/extra.jsonl","crisisbench/run/models.yaml",
                            "docs/research/ec27/inputs.json"]:
        (tmp_path/path).parent.mkdir(parents=True,exist_ok=True)
        (tmp_path/path).write_bytes(b"x")
    (tmp_path/expected[2]).write_text(json.dumps({"files":{"raw":{"sha256":digest,"source_sha256":digest}}}))
    (tmp_path/"docs/research/ec27/inputs.json").write_text(json.dumps({"models":digest,"requests":{"raw":digest}}))
    shutil.copyfile(SONIC/"pack.ps1",tmp_path/"pack.ps1")
    (tmp_path/"test.ps1").write_text("""
$ErrorActionPreference = 'Stop'
function git {
    $global:LASTEXITCODE = 0
    switch ($args[0]) {
        'rev-parse' { if ($args[1] -eq '--show-toplevel') { (Get-Location).Path } else { 'snapshot' } }
        'status' { }
        'ls-files' { 'scripts/sonic/common.sh' }
        '-c' {
            if (($args -join ' ') -notlike '* crisisbench scripts/sonic docs/research/ec27/Apptainer.def') { throw 'unexpected archive' }
            Set-Content -LiteralPath (Join-Path $PWD 'bundle/code.tar') -Value 'test'
        }
        default { throw 'unexpected git command' }
    }
}
./pack.ps1 -Out (Join-Path $PWD 'bundle')
""")
    proc = subprocess.run([ps,"-NoProfile","-File","test.ps1"],cwd=tmp_path,capture_output=True,timeout=40,
                          env={k:v for k,v in os.environ.items() if k.upper() != "PSMODULEPATH"})
    assert proc.returncode == 0, (proc.stdout,proc.stderr)
    with tarfile.open(tmp_path/"bundle/data.tar") as archive:
        assert sorted(archive.getnames()) == sorted(expected)
    assert len((tmp_path/"bundle/SHA256SUMS").read_text().splitlines()) == 3


def test_container_code_needs_no_scipy(tmp_path):
    """The pinned vLLM image has no SciPy. Everything that runs inside it, including the dry-run
    check and its parsers, must work without it; a build once failed on exactly this."""
    import subprocess, sys
    root = Path(__file__).resolve().parents[2]
    out = tmp_path / "runs"
    code = f"""
import importlib, importlib.abc, runpy, sys
sys.path.insert(0, {str(root)!r})
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name.split('.')[0] == 'scipy':
            raise ImportError('no scipy in the image')
sys.meta_path.insert(0, Block())
for m in ['crisisbench.run.plan', 'crisisbench.run.dryrun', 'crisisbench.run.freeze', 'crisisbench.run.runner',
          'crisisbench.run.backends', 'crisisbench.prompts.parse', 'crisisbench.prompts.identify',
          'crisisbench.prompts.recall', 'crisisbench.implant.design', 'crisisbench.implant.train',
          'crisisbench.implant.run']:
    importlib.import_module(m)
from crisisbench.run import plan
plan.main(['--models', 'qwen3-1.7b-think', 'qwen3-1.7b-nothink', '--requests',
           {str(root / 'data/crisisbench/dryrun/requests')!r}, '--out', {str(out)!r}, '--backend', 'fake'])
from crisisbench.run import dryrun
from pathlib import Path
assert dryrun.check(Path({str(out)!r}))['models']
assert not any(k.startswith('scipy') for k in sys.modules)
"""
    proc = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr[-3000:]
