# Platform-specific setup

Run these commands from the directory containing `requirements.txt`. The [README](../README.md) covers data preparation and running the experiments.

## Apple Silicon

Use native ARM64 Python 3.12. The macOS build of PyTorch 2.5.1 is available from the default Python package index. Homebrew provides native CBC binaries. [PyTorch installation instructions](https://pytorch.org/get-started/previous-versions/#v251) · [Homebrew CBC formula](https://formulae.brew.sh/formula/cbc)

```bash
brew install cbc
python3.12 -m venv .venv
source .venv/bin/activate
python -c "import platform; print(platform.machine())"  # expect arm64
export PYTHONUTF8=1
mkdir -p .test_artifacts
export TMPDIR="$PWD/.test_artifacts"
git clone https://github.com/JayLi2018/snorkel.git vendor/snorkel
git -C vendor/snorkel checkout 57399e9249ea7a6d621151cc83b06bb1fef6e914
python -m pip install --upgrade pip setuptools wheel
python -m pip install torch==2.5.1
python -m pip install -r requirements.txt
python -m pip check
```

RuleCleaner calls `PULP_CBC_CMD`. PuLP 2.9.0 reads that solver's executable from `PulpCbcPath` in its own platform configuration file. Point the copy in the new virtual environment to the native CBC installation. This also applies to the rule-repair worker processes.

```bash
python - <<'PY'
import configparser
from pathlib import Path
import shutil
import sys
from pulp.apis.core import config_filename

path = Path(config_filename).resolve()
if sys.prefix == sys.base_prefix or not path.is_relative_to(Path(sys.prefix).resolve()):
    raise SystemExit("Activate the project virtual environment first.")
cbc = shutil.which("cbc")
if cbc is None:
    raise SystemExit("Install CBC and make its bin directory available on PATH.")
config = configparser.ConfigParser(interpolation=None)
config.read(path, encoding="utf-8")
config["locations"]["PulpCbcPath"] = cbc
with path.open("w", encoding="utf-8") as file:
    config.write(file)
PY
python -c "import pulp as p; s=p.PULP_CBC_CMD(msg=False); s.tmpDir='.'; m=p.LpProblem('smoke'); x=p.LpVariable('x',lowBound=1,cat='Integer'); m+=x; print(s.path, p.LpStatus[m.solve(s)])"
```

The last command starts a new Python process. Its output should show the Homebrew path to CBC and `Optimal`. The [SMS example](../README.md#3-run-the-code) also records the rule-repair outcome in `status.json`; check it when comparing scores across solver builds.

## Windows

Set `$env:PYTHONUTF8 = '1'` in the PowerShell session **before installing the Snorkel fork**. The pinned fork opens UTF-8 text during its build using Python's default encoding. Keep the README's project-local `TEMP` and `TMP` settings in that session for installation and tests.

If `py -3.12` is unavailable, use your installed Python 3.12 executable to create the virtual environment. If PowerShell blocks `Activate.ps1`, use the virtual environment's interpreter explicitly in place of `python` in every subsequent command. For example:

```powershell
& '.\.venv\Scripts\python.exe' -m pip check
& '.\.venv\Scripts\python.exe' -m project.summarize_report_main --output outputs/report_main
```
