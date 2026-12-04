# Frozen MiniLM environment

Install the [main project environment](../README.md#1-install-dependencies) for rule repair, label aggregation and classifiers. The full report replay restores previously encoded vectors. Create this separate environment if you want to encode new texts or repeat the IMDb token-length audit.

Run all commands from the repository root. Use a new terminal for the encoder so the main project environment remains available in its original terminal. The encoder was run with Python 3.13, PyTorch 2.6.0, Transformers 4.53.2 and NumPy 2.3.1.

**PowerShell**

```powershell
py -3.13 -m venv .venv-encoder
.\.venv-encoder\Scripts\Activate.ps1
```

**Bash**

```bash
python3.13 -m venv .venv-encoder
source .venv-encoder/bin/activate
```

Install PyTorch in the encoder environment. Choose the command for your platform:

| Encoder platform | Command |
|---|---|
| Windows or Linux, CPU | `python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu` |
| Windows or Linux, NVIDIA with a CUDA 12.4-compatible driver | `python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124` |
| macOS, CPU | `python -m pip install torch==2.6.0` |

Install the remaining encoder dependencies. Download and verify the exact model and tokenizer files used in the experiments. The model revision and file hashes are pinned in [the encoder](../project/encode_minilm.py).

```sh
python -m pip install numpy==2.3.1 transformers==4.53.2 tokenizers==0.21.2 huggingface-hub==0.33.4 safetensors==0.5.3
python -m pip check
python -c "from huggingface_hub import snapshot_download; from project.encode_minilm import ASSET_SHA256, MODEL_ID, REVISION; snapshot_download(repo_id=MODEL_ID, revision=REVISION, allow_patterns=list(ASSET_SHA256), local_dir='outputs/models/all-MiniLM-L6-v2')"
python -c "from pathlib import Path; from project.encode_minilm import verify_snapshot; verify_snapshot(Path('outputs/models/all-MiniLM-L6-v2'))"
```

To encode the SMS split from the [training example](../README.md#3-run-the-code), use the same prepared CSV and the saved split:

```sh
python -m project.encode_minilm --data data/sms.csv --split outputs/sms_50_seed1/split.json --model outputs/models/all-MiniLM-L6-v2 --output outputs/sms_vectors --device cpu
```

Use `--device cuda` with the CUDA build. The output folder contains `train.npy`, `test.npy` and a manifest recording IDs, checksums and settings. Return to the project environment for classifier training. See the [reproduction guide](REPRODUCE_REPORT.md) for the tokenizer audit and the experiments that use restored vectors.
