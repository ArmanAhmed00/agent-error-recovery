# Kaggle notebooks

Both notebooks clone `main` from GitHub, so **push first**: Kaggle runs what is on GitHub,
not the local checkout. Kaggle needs a phone-verified account for GPU and Internet.

| Folder | Notebook | Accelerator | What it runs |
|---|---|---|---|
| `notebook-a-serving/` | `aer-week1-a-serving-smoke-timing.ipynb` | GPU T4 x2 | setup, pytest, `scripts/smoke_test.sh`, vLLM timing (qwen2.5-7b; qwen3-8b thinking off / on) |
| `notebook-b-training/` | `aer-week1-b-m1-data-qlora.ipynb` | GPU T4 x2 (uses GPU 0) | setup, pytest, `build_m1` + data-card checks, `src.train.timing`; training + merge only if `RUN_FULL_TRAINING = True` |

Every stage writes `passed` / `FAILED ...` to `/kaggle/working/results/status.json` and its
output to `results/<stage>.log`; a failed stage does not stop the later ones (setup does).
The last cell raises if a stage failed, so the version shows as failed on Kaggle.
ALFWorld data goes to `/tmp/alfworld_data`, outside the saved output.

## With the Kaggle CLI
```bash
uv tool install kaggle --with six     # CLI 2.2.5 imports six but does not declare it
# token: kaggle.com -> Settings -> API -> create a token, then save it to ~/.kaggle/access_token
# (chmod 600) or export KAGGLE_API_TOKEN=...; a legacy ~/.kaggle/kaggle.json also works
# set "id" in each kernel-metadata.json to <your-kaggle-username>/<slug>
kaggle kernels push -p kaggle/notebook-a-serving
kaggle kernels status <user>/aer-week1-a-serving-smoke-timing          # queued / running / complete / error
kaggle kernels output <user>/aer-week1-a-serving-smoke-timing -p kaggle_out/a --file-pattern '^results/'
kaggle kernels logs <user>/aer-week1-a-serving-smoke-timing > kaggle_out/a/run.log
```
`kernel-metadata.json` sets `machine_shape: NvidiaTeslaT4` (GPU T4 x2), GPU and Internet on.

## By hand
kaggle.com -> Code -> New Notebook -> File -> Import Notebook -> pick the `.ipynb`. In the
right panel set *Accelerator = GPU T4 x2* and *Internet = on* (check them even if the import
already set them), then *Save Version -> Save & Run All (Commit)*. When it finishes, the
version's *Output* tab has `results/` (download it) and the *Logs* tab has the full run log.

If the repo ever becomes private: *Add-ons -> Secrets -> GITHUB_TOKEN* (a read-only token)
and attach it to the notebook; the clone cell uses it without printing or saving it.
