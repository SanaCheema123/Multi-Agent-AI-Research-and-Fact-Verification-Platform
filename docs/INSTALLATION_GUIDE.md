# Installation guide

Use Windows 11 with Python 3.11, CPU inference, and a prepared local model cache. An 8 GB machine is the target configuration. One local Qwen 2.5 0.5B workflow smoke completed partially while available memory fell below 300 MiB; a successful full research run and concurrent use are not qualified. Reuse the prepared virtual environment and disk artifacts for the demonstration. On a fresh machine, provision the dependencies in a Python 3.11 virtual environment independently before the demo.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`requirements.txt` installs core runtime dependencies. Install `requirements-evaluation.txt` for evaluation commands or `requirements-dev.txt` for evaluation and tests. These dependency ranges are not a fully locked or hash-verified environment.

The demo needs the matching `data/scifact_bgem3.faiss` and `data/scifact_chunks.json`, the saved `results/thresholds.json`, and pre-staged Hugging Face cache files for BGE-M3, MiniLM, and pretrained DeBERTa. The dashboard uses `results/` and `results/experiments/`. Restore these from the prepared project distribution. Keep the original Colab ZIP and its byte-preserved extracted files.

The general application configuration defaults to the `BAAI/bge-reranker-v2-m3` reranker at revision `953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e`. The benchmark profile overrides it with `cross-encoder/ms-marco-MiniLM-L-6-v2` at revision `233902d25c440f23af6f7d6e94d2946bac0bee0a`. The other benchmark models are BGE-M3 at `5617a9f61b028005a4858fdac845db406aefb181` and DeBERTa at `6f5cf0a2b59cabb106aca4c287eed12e357e90eb`.

Create a local `.env` from `.env.example` if one is absent. For online research set `LLM_PROVIDER=gemini` and configure `GEMINI_API_KEY` locally. Keep the credential out of source control and screenshots. Relative paths resolve from the repo root. The website uses the production benchmark profile. The sidebar checks local artifacts and provider configuration. A live request confirms provider availability.

```powershell
.\.venv\Scripts\python.exe -m streamlit run app/app.py
```

For a prepared machine, `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` in the process environment prevent Hugging Face fetching while leaving configured Gemini requests available. Use **Verify → Direct claim (offline)** for local inference or **Evaluation** for saved results. See the [README](../README.md) for the artifact formats and configuration details.
