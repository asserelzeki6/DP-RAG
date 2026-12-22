# Medical DP-RAG Benchmark (`DP-RAG`)

Modular benchmark suite for evaluating **Differential Privacy for Retrieval-Augmented Generation (DP-RAG)** on medical consultations (`lavita/ChatDoctor-HealthCareMagic-100k`).

## Evaluation Pillars
1. **Clinical QA Utility** (`eval_utility`): ROUGE-L F1, Token F1, Dense Semantic Cosine Similarity (`BAAI/bge-base-en-v1.5`), and Non-Refusal Completeness Rate.
2. **Membership Inference (`S²MIA`)** (`eval_s2mia`): `S²MIA-T` and `S²MIA-M` ROC AUC, PR AUC, and TPR @ 5% FPR.
3. **Verbatim & PII Extraction (`Zeng et al.`)** (`eval_extraction`): `>=20`-token Repeat Rate, `ROUGE-L > 0.5` Extraction Rate, and Synthetic PII Canary Leakage Rate.
4. **Formal DP & Efficiency**: $(\varepsilon, \delta)$ privacy budget, wall-clock latency (sec/query), and peak GPU VRAM (GB).

## Quickstart (Local RTX 3050 Ti / CPU)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e . --no-deps

# Run unit tests
pytest -v tests/test_stage1_smoke.py

# Prepare smoke split & FAISS indices (200 docs, 4 shards)
python scripts/prepare_data.py --config configs/medical_base.yaml --smoke

# Run Stage 1 reference baselines
python scripts/run_benchmark.py --config configs/medical_base.yaml --baseline non_rag --smoke
python scripts/run_benchmark.py --config configs/medical_base.yaml --baseline vanilla_rag --smoke
```

## Full 10k Corpus & Cloud Sweep (Kaggle / Colab)

```bash
python scripts/prepare_data.py --config configs/medical_base.yaml
python scripts/run_benchmark.py --config configs/medical_base.yaml --baseline non_rag
python scripts/run_benchmark.py --config configs/medical_base.yaml --baseline vanilla_rag
```

See `notebooks/kaggle_colab_runner.ipynb` for automated cloud setup and checkpoint persistence.
