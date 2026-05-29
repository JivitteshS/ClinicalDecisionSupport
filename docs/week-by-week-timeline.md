# Week-by-Week Build Timeline

## Phase 1 — Working Prototype (Weeks 1–3)

Goal: Ask a clinical question → get an answer. Prove the stack works end-to-end.

### Week 1 — Backend skeleton

- [ ] Clone repo, run `bash scripts/setup.sh`
- [ ] Download base Llama 3.2 3B GGUF (`bash scripts/download_model.sh`)
- [ ] Verify `backend/inference/model.py` loads and generates text
- [ ] Start FastAPI with `python -m backend.main`
- [ ] Test `/health` and `/query/raw` with `curl` or Postman
- [ ] **Deliverable**: Text generation working locally via API

### Week 2 — Mobile UI

- [ ] Install React Native toolchain (`npx react-native doctor`)
- [ ] `cd mobile && npm install`
- [ ] Run on Android emulator or physical device
- [ ] Update `API_BASE_URL` in `src/services/api.ts` to your laptop IP
- [ ] Send a query from the mobile app, see the response
- [ ] **Deliverable**: End-to-end query on the phone over WiFi

### Week 3 — Polish & demo prep

- [ ] Add quick-prompt chips for common questions
- [ ] Implement query history (AsyncStorage)
- [ ] Add loading/error states
- [ ] Record a 2-minute demo video for portfolio
- [ ] **Deliverable**: Demo-ready Phase 1 app

---

## Phase 2 — RAG Layer (Weeks 4–5)

Goal: Answers grounded in real medical documents with source citations.

### Week 4 — Document ingestion

- [ ] Download reference PDFs (`bash scripts/ingest_sample_data.sh`)
- [ ] Run ingestion pipeline; verify chunks in LanceDB
- [ ] Test retriever: `python -c "from backend.rag import retrieve_texts; print(retrieve_texts('amoxicillin dose child')[:1])"`
- [ ] **Deliverable**: Vector store populated with medical docs

### Week 5 — RAG integration & eval

- [ ] Switch mobile app to use `/query` (RAG) instead of `/query/raw`
- [ ] Verify source citations appear in the app
- [ ] Manual A/B test: same questions with/without RAG
- [ ] Log latency; optimise `TOP_K` and `CHUNK_SIZE` if needed
- [ ] Add at least 3 more PDFs (drug references, triage guidelines)
- [ ] **Deliverable**: RAG-augmented answers with citations, quantified improvement

---

## Phase 3 — Fine-Tuning (Weeks 6–8)

Goal: Close the fine-tuning gap on your resume with measurable accuracy gains.

### Week 6 — Dataset preparation

- [ ] Prepare MedMCQA: `python finetune/dataset_prep.py --dataset medmcqa`
- [ ] Prepare MedQA: `python finetune/dataset_prep.py --dataset medqa_usmle`
- [ ] Merge: `python finetune/dataset_prep.py --merge`
- [ ] Inspect 20 random rows to verify formatting
- [ ] **Deliverable**: ~50 k curated training examples

### Week 7 — Fine-tuning run (Colab or GPU machine)

- [ ] Upload project to Colab / cloud VM
- [ ] Install fine-tuning deps: `pip install -r finetune/requirements.txt`
- [ ] Run baseline eval on 200 MedMCQA held-out samples → record accuracy
- [ ] Start training: `python finetune/train.py --epochs 3 --max_steps 2000`
- [ ] Monitor loss curve; adjust LR if diverging
- [ ] **Deliverable**: LoRA adapter + GGUF export

### Week 8 — Evaluation & portfolio write-up

- [ ] Copy fine-tuned GGUF to `models/`
- [ ] Run eval: `python eval/evaluate.py --base_model models/llama-3.2-3b-q4_k_m.gguf --ft_model models/llama-3.2-3b-medical-q4_k_m.gguf --data data/processed/medmcqa.jsonl`
- [ ] Update `MODEL_PATH` in `backend/config.py` → restart server
- [ ] Compare responses: base vs fine-tuned on 10 hard questions
- [ ] Write a 1-page project summary (problem, stack, results, lessons)
- [ ] Push to GitHub with a strong README
- [ ] **Deliverable**: Quantified accuracy improvement; portfolio-ready project

---

## Resume Talking Points (after Phase 3)

> "Built an offline clinical decision support app for resource-limited healthcare
> settings. Fine-tuned Llama 3.2 3B on ~50 k medical QA samples (MedMCQA +
> MedQA) using Unsloth + QLoRA, achieving a **+X pp** improvement in MCQ
> accuracy over the base model. Implemented retrieval-augmented generation with
> LanceDB and SentenceTransformers, serving answers via a FastAPI backend to a
> React Native mobile app — all with zero cloud dependencies."
