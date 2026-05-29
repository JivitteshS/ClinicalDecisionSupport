# Architecture — Clinical Decision Support App

## System Overview

```
┌─────────────────────────────────────────────────────────────────┐
│  Mobile App (React Native)                                      │
│                                                                 │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────────┐  │
│  │  HomeScreen   │  │HistoryScreen │  │   SettingsScreen     │  │
│  │  (query UI)   │  │(AsyncStorage)│  │  (server IP config)  │  │
│  └──────┬───────┘  └──────────────┘  └──────────────────────┘  │
│         │  HTTP (local WiFi)                                    │
└─────────┼───────────────────────────────────────────────────────┘
          │
          ▼
┌─────────────────────────────────────────────────────────────────┐
│  FastAPI Backend  (runs on laptop / Raspberry Pi)               │
│                                                                 │
│  POST /query                                                    │
│    │                                                            │
│    ├─► RAG Retriever                                            │
│    │     └─► SentenceTransformers (embed query)                 │
│    │     └─► LanceDB (ANN vector search)                        │
│    │     └─► Returns top-K chunks                               │
│    │                                                            │
│    └─► LocalLLM (llama-cpp-python)                              │
│          └─► GGUF model on CPU (or GPU if available)            │
│          └─► Generates answer conditioned on retrieved context  │
└─────────────────────────────────────────────────────────────────┘
          ▲
          │ (ingestion, one-time)
          │
┌─────────────────────────────────────────────────────────────────┐
│  Document Ingestion Pipeline                                    │
│                                                                 │
│  PDFs / TXT files                                               │
│    └─► pypdf (extract text)                                     │
│    └─► Chunker (400 char, 80 overlap)                           │
│    └─► SentenceTransformers (embed chunks)                      │
│    └─► LanceDB (persist vectors)                                │
└─────────────────────────────────────────────────────────────────┘

Fine-tuning pipeline (separate, GPU machine / Colab):
  HuggingFace datasets (MedMCQA / MedQA / PubMedQA)
    └─► dataset_prep.py (format to instruction tuning JSONL)
    └─► train.py (Unsloth + LoRA fine-tuning)
    └─► Export GGUF → replace model in backend/
```

## Key Design Decisions

| Decision | Choice | Rationale |
|---|---|---|
| Inference engine | llama-cpp-python | Runs GGUF models on CPU; works without GPU |
| Model | Llama 3.2 3B Q4_K_M | Balance of quality and speed on consumer hardware |
| Vector store | LanceDB | Embedded (no server), mobile-friendly, fast ANN |
| Embeddings | all-MiniLM-L6-v2 | 22 MB, runs on CPU in ~50 ms per query |
| Fine-tuning | Unsloth + LoRA | 2–4× faster training; works on free Colab T4 |
| Mobile | React Native | Single codebase for iOS + Android |
| Privacy | No cloud calls | All data stays on local network / device |

## Data Flow — Query

1. User types question in mobile app
2. App sends `POST /query` to backend over WiFi
3. Backend embeds the question (SentenceTransformers)
4. LanceDB returns top-4 most similar document chunks
5. Backend builds prompt: system + chunks + question
6. llama.cpp generates answer token-by-token
7. Response (answer + source citations + latency) returned to app
8. App displays answer; query saved locally to AsyncStorage

## Security Notes

- API has no authentication by default (local WiFi assumed safe)
- For deployment in less trusted environments, add an API key header
- No patient data is sent anywhere — all queries stay on local network
- Query history stored only in device AsyncStorage (no sync)
