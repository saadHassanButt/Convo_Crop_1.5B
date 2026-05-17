# Convo Crop — Rice Disease Vision-Language System

**Convo Crop** is an end-to-end research and application stack for **interactive rice leaf disease diagnosis**. Instead of returning only a single classification label, the system combines computer vision and natural language so users can upload leaf images, ask follow-up questions, and receive explainable answers grounded in visible symptoms and—when available—field-scale survey data.

The project is developed at **Bahria University Islamabad** with expert collaboration from the **National Center of Artificial Intelligence (NCAI)**. It targets three major rice diseases: **Blast**, **Bacterial Blight**, and **Brown Spot**.

---

## External resources

| Resource | Link | Description |
|----------|------|-------------|
| **Dataset** | [ConvopCrop Final Dataset on Roboflow](https://app.roboflow.com/vlms-npncx/convocrop_final_dataset) | COCO-style rice leaf images with segmentation annotations used for VQA generation and model training |
| **Pre-trained models** | [ConvopCrop Models & Dataset (Google Drive)](https://drive.google.com/drive/folders/1tzqmYocvmVozBGfryHBsyJ77jXWNExsG?usp=sharing) | Fine-tuned FastVLM checkpoints for **0.5B** and **1.5B** variants |

Download model weights from Google Drive and place them in the paths described in [Running the application](#running-the-application) before starting the backend.

---

## What this repository contains

This monorepo bundles four major concerns:

1. **Data & training** — Scripts and notebooks to build VQA training data from Roboflow annotations and fine-tune Apple’s **FastVLM** (0.5B and 1.5B).
2. **Production backend** — A **FastAPI** server that loads the fine-tuned 1.5B model (LoRA merged at startup) and exposes REST APIs for chat, auth, and field metrics.
3. **Web frontend** — A **Next.js** app for login, image-grounded chat, and field severity surveys.
4. **Documentation** — Architecture notes, schema references, and security analysis under `docs/`.

Someone new to the project can think of the flow as: **images + annotations → synthetic conversations → fine-tuned VLM → deployed API + UI**.

---

## High-level architecture

### System overview (deployment)

The live product is a classic three-tier setup: browser UI, inference API, and PostgreSQL. The vision model runs inside the backend process (GPU recommended).

```mermaid
flowchart TB
  subgraph Browser
    UI[Next.js Frontend<br/>localhost:3000]
  end

  subgraph Server
    API[FastAPI Backend<br/>localhost:8000]
    VLM[FastVLM 1.5B + merged LoRA]
    FM[Field metrics engine]
  end

  DB[(PostgreSQL)]

  UI -->|HTTPS JSON + session cookie| API
  API --> VLM
  API --> FM
  API --> DB
  FM --> DB
```

**Important design choices:**

- The frontend talks **directly** to FastAPI (`NEXT_PUBLIC_API_URL`). There are no Next.js API routes for core inference.
- **Prisma** (`frontend/prisma/schema.prisma`) defines the database schema; the backend uses **SQLAlchemy async** against the same tables.
- Sessions use an HTTP-only cookie (`convocrop_session`) with hashed tokens stored in PostgreSQL.
- Field sampling math (incidence, severity index, infected area) is **deterministic Python** on the server; the VLM only consumes the results via a `[Field Context: ...]` prefix when a field assessment exists.

### Machine learning pipeline (offline)

```mermaid
flowchart LR
  RF[Roboflow dataset<br/>COCO segments]
  VQA[VQA generation scripts]
  JSONL[train/valid/test .jsonl]
  FT[LoRA fine-tuning<br/>Jupyter notebooks]
  CKPT[Adapter checkpoints]
  API[Backend model_loader]

  RF --> VQA --> JSONL --> FT --> CKPT --> API
```

**Base model:** [`apple/FastVLM-1.5B`](https://huggingface.co/apple/FastVLM-1.5B) (and a separate 0.5B track under `0.5B_version/`).

**Fine-tuning:** PEFT LoRA on the language side; at inference time adapters are **merged into base weights** (`merge_and_unload()`) for lower latency.

**Training format:** Multi-turn conversations in LLaVA/FastVLM style with `<image>` tokens, optional field-context prefixes, and rice-disease–specific system prompts aligned with `backend/app/config.py`.

---

## Repository directory guide

```
fastvlm1.5B_app/
├── README.md                 ← You are here
├── backend/                  ← Production FastAPI + inference
├── frontend/                 ← Next.js web application
├── 1.5B_scripts/             ← VQA v3 generation + 1.5B finetuning assets
├── 0.5B_version/             ← Earlier 0.5B research track (data, baselines, finetune)
├── model_finetuning/         ← 1.5B notebooks, VQA scripts, eval on unseen images
└── docs/                     ← Deep-dive technical documentation
```

### `backend/` — Inference API and model serving

The backend is the runtime heart of the deployed app.

| Path | Purpose |
|------|---------|
| `app/main.py` | FastAPI application: routes, CORS, startup model load, per-session chat locks |
| `app/inference.py` | Full VLM pipeline: off-topic guards, prompt building, generation, post-processing, disease label extraction |
| `app/model_loader.py` | Loads FastVLM + LoRA, merges weights, exposes vision processor |
| `app/config.py` | Environment-driven settings (model paths, generation limits, system prompt) |
| `app/field_metrics.py` | Deterministic field incidence / severity / area calculations |
| `app/field_sampling_parse.py` | Helpers for parsing sampling-related user text |
| `app/models.py`, `crud.py`, `db.py` | SQLAlchemy ORM and async database access |
| `app/security.py` | Password hashing (PBKDF2) and session token handling |
| `app/schemas.py` | Pydantic request/response models |
| `model/checkpoints/best/` | **Expected location** for LoRA adapter files (not in git — download from Drive) |
| `run_server.py` | Uvicorn entry point |
| `evaluate_unseen_rice.py`, `rice_FT_v6_fixed.py` | Evaluation and training-related utilities |
| `tests/` | Unit tests (e.g. field metrics, sampling parse) |
| `QUICKSTART.md`, `README.md`, `TESTING_GUIDE.md` | Backend-specific setup and testing |

**Default model paths** (overridable via env):

- Base: `apple/FastVLM-1.5B`
- Adapter: `backend/model/checkpoints/best/`

See [backend/QUICKSTART.md](backend/QUICKSTART.md) for step-by-step server setup.

### `frontend/` — Web UI

A **Next.js 16** App Router application with TypeScript, Tailwind-style utilities, and Prisma for schema management.

| Path | Purpose |
|------|---------|
| `app/` | Routes: `/` (auth gate), `/login`, `/signup`, `/home`, `/chat`, `/field-severity`, `/profile` |
| `components/` | UI building blocks: chat, image upload, glass-morphism chrome, 3D `PlantViewer`, auth shells |
| `lib/api.ts` | Axios client (`withCredentials: true`) — all calls to FastAPI |
| `prisma/schema.prisma` | **Source of truth** for PostgreSQL tables (User, Session, Field, FieldAssessment, ChatSession, ChatMessage, …) |
| `public/` | Static assets |
| `QUICKSTART.md`, `README.md` | Frontend setup |

**Key user journeys:**

1. **Chat** — Upload a rice leaf image, ask questions; history and sessions persist in the database.
2. **Field severity** — Define geographic fields, enter quadrat sampling (infected/total counts), compute field-level metrics; results can ground later chat answers.

### `1.5B_scripts/` — VQA dataset generation (v3) and 1.5B training data

This folder holds the **latest** VQA pipeline used for the 1.5B production model.

| Path | Purpose |
|------|---------|
| `generate_vqa_v3.py` | Main script: reads COCO segmentation exports from Roboflow layout, computes per-image and **field-level** severity features, emits diverse multi-turn JSONL conversations (including `[Field Context: ...]` tiers) |
| `vqa_data_v3/` | Generated splits: `train_vqa.jsonl`, `valid_vqa.jsonl`, `test_vqa.jsonl`, plus statistics tooling |
| `vqa_data_v3/generate_vqa_statistics.py` | Dataset statistics and visualization |
| `FastVLM_1_5B_Finetuning_Notebook.ipynb` | Notebook for LoRA fine-tuning on the v3 VQA data |

**Typical usage** (after downloading/exporting the Roboflow dataset locally):

```bash
python generate_vqa_v3.py --dataset_root ./path/to/coco_export --out_dir ./vqa_data_v3
```

The generator encodes IRRI-aligned severity thresholds, expert-backed management text, and irregular conversation-length distributions to better match real user behavior.

### `0.5B_version/` — 0.5B research track

An earlier, self-contained research line using **FastVLM 0.5B**, including baselines and ablations.

| Path | Purpose |
|------|---------|
| `Data_Preperation/` | Image preprocessing and VQA pair generation for the smaller model |
| `ZeroShot_Analysis/` | Zero-shot inference comparisons across multiple VLMs (FastVLM, BLIP-2, PaliGemma, Qwen3-VL, SmolVLM, DeepSeek, etc.) |
| `Finetuning/` | `ConvoCrop_FastVLM_Finetune_v4.ipynb`, training curves, evaluation results, sample `vqa_data/` |
| `README.md` | Project motivation, methodology summary, team contacts |
| `requirements.txt` | Python dependencies for this track |

Use this directory to reproduce **0.5B** experiments or compare against other vision-language baselines. Production deployment in `backend/` targets **1.5B**.

### `model_finetuning/` — 1.5B training workspace

Consolidated artifacts for fine-tuning and offline evaluation (parallel to `1.5B_scripts/`).

| Path | Purpose |
|------|---------|
| `vqa_generation_script.py` | Earlier VQA generation script (v2 lineage; v3 lives in `1.5B_scripts/`) |
| `FastVLM 1.5B Finetuning Notebook.ipynb` | Training notebook |
| `model_weights/` | Example/exported LoRA adapter files (large weights may be gitignored) |
| `vqa_data.zip`, `Dataset.zip` | Archived training data (not always present in clone) |
| `unseen_dataset/` | Held-out test images per class (Blast, Blight, Brownspot) |
| `unseen_data_evaluation/` | Evaluation outputs: confusion matrices, per-class accuracy, NLP metrics JSON |
| `evaluate_unseen_rice.py` | Script to run evaluation on unseen images |

### `docs/` — Supplementary documentation

| File | Contents |
|------|----------|
| [APP_ARCHITECTURE_AND_FLOW.md](docs/APP_ARCHITECTURE_AND_FLOW.md) | Detailed full-stack architecture, API table, inference guards, sequence diagrams |
| [DATABASE_SCHEMA_ACTUAL_VS_DOCUMENTATION.md](docs/DATABASE_SCHEMA_ACTUAL_VS_DOCUMENTATION.md) | Schema notes and Prisma/SQLAlchemy alignment |
| [ASSIGNMENT3_SECURITY_ANALYSIS_REFERENCE.md](docs/ASSIGNMENT3_SECURITY_ANALYSIS_REFERENCE.md) | Security analysis reference |
| `A3-IS-*.pdf` | Related assignment/report PDF |

For backend field-survey specifics, see also [backend/FIELD_SURVEY_FLOW_DETAILED.md](backend/FIELD_SURVEY_FLOW_DETAILED.md).

---

## Core application flows

### 1. Image-grounded chat

1. User authenticates; frontend stores session via cookie.
2. User uploads a JPEG of a rice leaf and asks a question.
3. Frontend `POST /api/chat` with base64 image, `conversation_history`, optional `chat_session_id` and `selected_field_id`.
4. Backend runs guardrails (off-topic question, image relevance, optional quality checks), builds a Qwen2-style chat prompt with vision tokens, generates a response, extracts a disease label, persists messages, returns JSON including optional `field_metrics_state`.

### 2. Field severity survey

1. User creates a **Field** (`POST /api/fields`) with name, optional area, and units (m², kanal, marla, acre, ha).
2. On `/field-severity`, user enters quadrat grids (total vs infected counts per sample).
3. `POST /api/field-metrics/calculate` computes incidence, severity index, infected area, and tier; saves `FieldAssessment` + `FieldSample` rows.
4. When the user chats with that field selected, the latest assessment is injected as `[Field Context: ...]` so management advice respects **field-level** statistics, not only the single leaf in view.

### 3. Authentication

Signup/login create a `Session` row with a SHA-256 hash of a random token; the raw token is sent only in the `Set-Cookie` header. Protected routes resolve the user via `require_user`.

---

## Technology stack

| Layer | Technologies |
|-------|----------------|
| Frontend | Next.js (App Router), React 18, TypeScript, Axios, Prisma, Tailwind/PostCSS, Three.js (decorative 3D) |
| Backend | Python 3, FastAPI, Uvicorn, SQLAlchemy (async), Passlib |
| ML | PyTorch, Hugging Face Transformers, PEFT (LoRA), PIL |
| Database | PostgreSQL |
| Base VLM | Apple FastVLM (0.5B / 1.5B) |

---

## Running the application

### Prerequisites

- **Node.js 18+** and **Python 3.10+**
- **PostgreSQL** database
- **GPU strongly recommended** for FastVLM 1.5B inference (CUDA-capable PyTorch)
- Model checkpoints from [Google Drive](https://drive.google.com/drive/folders/1tzqmYocvmVozBGfryHBsyJ77jXWNExsG?usp=sharing)

### 1. Database

Configure `DATABASE_URL` for both frontend (Prisma migrations) and backend. Apply schema via Prisma from `frontend/`:

```bash
cd frontend
npm install
npx prisma migrate deploy   # or prisma db push for dev
```

### 2. Backend

```bash
cd backend
python -m venv venv
# Windows: venv\Scripts\activate
# Linux/Mac: source venv/bin/activate
pip install -r requirements.txt

# Place downloaded LoRA files under:
# backend/model/checkpoints/best/

export DATABASE_URL="postgresql://user:pass@localhost:5432/convocrop"
export FRONTEND_ORIGIN="http://localhost:3000"
python run_server.py
```

API docs: `http://localhost:8000/docs`  
Health check: `http://localhost:8000/api/health`

### 3. Frontend

```bash
cd frontend
npm install

# Optional: frontend/.env.local
# NEXT_PUBLIC_API_URL=http://localhost:8000
# DATABASE_URL=...

npm run dev
```

Open `http://localhost:3000`.

### Environment variables (backend highlights)

| Variable | Default | Description |
|----------|---------|-------------|
| `DATABASE_URL` | — | PostgreSQL connection string |
| `BASE_MODEL_NAME` | `apple/FastVLM-1.5B` | Hugging Face base model |
| `MODEL_PATH` | `backend/model/checkpoints/best` | LoRA adapter directory |
| `FRONTEND_ORIGIN` | `http://localhost:3000` | CORS allowed origin |
| `COOKIE_SECURE` | `false` | Set `true` behind HTTPS |
| `DEVICE` | `auto` | `cuda`, `cpu`, or `auto` |

---

## Diseases and scope

The system is intentionally **narrow**:

- Supported diseases: **blast**, **blight**, **brownspot**
- Off-topic images and non-agricultural questions are rejected by guardrails in `inference.py`
- Field context and IRRI-inspired severity tiers apply when users complete a field survey

Healthy leaves and edge cases may be labeled `unknown` when confidence is insufficient.

---

## Research context

Convo Crop extends prior agricultural VLMs by emphasizing:

- **Conversational** diagnosis instead of one-shot labels
- **Explainable**, symptom-grounded natural language
- **Field-scale grounding** when survey data exists
- **Expert-aligned** knowledge (IRRI, extension publications, Pakistan-specific survey references in VQA generation)

The 0.5B track includes zero-shot comparisons against several public VLMs under `0.5B_version/ZeroShot_Analysis/`.

---

## Team and contact

**Convo Crop — Bahria University Islamabad**

| Role | Name |
|------|------|
| Supervisor | Dr. Muhammad Asfand-e-Yar |
| Co-Supervisor | Engr. Anwar Iqbal Sanjrani |
| Developers | Qurat-ul-Ain Fatima, Saad Hassan Butt |

**Email:** quratulain.fatima121@gmail.com · saadbutt4597@gmail.com · anwar.iqbal@ncai.nust.edu.pk · asfandeyar.buic@bahria.edu.pk  

**University:** https://www.bahria.edu.pk

---

## Further reading

- [docs/APP_ARCHITECTURE_AND_FLOW.md](docs/APP_ARCHITECTURE_AND_FLOW.md) — exhaustive architecture and API reference
- [backend/README.md](backend/README.md) — API endpoints and backend setup
- [frontend/README.md](frontend/README.md) — UI features and structure
- [0.5B_version/README.md](0.5B_version/README.md) — 0.5B methodology and baselines

---

## Citation

If you use this work in your research, please cite the project and acknowledge the Roboflow dataset and FastVLM base models appropriately. A formal BibTeX entry can be added when a publication is available.

---

## License and assets

- **Dataset:** [Roboflow — convocrop_final_dataset](https://app.roboflow.com/vlms-npncx/convocrop_final_dataset)
- **Model weights:** [Google Drive — ConvopCrop_models_and_dataset](https://drive.google.com/drive/folders/1tzqmYocvmVozBGfryHBsyJ77jXWNExsG?usp=sharing)
- **Base models:** Apple FastVLM on Hugging Face

Large binary files (`.safetensors`, `.zip`, `node_modules/`, `venv/`) are excluded from git via `.gitignore`; clone the repo and download weights separately.
