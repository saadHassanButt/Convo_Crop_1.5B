# Complete application architecture and flow

This document describes how the **Convo Crop / Rice Disease Detection** full-stack application is structured: the Next.js frontend, the FastAPI backend, the vision-language model pipeline, PostgreSQL persistence, and how user journeys connect them.

---

## 1. Purpose and scope

The app supports:

- **Authenticated users** (email/password, HTTP-only session cookies).
- **Vision-language chat** over rice leaf images using a fine-tuned **FastVLM 1.5B** model with **LoRA** weights merged at load time for fast GPU inference.
- **Field-scale severity**: users define geographic **fields**, enter **quadrat sampling** data, and the backend computes incidence, optional severity indices, infected area estimates, and severity tiers. Results are stored and can **ground** chat answers via a `[Field Context: ...]` prefix injected into the model prompt when a field is selected and a latest assessment exists.
- **Chat persistence**: sessions and messages are stored in PostgreSQL; the UI hydrates history on load.

---

## 2. Technology stack

| Layer | Technology |
|--------|--------------|
| Frontend | Next.js (App Router), React, TypeScript, Tailwind-style utility classes, Axios (`withCredentials` for cookies) |
| Backend | Python 3, FastAPI, Uvicorn |
| ML | PyTorch, Transformers, PEFT (LoRA merged into base weights), PIL |
| Database | PostgreSQL; **schema source of truth**: Prisma (`frontend/prisma/schema.prisma`); **runtime access**: SQLAlchemy async (`backend/app/models.py`, `crud.py`) aligned to the same tables |
| Auth | PBKDF2-SHA256 passwords (Passlib); opaque session tokens stored as SHA-256 hashes; cookie `convocrop_session` |

---

## 3. Repository layout (logical)

```
fastvlm1.5B_app/
├── backend/
│   ├── app/
│   │   ├── main.py           # FastAPI app, routes, CORS, startup model load
│   │   ├── config.py         # Env-based settings (model, DB, prompts, guards)
│   │   ├── inference.py      # Guards, prompt build, generate_answer, post-processing
│   │   ├── model_loader.py   # Load FastVLM + LoRA, merge_and_unload(), vision processor
│   │   ├── schemas.py        # Pydantic request/response models
│   │   ├── models.py         # SQLAlchemy ORM (mirrors Prisma)
│   │   ├── crud.py           # Async DB operations
│   │   ├── db.py             # Async engine + session factory
│   │   ├── security.py       # Password + session token helpers, cookie name
│   │   ├── field_metrics.py  # Deterministic field sampling math
│   │   └── field_sampling_parse.py  # Optional text parsing / triggers for sampling UX
│   ├── model/checkpoints/best/      # LoRA adapter + tokenizer artifacts
│   └── run_server.py         # Uvicorn entry
├── frontend/
│   ├── app/                  # Next.js routes (page.tsx per route)
│   ├── components/           # UI (GlassSurface, FloatingLines, chat, auth, etc.)
│   ├── lib/api.ts            # Axios API client + TypeScript types
│   └── prisma/schema.prisma  # DB schema (migrations typically run from frontend tooling)
└── docs/                     # Technical documentation (this file, schema notes, etc.)
```

---

## 4. High-level architecture

```mermaid
flowchart LR
  subgraph client [Browser]
    Next[Next.js App]
  end
  subgraph api [FastAPI Backend]
    Routes[REST routes]
    Inf[inference.generate_answer]
    ML[FastVLM + merged LoRA]
    FM[field_metrics.compute_field_metrics]
    DB[(PostgreSQL)]
  end
  Next -->|"HTTPS JSON + cookies"| Routes
  Routes --> Inf
  Routes --> FM
  Inf --> ML
  Routes --> DB
  FM --> DB
```

- **Single origin for API**: `NEXT_PUBLIC_API_URL` (defaults to `http://localhost:8000`). CORS allows `FRONTEND_ORIGIN` (default `http://localhost:3000`) with credentials.
- **No Next.js API routes** are required for core flows; the browser talks directly to FastAPI.

---

## 5. Backend architecture

### 5.1 Application lifecycle (`main.py`)

1. **Startup**: `load_model()` loads tokenizer (from adapter path or base model fallback), loads **apple/FastVLM-1.5B**, attaches LoRA from `MODEL_PATH`, **merges LoRA into the base weights**, sets eval mode. Failure prevents healthy readiness.
2. **Schema patch**: On startup, runs `ALTER TABLE "ChatSession" ADD COLUMN IF NOT EXISTS "imageBase64" TEXT` so older DBs gain the column without a migration runner on the server.
3. **CORS**: Locked to `FRONTEND_ORIGIN`.
4. **Concurrency**: Per `chat_session_id`, an `asyncio.Lock` serializes concurrent `/api/chat` requests for the same session to avoid races on shared session state.

### 5.2 Configuration (`config.py`)

Important groups:

- **Model**: `BASE_MODEL_NAME`, `MODEL_PATH`, `DEVICE`, half precision, attention implementation, `INFERENCE_IMAGE_MAX_SIDE` (resize before vision tower).
- **Generation**: `MAX_NEW_TOKENS`, follow-up caps, `HARD_CAP_NEW_TOKENS`, repetition penalty, token budget soft limit for compaction.
- **Prompts**: `SYSTEM_PROMPT` (rice diseases only, field context rules), off-topic strings, field survey CTA copy.
- **Server**: `HOST`, `PORT`, `DATABASE_URL`, `FRONTEND_ORIGIN`, `COOKIE_SECURE`.

### 5.3 Model loading (`model_loader.py`)

- Loads **AutoModelForCausalLM** and tokenizer; extracts **image_processor** from the vision tower.
- **PeftModel.from_pretrained** then **`merge_and_unload()`** so inference does not pay per-token CPU/GPU adapter transfers.
- Device: `auto` prefers CUDA.

### 5.4 Inference pipeline (`inference.py`)

End-to-end flow inside `generate_answer(image, question, conversation_history, ...)`:

1. **Guard 1 (question intent)**  
   - Turn 1: tiered keywords / off-topic signals / short-question leniency.  
   - Follow-ups: stricter off-topic and gibberish checks; otherwise allow continuation.  
   - Failure returns `OFF_TOPIC_QUESTION_RESPONSE`.

2. **History preparation**  
   - Strips appended sampling-guidance text from past assistant messages (performance; avoids huge prompts).  
   - Optional **compaction** (`compact_conversation_history`): older turns collapsed into a `[context summary]` user message with disease + optional field survey summary.

3. **Field context prefix** (`_build_field_context_prefix`)  
   - If `FieldMetricsState` contains complete metrics (incidence, samples, areas in ha, severity index, tier) and a known disease label, builds  
     `[Field Context: Disease: ... Field incidence: ... Samples: ... Estimated infected area: ... Field severity index: ... Field severity: ...]`  
   - Injected into user turns via `_build_messages` to match fine-tuning layout.

4. **Prompt**  
   - Qwen2-style chat template; `<image>` token replaced at tokenization with `IMAGE_TOKEN_INDEX` for the vision tower.

5. **Token budget** (`_check_token_budget`)  
   - If prompt exceeds soft limit, aggressively compact history while preserving field prefix injection paths.

6. **Generation**  
   - `model.generate(..., images=pixel_values)` with deterministic decoding (`do_sample=False`), repetition penalty.

7. **Guard 2 (image relevance, turn 1 only)**  
   - If the model does not name a specific disease, a green-pixel heuristic decides plant-like vs non-rice image; non-plant → `OFF_TOPIC_RESPONSE`.

8. **Post-processing**  
   - Clean sentences, reduce cross-disease contamination.  
   - Follow-ups: strip redundant “Looking at the leaf…” prefixes; shorten repeated long field preambles; **B2** cross-turn deduplication with exemptions for sentences containing field-anchor keywords; **B3** quality gate if too much was removed.

9. **Disease label extraction**  
   - `infer_disease()` scores keywords to produce `blast`, `blight`, `brownspot`, or `unknown`.

**Image quality** (`detect_image_quality_issue`): Before expensive generation, can reject blurry/dark/bright/low-contrast images **only when** the image already looks plant-like (so off-topic photos still hit Guard 2).

**Sampling CTA logic** (`maybe_append_sampling_guidance`): Does not append long text to the model reply; it updates `FieldMetricsState` flags and drives API fields `field_survey_cta`, `sampling_guidance_appended`. Multi-field users without a selected field may get `field_choice_prompt` + options when guidance would apply but incidence is missing.

### 5.5 Field metrics (`field_metrics.py`)

Pure Python **deterministic** calculations from `FieldSamplingReport`:

- Per-sample incidence = infected/total × 100; average incidence; optional severity index from 0–5 rating histograms.
- Estimated infected area ≈ (average incidence / 100) × total field area (same unit).
- Unit conversions for display and ha-based context (see `convert_area_to_ha`, `classify_field_severity_band`).
- Output: `FieldMetricsResult` + `FieldMetricsState` for chat round-trip.

### 5.6 HTTP API surface (`main.py`)

| Method | Path | Auth | Role |
|--------|------|------|------|
| GET | `/` | No | API banner |
| GET | `/api/health` | No | Model loaded, device, path |
| POST | `/api/auth/signup` | No | Create user, session cookie |
| POST | `/api/auth/login` | No | Session cookie |
| POST | `/api/auth/logout` | Cookie | Revoke session, clear cookie |
| GET | `/api/auth/me` | Cookie | Current user |
| GET | `/api/fields` | Cookie | List fields |
| POST | `/api/fields` | Cookie | Create field |
| GET | `/api/fields/{id}/assessments` | Cookie | Assessment history |
| POST | `/api/field-metrics/calculate` | Cookie | Compute + persist assessment |
| GET | `/api/chat-sessions` | Cookie | List chat sessions |
| GET | `/api/chat-sessions/{id}` | Cookie | Session + messages |
| POST | `/api/chat` | Cookie | Main VL chat (JSON body, base64 image) |
| POST | `/api/upload` | **No** (legacy/demo) | Multipart image chat without DB session |

Protected routes use `require_user`: reads `convocrop_session` cookie, resolves user via `get_user_by_session_token`.

### 5.7 Data model (PostgreSQL)

ORM entities (`models.py`) match Prisma:

- **User**: id, email, passwordHash, fullName, isActive, timestamps.
- **Session**: tokenHash (SHA-256 of raw token), expiresAt, revokedAt.
- **Field**: user-owned parcel metadata; optional area; `isArchived`.
- **FieldAssessment**: snapshot of one calculation run (metrics, tier, narrative, JSON blobs, optional quadrat radius).
- **FieldSample**: per-quadrat rows linked to an assessment.
- **ChatSession**: title, optional `selectedFieldId`, optional `imageBase64` (last uploaded image for continuity).
- **ChatMessage**: role, content, optional disease label, context status, image rejection flags, `fieldSurveyCtaShown`.

CRUD highlights (`crud.py`):

- Signup/login create rows in **Session** with hashed tokens.
- `save_field_assessment` writes **FieldAssessment** + **FieldSample** rows.
- `upsert_chat_session` / `add_chat_message` drive chat persistence.
- `list_fields_with_assessments_for_user` powers multi-field choice in chat.

---

## 6. Frontend architecture

### 6.1 Routing (`frontend/app`)

| Route | Purpose |
|-------|---------|
| `/` | **Gate**: calls `getMe()`; on success redirects to `/home`, else shows login shell |
| `/login` | Login form |
| `/signup` | Registration |
| `/home` | Marketing-style home: FloatingLines, PlantViewer (lg+), nav to Chat / Field Severity, profile menu |
| `/chat` | Main VL chat: sidebar sessions, image upload, message list, field link, field severity shortcut |
| `/field-severity` | Field selection / creation, quadrat grid input, calls `calculateFieldMetrics` |
| `/profile` | Read-only profile + logout |

All authenticated pages **bootstrap with `getMe()`** and redirect to `/login` on 401.

### 6.2 API client (`lib/api.ts`)

- **Axios instance**: `baseURL = NEXT_PUBLIC_API_URL || http://localhost:8000`, `withCredentials: true`, long timeout for slow inference, JSON content type.
- **Chat**: `sendChatMessage` POSTs `/api/chat` with base64 image (no data-URL prefix required on wire after client normalization), `conversation_history` (role/content only), `chat_session_id`, `selected_field_id`, `field_metrics_state` echoed from last response.
- **Retries**: Limited retries for timeouts and selected HTTP status codes.
- **Helpers**: Types mirror Pydantic schemas; localStorage keys for field metrics snapshot (`fieldMetricsStorageKey`, `CHAT_SESSION_SNAPSHOT_KEY`) support cross-page continuity where implemented.

### 6.3 Chat page flow (`app/chat/page.tsx`)

1. Load user, fields, all chat sessions; for each session, fetch **detail** and map DB messages into UI messages (including `field_survey_cta_shown` → `fieldSurveyCta`).
2. **New chat**: client generates UUID for `chat_session_id` before any server round-trip; first successful `/api/chat` upserts the session server-side.
3. **Send**: builds history from prior messages; sends current JPEG base64 strip as stored; merges assistant reply and updates `fieldMetricsEcho` from `field_metrics_state`.
4. **Field choice**: When API returns `field_choice_prompt`, UI can show options; selecting a field updates local session `selected_field_id` (and clears prompt flags on messages).

### 6.4 Field severity page (`app/field-severity/page.tsx`)

1. Loads fields; optional `?fieldId=` from query selects field.
2. User enters total area, units, samples per quadrant grid (total/infected counts).
3. **Calculate** builds `FieldSamplingReport` + `field_id`, POSTs `/api/field-metrics/calculate`; displays narrative and persists assessment on server.
4. Navigation from chat can pass `fieldId` to pre-select the field linked to the conversation.

### 6.5 UI system

- **GlassSurface** / **GlassPillButton**: Frosted-glass styling for chrome and CTAs.
- **FloatingLines**: WebGL/Three.js animated background (used on home).
- **AuthSplitShell**: Split layout for login/signup branding.
- **MessageList**, **ImageUpload**, **PlantViewer**: Feature-specific components.

---

## 7. End-to-end flows

### 7.1 Authentication

```mermaid
sequenceDiagram
  participant U as User
  participant N as Next.js
  participant A as FastAPI
  participant DB as PostgreSQL
  U->>N: Submit login form
  N->>A: POST /api/auth/login
  A->>DB: verify user + insert Session
  A-->>N: Set-Cookie convocrop_session (httponly)
  N->>A: GET /api/auth/me (subsequent)
  A->>DB: resolve token hash -> User
```

### 7.2 Chat with optional field grounding

1. User selects or creates a chat session and uploads an image (base64 held client-side and sent with each message).
2. Optionally selects a **field** that has a **latest FieldAssessment** (or only one assessed field auto-selected server-side).
3. Backend merges latest assessment into `FieldMetricsState`, runs inference with optional `[Field Context: ...]` injection.
4. Assistant reply stored in **ChatMessage**; client updates local `field_metrics_state` for the next turn.

### 7.3 Field survey without chat

1. User creates a **Field** (`POST /api/fields`).
2. User enters sampling data on `/field-severity` and submits → **`POST /api/field-metrics/calculate`**.
3. Backend computes metrics, saves **FieldAssessment** (+ samples), returns computed result + state for UI display and future chat use.

---

## 8. Operational notes

- **Environment**: Backend needs `DATABASE_URL`, GPU optional but recommended; large RAM/VRAM for FastVLM 1.5B.
- **Cookies**: For HTTPS deployments set `COOKIE_SECURE=true`.
- **Upload endpoint** `/api/upload`: multipart demo path **without** auth or chat-session persistence; primary product flow is `/api/chat`.
- **Prisma vs SQLAlchemy**: Schema changes should be applied to PostgreSQL (Prisma migrations or manual SQL); backend expects tables/enums to exist and matches names/casing used in Prisma (`ChatSession`, `User`, etc.).

---

## 9. Summary

The application is a **single-page-app style Next.js front end** talking to a **FastAPI inference server** that hosts a **merged LoRA FastVLM model**, with **PostgreSQL** holding users, sessions, fields, assessments, and full chat history. Field sampling math is **deterministic on the server**; the VLM consumes **leaf images** plus optional **structured field context** when assessments exist, coordinated through **`FieldMetricsState`** and **`selected_field_id`** across REST APIs and the chat UI.
