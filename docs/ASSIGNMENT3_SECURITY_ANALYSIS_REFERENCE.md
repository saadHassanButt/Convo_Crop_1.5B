# Assignment 3 (CSC-407) — Security Analysis Reference for Convo Crop / FastVLM App

This document supports **FYP-based Assignment 3** (*Information Security — Security Analysis and Results Evaluation, CLO3*). It summarizes what the assignment asks for, then catalogs **security-relevant mechanisms** in this repository (API, backend, database, client), plus **default behaviors** of **FastAPI** and **PostgreSQL** you can cite academically.

**Source assignment (read successfully):** *Assignment 3 — FYP-Based Security Analysis and Results Evaluation* — objectives include problem recap, threat/risk identification, technique selection with alternatives, implementation overview, **results with tables/graphs**, and critical analysis; submission **IEEE two-column, 4–6 pages**; rubric totals **5 marks** across five criteria (threats/risks, technique appropriateness, results/metrics, critical analysis/comparison, IEEE/integrity).

---

## 1. How to use this file for your IEEE paper

| Assignment section | What to pull from this doc |
|--------------------|----------------------------|
| **Problem recap + security relevance** | §2 (short); tie agriculture data + user accounts + model abuse |
| **Threats and risks** | §3 + §8 (residual risks) |
| **Techniques + justification + alternative** | §4; compare e.g. session cookies vs JWT, PBKDF2 vs bcrypt/Argon2 |
| **Implementation overview** | §4–5; cite `docs/APP_ARCHITECTURE_AND_FLOW.md` for pipeline |
| **Results and evaluation metrics** | §7 — add your **own** measured numbers (latency, login attempts, etc.) |
| **Critical analysis** | §8 strengths/weaknesses |

This Markdown is a **technical inventory**, not a finished IEEE paper.

---

## 2. Problem and security relevance (concise)

**Problem (FYP):** Vision-language assistance for **rice disease** from leaf images, optional **field severity** from sampling data, with **accounts** and **persistent chat**.

**Security relevance:**

- **Confidentiality:** User email, names, chat text, images (base64), field locations, assessment metrics.
- **Integrity:** Field metrics and chat history must not be altered or read across user boundaries.
- **Availability:** Heavy ML inference can be abused for **resource exhaustion**; dependency and error paths affect uptime.
- **Abuse / safety:** Off-topic uploads, prompt stuffing, and **unauthenticated legacy upload** (see §8).

---

## 3. Example threats and risks (for your risk table)

You should tailor likelihood/impact to your deployment; below is a starter aligned with this codebase.

| Threat / vulnerability | Example manifestation | Typical impact | Notes in this project |
|------------------------|------------------------|----------------|------------------------|
| **Stolen session cookie** | XSS, malware, physical access | Account takeover | HTTP-only cookie reduces JS theft; HTTPS + `Secure` needed in production |
| **Credential guessing / stuffing** | Brute force on `/api/auth/login` | Account compromise | Generic failure message; **no rate limiting** in code |
| **SQL injection** | Malicious strings in inputs | Data breach / tampering | **SQLAlchemy parameterized queries**; IDs from validated paths |
| **IDOR** on fields/chats/sessions | Guess UUIDs | Cross-user data access | **Scoped by `user.id`** in CRUD (`get_field_for_user`, session list, etc.) |
| **CORS misconfiguration** | Evil site calls API with user cookies | CSRF-like data exfil | **Single allowed origin** + `allow_credentials=True` |
| **Inference DoS** | Flood `/api/chat` | Cost, SLA breach | Long timeout client-side; **no per-IP rate limit** in app |
| **Information disclosure** | `/docs`, `/api/health`, stack traces | Reconnaissance | OpenAPI UI enabled by default in FastAPI; health exposes device/path |
| **Cleartext transport** | HTTP only | Cookie / body sniffing | Use TLS reverse proxy; set `COOKIE_SECURE=true` |
| **Weak DB credentials** | Default `DATABASE_URL` in `config.py` | DB breach | Environment-specific secrets required |
| **Unauthenticated GPU use** | `POST /api/upload` | Abuse of compute | **No auth** on this endpoint |

---

## 4. Security mechanisms implemented in *this* application

### 4.1 Authentication and session management

| Mechanism | Implementation | Location / detail |
|-----------|----------------|-------------------|
| **Password hashing** | **PBKDF2-SHA256** via Passlib `CryptContext` (avoids bcrypt backend issues on some Windows setups) | `backend/app/security.py` — `hash_password`, `verify_password` |
| **Session token generation** | **`secrets.token_urlsafe(48)`** — cryptographically strong randomness | `backend/app/security.py` |
| **Token storage** | Only **SHA-256 hash** of raw token in DB; raw token sent once in **HTTP-only** cookie | `hash_session_token`; `Session.tokenHash` |
| **Cookie name** | `convocrop_session` | `SESSION_COOKIE_NAME` |
| **Cookie flags** | `httponly=True`, `samesite="lax"`, `secure=COOKIE_SECURE` (env, default false for local dev), `path="/"`, **14-day** `max_age` | `main.py` `_set_session_cookie` |
| **Session validation** | Join `User` ↔ `Session`: token hash match, **not revoked**, **not expired**, **`User.isActive`** | `crud.get_user_by_session_token` |
| **Logout** | Sets `revokedAt` on session row; clears cookie | `revoke_session_by_token`, `/api/auth/logout` |
| **Login failure** | Same **401** message for bad email or password (**limits user enumeration** slightly) | `main.py` login |

**Dependency injection for protection:** Sensitive routes use `Depends(require_user)` so the handler receives a resolved `User` or **401**.

### 4.2 Authorization (access control)

| Area | Control |
|------|---------|
| **Fields** | `list_fields_for_user`, `get_field_for_user`, `create_field_for_user` — all keyed by **authenticated `user.id`** |
| **Assessments** | Field ownership verified before listing assessments or saving metrics |
| **Chat sessions** | Listed and loaded only for **current user**; 404 if session ID not in user’s set |
| **Chat inference** | `/api/chat` requires auth; **`chat_session_id` lock** per session reduces concurrent write races on same session |

### 4.3 API layer — transport, CORS, validation

| Mechanism | Detail |
|-----------|--------|
| **CORS** | **`CORSMiddleware`**: `allow_origins=[FRONTEND_ORIGIN]` (single origin, default `http://localhost:3000`), **`allow_credentials=True`**, methods/headers broadly allowed | `main.py` |
| **Input validation** | **Pydantic v2** models: bounded lengths, numeric ranges, `field_validator` / `model_validator` (e.g. `infected_plants <= total_plants`, email strip + `@` check) | `backend/app/schemas.py` |
| **Password policy (minimal)** | Signup: password **min length 6**, max 128 | `AuthSignupRequest` |
| **Generation bounds** | Client `max_new_tokens` capped in schema; server **`HARD_CAP_NEW_TOKENS`** in config | `schemas.py`, `config.py` |
| **HTTP errors** | Structured **401 / 403 / 404 / 409 / 400 / 503** via `HTTPException` | `main.py` |

### 4.4 Application-layer “guards” (abuse and quality)

These are **not cryptographic** controls but affect **misuse, safety, and prompt integrity**:

| Mechanism | Role |
|-----------|------|
| **Question intent guard** | Rejects off-topic questions with fixed response | `inference.py` / config `OFF_TOPIC_QUESTION_RESPONSE` |
| **Image relevance guard** | Non–rice-leaf images → `OFF_TOPIC_RESPONSE` (heuristic + model signal) | Documented in `APP_ARCHITECTURE_AND_FLOW.md` |
| **Image quality pre-check** | Can reject blurry/dark/etc. before expensive generation | `detect_image_quality_issue` in chat flow |
| **Token budget / compaction** | Limits prompt size / cost / context blow-up | `TOKEN_BUDGET_SOFT_LIMIT`, compaction in inference |

### 4.5 Database and persistence

| Mechanism | Detail |
|-----------|--------|
| **Engine** | **SQLAlchemy 2.x async** + **`asyncpg`** (from typical `postgresql+asyncpg://` URL) | `db.py` |
| **Connection health** | **`pool_pre_ping=True`** — stale connections dropped before use | `create_async_engine` |
| **Session lifecycle** | `get_db` yields session in context manager pattern | `db.py` |
| **ORM alignment** | Table/column naming aligned with **Prisma** schema (`User`, `Session`, `ChatSession`, …) | `models.py` / `frontend/prisma/schema.prisma` |
| **Sensitive columns** | `passwordHash` (never returned in API), `tokenHash`, optional **`imageBase64`** on chat session (large, sensitive) | Prisma + ORM |

### 4.6 Frontend (security-relevant)

| Mechanism | Detail |
|-----------|--------|
| **Authenticated API calls** | Axios **`withCredentials: true`** — sends session cookie to API origin | `frontend/lib/api.ts` |
| **API base URL** | `NEXT_PUBLIC_API_URL` — must match deployed CORS origin | Same file |
| **Route gating** | `/` calls `getMe()` then redirects to `/home` or login | `frontend/app/page.tsx` |

---

## 5. FastAPI / Starlette — defaults and security-relevant behavior

FastAPI builds on **Starlette** and **Pydantic**. Important points for your write-up:

| Topic | Default / typical behavior | Security implication |
|-------|---------------------------|----------------------|
| **Request validation** | Automatic validation from route type hints + Pydantic models | Reduces malformed input; not a substitute for authz |
| **OpenAPI / Swagger UI** | **`/docs`**, **`/redoc`**, **`/openapi.json`** exposed by default | **Information disclosure** in production (endpoints, schemas); disable or protect in prod |
| **Authentication** | **None built-in** | This app implements **cookie + DB session** manually |
| **HTTPS** | **Not terminated by FastAPI** itself | Use **reverse proxy** (nginx, Caddy, cloud LB) for TLS |
| **CORS** | **No CORS** until middleware added | This app explicitly restricts origin |
| **Exception handling** | `HTTPException` returns JSON detail; your app adds **global handler** returning `detail` string | Risk of **verbose errors** to clients — review for prod |
| **Dependency injection** | `Depends()` for DB and user | Clean separation; aids consistent auth checks |

*Official hardening guidance:* see FastAPI / Starlette deployment docs (HTTPS, trusted proxies, limiting docs exposure).

---

## 6. PostgreSQL — defaults and what this application assumes

PostgreSQL itself provides (among others):

| Capability | Relevance |
|------------|-----------|
| **Authentication** | `md5`, `scram-sha-256`, certificates, etc. — configured at server (`pg_hba.conf`) |
| **Authorization** | **Roles** and **GRANT** on databases/schemas/tables |
| **Row-level security (RLS)** | Optional fine-grained policies — **not used** in this app (enforcement is in **application** queries) |
| **Encryption at rest** | Depends on **hosting/OS/disk** (not automatic SQL feature) |
| **Encryption in transit** | **`sslmode`** in connection string or equivalent — **must be configured** for remote DB |
| **Auditing** | `pg_audit` or external tools — **not in repo** |

**This codebase:** `DATABASE_URL` defaults in `config.py` to a **local-style** async URL (credentials in plaintext in env — **standard pattern** but **must be rotated** and kept out of source in real deployments). Prisma schema does not duplicate connection string; backend uses env at runtime.

---

## 7. Suggested *evaluation metrics* for your “Results” section (you supply numbers)

The rubric asks for **tables/graphs** and **appropriate metrics**. Examples you can measure experimentally:

| Metric category | Example metric | How you might measure |
|-----------------|----------------|------------------------|
| **Auth strength** | Password hash algorithm, work factor / rounds | Document PBKDF2 parameters Passlib uses for `pbkdf2_sha256` |
| **Session security** | Token entropy (bits), cookie flags | `token_urlsafe(48)` → 48 bytes url-safe ≈ **256 bits** raw before hash |
| **Access control** | IDOR test pass rate | Manual/automated tests: user A cannot read user B’s `/api/chat-sessions/{id}` |
| **Availability / abuse** | Requests/sec before degradation | Load tool against `/api/chat` with/without auth |
| **Latency** | p50/p95 inference time | Already logged in `main.py` (`Inference completed in …s`) |
| **Confidentiality transport** | TLS on/off | Browser devtools: cookie `Secure`, scheme `https:` |
| **Information disclosure** | Exposed surface | Check `/docs`, `/api/health` in staging |

Fill a table like:

| Control | Before / baseline | After / with control | Evidence |
|---------|--------------------|-----------------------|----------|
| (your row) | | | screenshot, log, test output |

---

## 8. Critical analysis — strengths, weaknesses, gaps

**Strengths**

- Strong **password hashing** (PBKDF2-SHA256) and **high-entropy session tokens** stored as **hashes only**.
- **HTTP-only** session cookies reduce impact of many XSS scenarios (token not readable from JS).
- **CORS** locked to a **single frontend origin** with credentials.
- **Consistent user scoping** in CRUD reduces IDOR risk for fields and chats.
- **Input validation** via Pydantic on auth and field metrics.
- **Application guards** reduce off-topic abuse and some low-quality-input cost.

**Weaknesses / gaps (honest — good for “critical analysis” marks)**

- **No rate limiting** on login or chat (credential stuffing / DoS).
- **`POST /api/upload`** is **unauthenticated** — anyone who can reach the server may consume **GPU/CPU**.
- **`COOKIE_SECURE` default false** — fine for localhost; **required true** behind HTTPS.
- **No CSRF tokens**; **`SameSite=Lax`** helps cross-site POST from other sites in many cases but is **not a full CSRF solution** for all flows — document your threat model.
- **Global exception handler** may return **internal detail** strings to clients — review for production.
- **OpenAPI docs** likely exposed — reconnaissance risk.
- **`/api/health`** exposes **model path and device** — operational info leak.
- **Large `imageBase64` in DB** — storage, backup, and DLP implications.
- **PostgreSQL RLS not used** — defense-in-depth relies on **bug-free** application queries.

**Alternative techniques** (for comparison paragraph): JWT in `Authorization` header (stateless, no server-side session table, but revocation and XSS handling differ); **Argon2id** for passwords; **CAPTCHA** or **WebAuthn** for account abuse; **API gateway rate limits**; **WAF**; **RLS** in Postgres; disable `/docs` in production.

---

## 9. File index (for citations in your paper)

| Concern | Primary files |
|---------|----------------|
| Auth, cookies, routes | `backend/app/main.py` |
| Hashing, tokens | `backend/app/security.py` |
| DB session, pooling | `backend/app/db.py` |
| User/session CRUD | `backend/app/crud.py` |
| ORM models | `backend/app/models.py` |
| Request validation | `backend/app/schemas.py` |
| Inference guards | `backend/app/inference.py`, `backend/app/config.py` |
| Schema / migrations source | `frontend/prisma/schema.prisma` |
| Client credentials mode | `frontend/lib/api.ts` |
| Architecture narrative | `docs/APP_ARCHITECTURE_AND_FLOW.md` |

---

*Document generated as coursework support material. Align all claims with your actual deployment and experiments before submission.*
