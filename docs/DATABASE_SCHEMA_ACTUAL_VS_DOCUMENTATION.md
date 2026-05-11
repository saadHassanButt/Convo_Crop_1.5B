# Database schema: implementation vs documentation draft

This note aligns thesis or external documentation with the **implemented** schema in this repository. Sources of truth:

- `frontend/prisma/schema.prisma`
- `backend/app/models.py` (SQLAlchemy mirrors Prisma)

**Platform:** PostgreSQL (not MySQL). **Primary keys:** string IDs (`cuid()`), not `INTEGER AUTO_INCREMENT`. **Table names in the database** follow Prisma model names (`User`, `Field`, `FieldAssessment`, …).

---

## 1. Summary of mismatches

| Topic | Documentation draft (screenshots) | Actual implementation |
|--------|-----------------------------------|------------------------|
| RDBMS / PK style | MySQL-style `INTEGER PRIMARY KEY AUTO_INCREMENT` | PostgreSQL; PK is `String` (cuid) |
| User name | `first_name`, `last_name` | Single optional field `fullName` |
| Users table name | `users` | `User` |
| Session / auth tokens | Not described | **`Session`** stores refresh/session tokens (`tokenHash`, `expiresAt`, `revokedAt`) |
| Field / farm profile | `field_profiles` with `district`, `field_area_hectares` | **`Field`**: `name`, `locationLabel`, `areaValue` + **`areaUnit`** enum (`m2`, `kanal`, `marla`, `acre`, `ha`); `isArchived` |
| Field severity storage | `field_severities` with per–disease-class rows (`disease`, `total_samples`, `infected_samples`, …) | **`FieldAssessment`** is one row per assessment run (aggregate metrics + optional `detectedDisease`); **`FieldSample`** holds per-quadrat `totalPlants` / `infectedPlants` |
| Chat sessions | `chat_sessions` with `image_submitted` LONGBLOB, `image_filename`, `disease_detected` | **`ChatSession`**: `imageBase64` (text), **`title`**, `selectedFieldId`, `startedAt`, `updatedAt`; **no** separate filename column; **no** session-level `disease_detected` |
| Chat messages | `messages` with `turn_number`, `timestamp` | **`ChatMessage`**: **no** `turn_number` (order by `createdAt`); `createdAt`; extra metadata (`diseaseDetected`, `contextStatus`, `imageRejected`, …) |

Use the sections below for **correct** wording in documentation.

---

## 2. User account (`User`)

**Table:** `User`

| Column | Type (conceptual) | Notes |
|--------|-------------------|--------|
| `id` | String (PK) | cuid |
| `email` | String | Unique |
| `passwordHash` | String | Hashed password |
| `fullName` | String, nullable | Single field (not split first/last in DB) |
| `isActive` | Boolean | Default true |
| `createdAt` | Timestamp | |
| `updatedAt` | Timestamp | |

**Relationships:** `sessions`, `fields`, `chatSessions`.

---

## 3. Login sessions (`Session`)

**Table:** `Session` — **not** shown in the draft docs; required for cookie/token auth.

| Column | Notes |
|--------|--------|
| `id` | PK (cuid) |
| `userId` | FK → `User.id` |
| `tokenHash` | Unique |
| `expiresAt`, `revokedAt` | |
| `createdAt` | |

---

## 4. Field profiles (`Field`)

**Table:** `Field` (not `field_profiles`).

| Column | Notes |
|--------|--------|
| `id` | PK (cuid) |
| `userId` | FK → `User.id` |
| `name` | Field name |
| `locationLabel` | Optional free-text location (not a dedicated `district` column unless you map it semantically) |
| `areaValue` | Optional float |
| `areaUnit` | Enum: `m2`, `kanal`, `marla`, `acre`, `ha` |
| `isArchived` | Boolean |
| `createdAt`, `updatedAt` | |

---

## 5. Field severity / metrics (`FieldAssessment` + `FieldSample`)

The draft describes a table `field_severities` with **one row per disease** and columns such as `total_samples`, `infected_samples`, `incidence_pct`, `severity_index`, `severity_tier`, `infected_area_hectares`.

**Implemented model:**

### `FieldAssessment` (one row per severity calculation run for a field)

| Column | Notes |
|--------|--------|
| `id` | PK (cuid) |
| `fieldId` | FK → `Field.id` |
| `detectedDisease` | Enum: `blast`, `blight`, `brownspot`, `unknown` (optional) |
| `averageIncidencePct` | Float |
| `averageSeverityPct` | Float, optional |
| `estimatedInfectedArea` | Float |
| `estimatedInfectedAreaUnit` | `AreaUnit` enum |
| `totalFieldArea` | Float |
| `fieldSeverityTier` | Enum: `low`, `moderate`, `high`, `critical` (optional) |
| `narrative` | Text |
| `rawMetricsJson`, `rawMetricsStateJson` | JSON (optional; extra computed state) |
| `quadratRadiusM` | Float, optional |
| `createdAt` | |

### `FieldSample` (per quadrat / sample row linked to an assessment)

| Column | Notes |
|--------|--------|
| `id` | PK |
| `assessmentId` | FK → `FieldAssessment.id` |
| `quadrantId`, `sampleIndex` | |
| `totalPlants`, `infectedPlants` | Integers |
| `ratingCounts` | JSON, optional |

**Documentation tip:** Describe disease-aware severity as **aggregates + optional disease label** on `FieldAssessment`, with **sample-level counts** in `FieldSample`, rather than a normalized `field_severities` row-per-disease table.

---

## 6. Chat (`ChatSession` + `ChatMessage`)

### `ChatSession`

| Column | Notes |
|--------|--------|
| `id` | PK (cuid) |
| `userId` | FK → `User.id` |
| `title` | Required string |
| `selectedFieldId` | Optional FK → `Field.id` |
| `imageBase64` | Optional text (image inline), **not** LONGBLOB + filename split |
| `startedAt`, `updatedAt` | |

**Not in schema:** `image_filename`, session-level `disease_detected`.

### `ChatMessage`

| Column | Notes |
|--------|--------|
| `id` | PK |
| `chatSessionId` | FK → `ChatSession.id` |
| `role` | `user` \| `assistant` |
| `content` | Text |
| `diseaseDetected` | Optional enum (`DiseaseLabel`) |
| `contextStatus` | Optional string |
| `imageRejected` | Boolean |
| `imageQualityIssue` | Optional string |
| `fieldSurveyCtaShown` | Boolean |
| `createdAt` | |

**Not in schema:** `turn_number` — use message order by `createdAt` for turn order.

---

## 7. Application logic (field severity in UI) vs schema

The draft describes a conceptual `field_severity` “count” (NULL / 1 / >1) for dropdown vs modal behaviour. In code, severity is derived from **whether the user has fields with assessments** (e.g. latest `FieldAssessment` per `Field`), not from a column literally named `field_severity`. When documenting behaviour, refer to **number of field profiles with assessments** / **selected field on `ChatSession`**, aligned with `Field`, `FieldAssessment`, and `ChatSession.selectedFieldId`.

---

## 8. Suggested one-line disclaimer for the thesis

*“The production database uses PostgreSQL with Prisma/SQLAlchemy models (`User`, `Session`, `Field`, `FieldAssessment`, `FieldSample`, `ChatSession`, `ChatMessage`). Primary keys are string identifiers (cuid). Field-area and severity data structures differ slightly from a normalized per-disease `field_severities` table: severity outcomes are stored as `FieldAssessment` rows with linked `FieldSample` quadrat data and optional JSON metrics.”*

---

*Generated from repository schema as of the date this file was added. If models change, update `schema.prisma` / `models.py` first, then this file.*
