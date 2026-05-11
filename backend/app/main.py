"""FastAPI application for Rice Disease Detection Chatbot."""
import asyncio
import io
import logging
import time
from collections import defaultdict
from typing import List, Optional

from fastapi import Cookie, Depends, FastAPI, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from PIL import Image
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import (
    COOKIE_SECURE,
    FIELD_CHOICE_PROMPT_TEXT,
    FIELD_SURVEY_CTA_TEXT,
    FRONTEND_ORIGIN,
    HOST,
    MODEL_PATH,
    OFF_TOPIC_QUESTION_RESPONSE,
    OFF_TOPIC_RESPONSE,
    PORT,
)
from app.crud import (
    add_chat_message,
    create_field_for_user,
    create_session,
    create_user,
    get_field_for_user,
    get_latest_assessment,
    get_user_by_email,
    get_user_by_session_token,
    list_chat_messages,
    list_chat_sessions,
    list_field_assessments,
    list_fields_with_assessments_for_user,
    list_fields_for_user,
    revoke_session_by_token,
    save_field_assessment,
    upsert_chat_session,
)
from app.db import get_db
from app.db import engine
from app.field_metrics import (
    classify_field_severity_band,
    compute_field_metrics,
    convert_area_to_ha,
    metrics_result_to_state_display,
)
from app.inference import (
    decode_base64_image,
    detect_image_quality_issue,
    generate_answer,
    get_image_quality_issue_label,
    get_image_quality_rejection_response,
    infer_disease,
    maybe_append_sampling_guidance,
    question_triggers_sampling_guidance,
)
from app.model_loader import get_device, load_model
from app.schemas import (
    AuthLoginRequest,
    AuthResponse,
    AuthSignupRequest,
    ChatMessageItem,
    ChatRequest,
    ChatResponse,
    FieldChoiceOption,
    ChatSessionDetailResponse,
    ChatSessionItem,
    FieldAssessmentResponse,
    FieldCreateRequest,
    FieldMetricsCalculateResponse,
    FieldMetricsPersistRequest,
    FieldMetricsState,
    FieldResponse,
    HealthResponse,
    UserResponse,
)
from app.security import SESSION_COOKIE_NAME, verify_password

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Rice Disease Detection API",
    description="FastAPI backend for FastVLM 1.5B rice disease detection chatbot",
    version="3.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[FRONTEND_ORIGIN],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_model_loaded = False
_session_locks: defaultdict[str, asyncio.Lock] = defaultdict(asyncio.Lock)


def _enum_to_value(value):
    return value.value if hasattr(value, "value") else value


def _to_user_response(user) -> UserResponse:
    return UserResponse(
        id=user.id,
        email=user.email,
        full_name=user.fullName,
        created_at=user.createdAt,
    )


def _to_field_response(field) -> FieldResponse:
    return FieldResponse(
        id=field.id,
        name=field.name,
        location_label=field.locationLabel,
        area_value=field.areaValue,
        area_unit=_enum_to_value(field.areaUnit),
        created_at=field.createdAt,
        updated_at=field.updatedAt,
    )


def _build_field_metrics_state(assessment) -> FieldMetricsState:
    state = assessment.rawMetricsStateJson or {}
    if state:
        return FieldMetricsState(**state)
    return FieldMetricsState(
        sampling_guidance_offered=False,
        last_avg_incidence_pct=assessment.averageIncidencePct,
        last_avg_severity_pct=assessment.averageSeverityPct,
        last_estimated_infected_area_display=f"{assessment.estimatedInfectedArea:.2f} {_enum_to_value(assessment.estimatedInfectedAreaUnit)}",
        last_estimated_infected_area_ha=None,
        last_field_area_ha=None,
        field_severity_tier=_enum_to_value(assessment.fieldSeverityTier),
        last_detected_disease=(
            _enum_to_value(assessment.detectedDisease)
            if _enum_to_value(assessment.detectedDisease) in ("blast", "blight", "brownspot")
            else None
        ),
    )


def _fms_for_multi_unselected(request_state: Optional[FieldMetricsState]) -> FieldMetricsState:
    """Preserve sampling_guidance_offered without injecting field-scale metrics when multiple assessed fields exist."""
    if not request_state:
        return FieldMetricsState()
    return FieldMetricsState(sampling_guidance_offered=bool(request_state.sampling_guidance_offered))


async def require_user(
    db: AsyncSession = Depends(get_db),
    session_token: Optional[str] = Cookie(default=None, alias=SESSION_COOKIE_NAME),
):
    if not session_token:
        raise HTTPException(status_code=401, detail="Authentication required")
    user = await get_user_by_session_token(db, session_token)
    if not user:
        raise HTTPException(status_code=401, detail="Invalid or expired session")
    return user


def _set_session_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        httponly=True,
        secure=COOKIE_SECURE,
        samesite="lax",
        max_age=14 * 24 * 3600,
        path="/",
    )


def _clear_session_cookie(response: Response) -> None:
    response.delete_cookie(SESSION_COOKIE_NAME, path="/")


@app.on_event("startup")
async def startup_event():
    global _model_loaded
    logger.info("Starting up application...")
    try:
        start_time = time.time()
        load_model()
        load_time = time.time() - start_time
        _model_loaded = True
        device = get_device()
        logger.info(f"Model loaded successfully in {load_time:.2f} seconds")
        logger.info(f"Device: {device}")
        logger.info(f"Model path: {MODEL_PATH}")
    except Exception as e:
        logger.error(f"Failed to load model: {e}", exc_info=True)
        _model_loaded = False
        raise
    # Keep schema compatible when running without migration tool.
    async with engine.begin() as conn:
        await conn.execute(text('ALTER TABLE "ChatSession" ADD COLUMN IF NOT EXISTS "imageBase64" TEXT'))


@app.get("/", tags=["Root"])
async def root():
    return {
        "message": "Rice Disease Detection API",
        "status": "running",
        "version": "3.0.0",
        "docs": "/docs",
    }


@app.post("/api/auth/signup", response_model=AuthResponse, tags=["Auth"])
async def signup(payload: AuthSignupRequest, response: Response, db: AsyncSession = Depends(get_db)):
    if await get_user_by_email(db, payload.email):
        raise HTTPException(status_code=409, detail="Email already registered")
    user = await create_user(db, payload)
    _, token = await create_session(db, user.id)
    await db.commit()
    _set_session_cookie(response, token)
    return AuthResponse(user=_to_user_response(user))


@app.post("/api/auth/login", response_model=AuthResponse, tags=["Auth"])
async def login(payload: AuthLoginRequest, response: Response, db: AsyncSession = Depends(get_db)):
    user = await get_user_by_email(db, payload.email)
    if not user or not verify_password(payload.password, user.passwordHash):
        raise HTTPException(status_code=401, detail="Invalid credentials")
    _, token = await create_session(db, user.id)
    await db.commit()
    _set_session_cookie(response, token)
    return AuthResponse(user=_to_user_response(user))


@app.post("/api/auth/logout", tags=["Auth"])
async def logout(
    response: Response,
    db: AsyncSession = Depends(get_db),
    session_token: Optional[str] = Cookie(default=None, alias=SESSION_COOKIE_NAME),
):
    if session_token:
        await revoke_session_by_token(db, session_token)
        await db.commit()
    _clear_session_cookie(response)
    return {"ok": True}


@app.get("/api/auth/me", response_model=AuthResponse, tags=["Auth"])
async def me(user=Depends(require_user)):
    return AuthResponse(user=_to_user_response(user))


@app.get("/api/fields", response_model=list[FieldResponse], tags=["Fields"])
async def list_fields(user=Depends(require_user), db: AsyncSession = Depends(get_db)):
    fields = await list_fields_for_user(db, user.id)
    return [_to_field_response(f) for f in fields]


@app.post("/api/fields", response_model=FieldResponse, tags=["Fields"])
async def create_field(payload: FieldCreateRequest, user=Depends(require_user), db: AsyncSession = Depends(get_db)):
    field = await create_field_for_user(db, user.id, payload)
    await db.commit()
    return _to_field_response(field)


@app.get("/api/fields/{field_id}/assessments", response_model=list[FieldAssessmentResponse], tags=["Fields"])
async def field_assessments(field_id: str, user=Depends(require_user), db: AsyncSession = Depends(get_db)):
    field = await get_field_for_user(db, user.id, field_id)
    if not field:
        raise HTTPException(status_code=404, detail="Field not found")
    assessments = await list_field_assessments(db, field_id)
    return [
        FieldAssessmentResponse(
            id=a.id,
            field_id=a.fieldId,
            detected_disease=_enum_to_value(a.detectedDisease),
            average_incidence_pct=a.averageIncidencePct,
            average_severity_pct=a.averageSeverityPct,
            estimated_infected_area=a.estimatedInfectedArea,
            estimated_infected_area_unit=_enum_to_value(a.estimatedInfectedAreaUnit),
            total_field_area=a.totalFieldArea,
            field_severity_tier=_enum_to_value(a.fieldSeverityTier),
            narrative=a.narrative,
            raw_metrics_json=a.rawMetricsJson,
            raw_metrics_state_json=a.rawMetricsStateJson,
            quadrat_radius_m=a.quadratRadiusM,
            created_at=a.createdAt,
        )
        for a in assessments
    ]


@app.post("/api/field-metrics/calculate", response_model=FieldMetricsCalculateResponse, tags=["Field metrics"])
async def calculate_field_metrics_endpoint(
    report: FieldMetricsPersistRequest,
    user=Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    field = await get_field_for_user(db, user.id, report.field_id)
    if not field:
        raise HTTPException(status_code=404, detail="Field not found")
    try:
        result = compute_field_metrics(report)
        prev = FieldMetricsState()
        infected_area_ha = convert_area_to_ha(result.estimated_infected_area, result.estimated_infected_area_unit)
        total_area_ha = convert_area_to_ha(result.total_field_area, result.estimated_infected_area_unit)

        severity_idx = round(
            result.average_severity_pct if result.average_severity_pct is not None else result.average_incidence_pct,
            1,
        )
        disease_label = getattr(report, "detected_disease", None) or "blast"
        new_state = FieldMetricsState(
            sampling_guidance_offered=prev.sampling_guidance_offered,
            last_avg_incidence_pct=result.average_incidence_pct,
            last_num_samples=result.num_samples,
            last_estimated_infected_area_display=metrics_result_to_state_display(result),
            last_avg_severity_pct=severity_idx,
            last_estimated_infected_area_ha=round(infected_area_ha, 4),
            last_field_area_ha=round(total_area_ha, 4),
            field_severity_tier=classify_field_severity_band(
                incidence_pct=result.average_incidence_pct,
                severity_idx=severity_idx,
                disease=disease_label,
            ),
        )
        await save_field_assessment(db, report.field_id, report, result, new_state)
        await db.commit()
        return FieldMetricsCalculateResponse(field_metrics=result, field_metrics_state=new_state)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/chat-sessions", response_model=list[ChatSessionItem], tags=["Chat"])
async def get_chat_sessions(user=Depends(require_user), db: AsyncSession = Depends(get_db)):
    sessions = await list_chat_sessions(db, user.id)
    return [
        ChatSessionItem(
            id=s.id,
            title=s.title,
            selected_field_id=s.selectedFieldId,
            image_base64=s.imageBase64,
            started_at=s.startedAt,
            updated_at=s.updatedAt,
        )
        for s in sessions
    ]


@app.get("/api/chat-sessions/{chat_session_id}", response_model=ChatSessionDetailResponse, tags=["Chat"])
async def get_chat_session(chat_session_id: str, user=Depends(require_user), db: AsyncSession = Depends(get_db)):
    sessions = await list_chat_sessions(db, user.id)
    session = next((s for s in sessions if s.id == chat_session_id), None)
    if not session:
        raise HTTPException(status_code=404, detail="Chat session not found")
    msgs = await list_chat_messages(db, chat_session_id, user.id)
    return ChatSessionDetailResponse(
        session=ChatSessionItem(
            id=session.id,
            title=session.title,
            selected_field_id=session.selectedFieldId,
            image_base64=session.imageBase64,
            started_at=session.startedAt,
            updated_at=session.updatedAt,
        ),
        messages=[
            ChatMessageItem(
                id=m.id,
                role=m.role.value if hasattr(m.role, "value") else m.role,
                content=m.content,
                disease_detected=(
                    m.diseaseDetected.value if hasattr(m.diseaseDetected, "value") else m.diseaseDetected
                ),
                context_status=m.contextStatus,
                image_rejected=m.imageRejected,
                image_quality_issue=m.imageQualityIssue,
                field_survey_cta_shown=m.fieldSurveyCtaShown,
                created_at=m.createdAt,
            )
            for m in msgs
        ],
    )


@app.get("/api/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    device = get_device()
    return HealthResponse(
        status="healthy" if _model_loaded else "unhealthy",
        model_loaded=_model_loaded,
        device=str(device),
        model_path=MODEL_PATH,
    )


@app.post("/api/chat", response_model=ChatResponse, tags=["Chat"])
async def chat(
    request: ChatRequest,
    http_request: Request,
    user=Depends(require_user),
    db: AsyncSession = Depends(get_db),
):
    if not _model_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded. Please check server logs.")

    chat_session_id = request.chat_session_id or (http_request.headers.get("x-chat-session-id") or "").strip()
    if not chat_session_id:
        raise HTTPException(status_code=400, detail="chat_session_id is required")
    session_lock = _session_locks[chat_session_id]
    async with session_lock:
        try:
            start_time = time.time()
            conversation_history = None
            detected_disease = None

            fields_with_assessments = await list_fields_with_assessments_for_user(db, user.id)

            effective_selected_field_id = request.selected_field_id
            if not effective_selected_field_id and len(fields_with_assessments) == 1:
                effective_selected_field_id = fields_with_assessments[0][0]

            field_state_from_db = None
            if effective_selected_field_id:
                field = await get_field_for_user(db, user.id, effective_selected_field_id)
                if not field:
                    raise HTTPException(status_code=404, detail="Selected field not found")
                latest = await get_latest_assessment(db, effective_selected_field_id)
                if latest:
                    field_state_from_db = _build_field_metrics_state(latest)

            multi_no_explicit_selection = len(fields_with_assessments) > 1 and not request.selected_field_id
            if multi_no_explicit_selection:
                fms = _fms_for_multi_unselected(request.field_metrics_state)
            else:
                fms = field_state_from_db or request.field_metrics_state

            if request.conversation_history:
                history_tuples = []
                history = request.conversation_history
                i = 0
                while i < len(history):
                    if history[i].role == "user":
                        if i + 1 < len(history) and history[i + 1].role == "assistant":
                            history_tuples.append((history[i].content, history[i + 1].content))
                            if detected_disease is None:
                                detected_disease = infer_disease(history[i + 1].content)
                            i += 2
                        else:
                            i += 1
                    else:
                        i += 1
                conversation_history = history_tuples if history_tuples else None

            image = decode_base64_image(request.image)
            quality_issue = detect_image_quality_issue(image)
            title = (
                request.question.strip()[:60]
                if not request.conversation_history
                else (request.conversation_history[0].content[:60] if request.conversation_history else "New Chat")
            )

            await upsert_chat_session(
                db,
                user.id,
                chat_session_id,
                title=title or "New Chat",
                selected_field_id=effective_selected_field_id,
                image_base64=request.image,
            )
            await add_chat_message(db, chat_session_id, role="user", content=request.question.strip())

            if quality_issue is not None:
                ai_text = get_image_quality_rejection_response()
                await add_chat_message(
                    db,
                    chat_session_id,
                    role="assistant",
                    content=ai_text,
                    context_status="ok",
                    image_rejected=True,
                    image_quality_issue=get_image_quality_issue_label(quality_issue),
                )
                await db.commit()
                return ChatResponse(
                    response=ai_text,
                    disease_detected=None,
                    context_status="ok",
                    image_rejected=True,
                    image_quality_issue=get_image_quality_issue_label(quality_issue),
                    field_metrics=None,
                    field_metrics_state=fms,
                    sampling_guidance_appended=False,
                    field_survey_cta=False,
                    field_survey_cta_text=None,
                    chat_session_id=chat_session_id,
                    selected_field_id=effective_selected_field_id,
                    field_choice_prompt=False,
                    field_choice_options=None,
                    field_choice_prompt_text=None,
                )

            if fms and detected_disease and detected_disease in ("blast", "blight", "brownspot"):
                if fms.last_detected_disease is None:
                    fms = fms.model_copy(update={"last_detected_disease": detected_disease})

            response, context_status = generate_answer(
                image=image,
                question=request.question,
                conversation_history=conversation_history,
                max_new_tokens=request.max_new_tokens,
                detected_disease=detected_disease,
                field_metrics_state=fms,
            )
            response, guidance_appended, metrics_state_out, field_survey_cta = maybe_append_sampling_guidance(
                request.question,
                response,
                fms,
            )

            field_choice_prompt = False
            field_choice_options_list: Optional[List[FieldChoiceOption]] = None
            if (
                len(fields_with_assessments) > 1
                and not request.selected_field_id
                and question_triggers_sampling_guidance(request.question)
                and (metrics_state_out or FieldMetricsState()).last_avg_incidence_pct is None
            ):
                field_choice_prompt = True
                field_choice_options_list = [
                    FieldChoiceOption(id=fid, name=fname) for fid, fname in fields_with_assessments
                ]
                field_survey_cta = False

            disease_detected = infer_disease(response)
            if metrics_state_out and disease_detected in ("blast", "blight", "brownspot"):
                metrics_state_out = metrics_state_out.model_copy(update={"last_detected_disease": disease_detected})

            image_rejected = response == OFF_TOPIC_RESPONSE
            if response in (OFF_TOPIC_RESPONSE, OFF_TOPIC_QUESTION_RESPONSE):
                disease_detected = "unknown"
            await add_chat_message(
                db,
                chat_session_id,
                role="assistant",
                content=response,
                disease_detected=disease_detected if disease_detected != "unknown" else None,
                context_status=context_status,
                image_rejected=image_rejected,
                field_survey_cta_shown=field_survey_cta,
            )
            await db.commit()

            inference_time = time.time() - start_time
            logger.info(
                "Inference completed in %.2fs | disease=%s | context=%s | image_rejected=%s | field_survey_cta=%s | field_choice=%s",
                inference_time,
                disease_detected,
                context_status,
                image_rejected,
                field_survey_cta,
                field_choice_prompt,
            )
            return ChatResponse(
                response=response,
                disease_detected=disease_detected if disease_detected != "unknown" else None,
                context_status=context_status,
                image_rejected=image_rejected,
                image_quality_issue=None,
                field_metrics=None,
                field_metrics_state=metrics_state_out,
                sampling_guidance_appended=guidance_appended,
                field_survey_cta=field_survey_cta,
                field_survey_cta_text=FIELD_SURVEY_CTA_TEXT if field_survey_cta else None,
                chat_session_id=chat_session_id,
                selected_field_id=effective_selected_field_id,
                field_choice_prompt=field_choice_prompt,
                field_choice_options=field_choice_options_list,
                field_choice_prompt_text=FIELD_CHOICE_PROMPT_TEXT if field_choice_prompt else None,
            )
        except HTTPException:
            await db.rollback()
            raise
        except ValueError as e:
            await db.rollback()
            raise HTTPException(status_code=400, detail=str(e))
        except Exception as e:
            await db.rollback()
            logger.error(f"Error in chat endpoint: {e}", exc_info=True)
            raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@app.post("/api/upload", response_model=ChatResponse, tags=["Chat"])
async def chat_with_upload(
    file: UploadFile = File(...),
    question: str = Form(default="What disease does this rice leaf have?"),
    max_new_tokens: Optional[int] = Form(default=None),
):
    if not _model_loaded:
        raise HTTPException(status_code=503, detail="Model not loaded. Please check server logs.")
    try:
        image_data = await file.read()
        image = Image.open(io.BytesIO(image_data)).convert("RGB")
        quality_issue = detect_image_quality_issue(image)
        if quality_issue is not None:
            return ChatResponse(
                response=get_image_quality_rejection_response(),
                disease_detected=None,
                context_status="ok",
                image_rejected=True,
                image_quality_issue=get_image_quality_issue_label(quality_issue),
            )
        response, context_status = generate_answer(
            image=image,
            question=question,
            conversation_history=None,
            max_new_tokens=max_new_tokens,
        )
        disease_detected = infer_disease(response)
        image_rejected = response == OFF_TOPIC_RESPONSE
        if response in (OFF_TOPIC_RESPONSE, OFF_TOPIC_QUESTION_RESPONSE):
            disease_detected = "unknown"
        return ChatResponse(
            response=response,
            disease_detected=disease_detected if disease_detected != "unknown" else None,
            context_status=context_status,
            image_rejected=image_rejected,
            image_quality_issue=None,
        )
    except Exception as e:
        logger.error(f"Error in upload endpoint: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    logger.error(f"Unhandled exception: {exc}", exc_info=True)
    return JSONResponse(status_code=500, content={"error": "Internal server error", "detail": str(exc)})


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host=HOST, port=PORT)