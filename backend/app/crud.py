"""Data access helpers for auth, chats, and fields."""
from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

from sqlalchemy import Select, desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import (
    AreaUnitEnum,
    ChatMessage,
    ChatSession,
    DiseaseLabelEnum,
    Field,
    FieldAssessment,
    FieldSample,
    MessageRole,
    SeverityTierEnum,
    Session,
    User,
)
from app.schemas import (
    AuthSignupRequest,
    FieldCreateRequest,
    FieldMetricsResult,
    FieldMetricsState,
    FieldSamplingReport,
)
from app.security import hash_password, hash_session_token, new_session_token, session_expiry


async def get_user_by_email(db: AsyncSession, email: str) -> User | None:
    stmt: Select[tuple[User]] = select(User).where(User.email == email.lower())
    return (await db.execute(stmt)).scalar_one_or_none()


async def create_user(db: AsyncSession, payload: AuthSignupRequest) -> User:
    now = datetime.now(timezone.utc)
    user = User(
        id=str(uuid4()),
        email=payload.email.lower(),
        passwordHash=hash_password(payload.password),
        fullName=payload.full_name,
        createdAt=now,
        updatedAt=now,
    )
    db.add(user)
    await db.flush()
    return user


async def create_session(db: AsyncSession, user_id: str) -> tuple[Session, str]:
    token = new_session_token()
    now = datetime.now(timezone.utc)
    session = Session(
        id=str(uuid4()),
        userId=user_id,
        tokenHash=hash_session_token(token),
        expiresAt=session_expiry(),
        createdAt=now,
    )
    db.add(session)
    await db.flush()
    return session, token


async def revoke_session_by_token(db: AsyncSession, token: str) -> None:
    hashed = hash_session_token(token)
    stmt = select(Session).where(Session.tokenHash == hashed, Session.revokedAt.is_(None))
    row = (await db.execute(stmt)).scalar_one_or_none()
    if row:
        row.revokedAt = datetime.now(timezone.utc)
        await db.flush()


async def get_user_by_session_token(db: AsyncSession, token: str) -> User | None:
    hashed = hash_session_token(token)
    now = datetime.now(timezone.utc)
    stmt = (
        select(User)
        .join(Session, Session.userId == User.id)
        .where(
            Session.tokenHash == hashed,
            Session.revokedAt.is_(None),
            Session.expiresAt > now,
            User.isActive.is_(True),
        )
    )
    return (await db.execute(stmt)).scalar_one_or_none()


async def list_fields_for_user(db: AsyncSession, user_id: str) -> list[Field]:
    stmt = select(Field).where(Field.userId == user_id, Field.isArchived.is_(False)).order_by(desc(Field.updatedAt))
    return list((await db.execute(stmt)).scalars().all())


async def create_field_for_user(db: AsyncSession, user_id: str, payload: FieldCreateRequest) -> Field:
    now = datetime.now(timezone.utc)
    area_unit_enum = AreaUnitEnum(payload.area_unit) if payload.area_unit is not None else None
    field = Field(
        id=str(uuid4()),
        userId=user_id,
        name=payload.name.strip(),
        locationLabel=payload.location_label,
        areaValue=payload.area_value,
        areaUnit=area_unit_enum,
        createdAt=now,
        updatedAt=now,
    )
    db.add(field)
    await db.flush()
    return field


async def get_field_for_user(db: AsyncSession, user_id: str, field_id: str) -> Field | None:
    stmt = select(Field).where(Field.id == field_id, Field.userId == user_id, Field.isArchived.is_(False))
    return (await db.execute(stmt)).scalar_one_or_none()


async def save_field_assessment(
    db: AsyncSession,
    field_id: str,
    report: FieldSamplingReport,
    result: FieldMetricsResult,
    state: FieldMetricsState,
) -> FieldAssessment:
    now = datetime.now(timezone.utc)
    detected_disease_enum = DiseaseLabelEnum(report.detected_disease) if report.detected_disease else None
    infected_area_unit_enum = AreaUnitEnum(result.estimated_infected_area_unit)
    severity_tier_enum = SeverityTierEnum(state.field_severity_tier) if state.field_severity_tier else None
    assessment = FieldAssessment(
        id=str(uuid4()),
        fieldId=field_id,
        detectedDisease=detected_disease_enum,
        averageIncidencePct=result.average_incidence_pct,
        averageSeverityPct=result.average_severity_pct,
        estimatedInfectedArea=result.estimated_infected_area,
        estimatedInfectedAreaUnit=infected_area_unit_enum,
        totalFieldArea=result.total_field_area,
        fieldSeverityTier=severity_tier_enum,
        narrative=result.narrative,
        rawMetricsJson=result.model_dump(),
        rawMetricsStateJson=state.model_dump(),
        quadratRadiusM=report.quadrat_radius_m,
        createdAt=now,
    )
    db.add(assessment)
    await db.flush()

    for idx, sample in enumerate(report.samples, start=1):
        db.add(
            FieldSample(
                id=str(uuid4()),
                assessmentId=assessment.id,
                quadrantId=sample.quadrant_id,
                sampleIndex=idx,
                totalPlants=sample.total_plants,
                infectedPlants=sample.infected_plants,
                ratingCounts=[rc.model_dump() for rc in sample.rating_counts] if sample.rating_counts else None,
            )
        )
    await db.flush()
    return assessment


async def list_field_assessments(db: AsyncSession, field_id: str) -> list[FieldAssessment]:
    stmt = select(FieldAssessment).where(FieldAssessment.fieldId == field_id).order_by(desc(FieldAssessment.createdAt))
    return list((await db.execute(stmt)).scalars().all())


async def get_latest_assessment(db: AsyncSession, field_id: str) -> FieldAssessment | None:
    stmt = (
        select(FieldAssessment)
        .where(FieldAssessment.fieldId == field_id)
        .order_by(desc(FieldAssessment.createdAt))
        .limit(1)
    )
    return (await db.execute(stmt)).scalar_one_or_none()


async def list_fields_with_assessments_for_user(db: AsyncSession, user_id: str) -> list[tuple[str, str]]:
    """Return (field_id, field_name) for non-archived fields that have at least one assessment, sorted by name."""
    assessed_ids = select(FieldAssessment.fieldId).distinct()
    stmt = (
        select(Field.id, Field.name)
        .where(
            Field.userId == user_id,
            Field.isArchived.is_(False),
            Field.id.in_(assessed_ids),
        )
        .order_by(Field.name.asc())
    )
    rows = (await db.execute(stmt)).all()
    return [(str(r[0]), str(r[1])) for r in rows]


async def upsert_chat_session(
    db: AsyncSession,
    user_id: str,
    chat_session_id: str,
    title: str,
    selected_field_id: str | None,
    image_base64: str | None = None,
) -> ChatSession:
    now = datetime.now(timezone.utc)
    stmt = select(ChatSession).where(ChatSession.id == chat_session_id, ChatSession.userId == user_id)
    row = (await db.execute(stmt)).scalar_one_or_none()
    if row is None:
        row = ChatSession(
            id=chat_session_id,
            userId=user_id,
            title=title,
            selectedFieldId=selected_field_id,
            imageBase64=image_base64,
            startedAt=now,
            updatedAt=now,
        )
        db.add(row)
    else:
        row.title = title
        row.selectedFieldId = selected_field_id
        if image_base64 is not None:
            row.imageBase64 = image_base64
        row.updatedAt = now
    await db.flush()
    return row


async def add_chat_message(
    db: AsyncSession,
    chat_session_id: str,
    role: str,
    content: str,
    disease_detected: str | None = None,
    context_status: str | None = None,
    image_rejected: bool = False,
    image_quality_issue: str | None = None,
    field_survey_cta_shown: bool = False,
) -> ChatMessage:
    role_enum = MessageRole(role)
    disease_enum = DiseaseLabelEnum(disease_detected) if disease_detected is not None else None
    msg = ChatMessage(
        id=str(uuid4()),
        chatSessionId=chat_session_id,
        role=role_enum,
        content=content,
        diseaseDetected=disease_enum,
        contextStatus=context_status,
        imageRejected=image_rejected,
        imageQualityIssue=image_quality_issue,
        fieldSurveyCtaShown=field_survey_cta_shown,
    )
    db.add(msg)
    await db.flush()
    return msg


async def list_chat_sessions(db: AsyncSession, user_id: str) -> list[ChatSession]:
    stmt = select(ChatSession).where(ChatSession.userId == user_id).order_by(desc(ChatSession.updatedAt))
    return list((await db.execute(stmt)).scalars().all())


async def list_chat_messages(db: AsyncSession, chat_session_id: str, user_id: str) -> list[ChatMessage]:
    stmt = (
        select(ChatMessage)
        .join(ChatSession, ChatSession.id == ChatMessage.chatSessionId)
        .where(ChatSession.id == chat_session_id, ChatSession.userId == user_id)
        .order_by(ChatMessage.createdAt)
    )
    return list((await db.execute(stmt)).scalars().all())
