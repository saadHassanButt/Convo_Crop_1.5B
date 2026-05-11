"""SQLAlchemy models aligned with Prisma schema."""
from __future__ import annotations

from datetime import datetime
from enum import Enum

from sqlalchemy import Boolean, DateTime, Enum as SAEnum, Float, ForeignKey, Integer, String, Text, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    pass


class MessageRole(str, Enum):
    USER = "user"
    ASSISTANT = "assistant"


class DiseaseLabelEnum(str, Enum):
    BLAST = "blast"
    BLIGHT = "blight"
    BROWNSPOT = "brownspot"
    UNKNOWN = "unknown"


class AreaUnitEnum(str, Enum):
    M2 = "m2"
    KANAL = "kanal"
    MARLA = "marla"
    ACRE = "acre"
    HA = "ha"


class SeverityTierEnum(str, Enum):
    LOW = "low"
    MODERATE = "moderate"
    HIGH = "high"
    CRITICAL = "critical"


class User(Base):
    __tablename__ = "User"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    email: Mapped[str] = mapped_column(String, unique=True, index=True)
    passwordHash: Mapped[str] = mapped_column(String)
    fullName: Mapped[str | None] = mapped_column(String, nullable=True)
    isActive: Mapped[bool] = mapped_column(Boolean, default=True)
    createdAt: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updatedAt: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())


class Session(Base):
    __tablename__ = "Session"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    userId: Mapped[str] = mapped_column(ForeignKey("User.id", ondelete="CASCADE"), index=True)
    tokenHash: Mapped[str] = mapped_column(String, unique=True, index=True)
    expiresAt: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    revokedAt: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    createdAt: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    user: Mapped[User] = relationship()


class Field(Base):
    __tablename__ = "Field"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    userId: Mapped[str] = mapped_column(ForeignKey("User.id", ondelete="CASCADE"), index=True)
    name: Mapped[str] = mapped_column(String)
    locationLabel: Mapped[str | None] = mapped_column(String, nullable=True)
    areaValue: Mapped[float | None] = mapped_column(Float, nullable=True)
    areaUnit: Mapped[AreaUnitEnum | None] = mapped_column(
        SAEnum(
            AreaUnitEnum,
            name="AreaUnit",
            native_enum=True,
            create_type=False,
            values_callable=lambda enum_cls: [item.value for item in enum_cls],
        ),
        nullable=True,
    )
    isArchived: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    createdAt: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updatedAt: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now())


class FieldAssessment(Base):
    __tablename__ = "FieldAssessment"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    fieldId: Mapped[str] = mapped_column(ForeignKey("Field.id", ondelete="CASCADE"), index=True)
    detectedDisease: Mapped[DiseaseLabelEnum | None] = mapped_column(
        SAEnum(
            DiseaseLabelEnum,
            name="DiseaseLabel",
            native_enum=True,
            create_type=False,
            values_callable=lambda enum_cls: [item.value for item in enum_cls],
        ),
        nullable=True,
    )
    averageIncidencePct: Mapped[float] = mapped_column(Float)
    averageSeverityPct: Mapped[float | None] = mapped_column(Float, nullable=True)
    estimatedInfectedArea: Mapped[float] = mapped_column(Float)
    estimatedInfectedAreaUnit: Mapped[AreaUnitEnum] = mapped_column(
        SAEnum(
            AreaUnitEnum,
            name="AreaUnit",
            native_enum=True,
            create_type=False,
            values_callable=lambda enum_cls: [item.value for item in enum_cls],
        )
    )
    totalFieldArea: Mapped[float] = mapped_column(Float)
    fieldSeverityTier: Mapped[SeverityTierEnum | None] = mapped_column(
        SAEnum(
            SeverityTierEnum,
            name="SeverityTier",
            native_enum=True,
            create_type=False,
            values_callable=lambda enum_cls: [item.value for item in enum_cls],
        ),
        nullable=True,
    )
    narrative: Mapped[str] = mapped_column(Text)
    rawMetricsJson: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    rawMetricsStateJson: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    quadratRadiusM: Mapped[float | None] = mapped_column(Float, nullable=True)
    createdAt: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class FieldSample(Base):
    __tablename__ = "FieldSample"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    assessmentId: Mapped[str] = mapped_column(ForeignKey("FieldAssessment.id", ondelete="CASCADE"), index=True)
    quadrantId: Mapped[int | None] = mapped_column(Integer, nullable=True)
    sampleIndex: Mapped[int] = mapped_column(Integer)
    totalPlants: Mapped[int] = mapped_column(Integer)
    infectedPlants: Mapped[int] = mapped_column(Integer)
    ratingCounts: Mapped[dict | None] = mapped_column(JSONB, nullable=True)


class ChatSession(Base):
    __tablename__ = "ChatSession"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    userId: Mapped[str] = mapped_column(ForeignKey("User.id", ondelete="CASCADE"), index=True)
    title: Mapped[str] = mapped_column(String)
    selectedFieldId: Mapped[str | None] = mapped_column(ForeignKey("Field.id", ondelete="SET NULL"), nullable=True, index=True)
    imageBase64: Mapped[str | None] = mapped_column(Text, nullable=True)
    startedAt: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updatedAt: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), index=True)


class ChatMessage(Base):
    __tablename__ = "ChatMessage"

    id: Mapped[str] = mapped_column(String, primary_key=True)
    chatSessionId: Mapped[str] = mapped_column(ForeignKey("ChatSession.id", ondelete="CASCADE"), index=True)
    role: Mapped[MessageRole] = mapped_column(
        SAEnum(
            MessageRole,
            name="MessageRole",
            native_enum=True,
            create_type=False,
            values_callable=lambda enum_cls: [item.value for item in enum_cls],
        )
    )
    content: Mapped[str] = mapped_column(Text)
    diseaseDetected: Mapped[DiseaseLabelEnum | None] = mapped_column(
        SAEnum(
            DiseaseLabelEnum,
            name="DiseaseLabel",
            native_enum=True,
            create_type=False,
            values_callable=lambda enum_cls: [item.value for item in enum_cls],
        ),
        nullable=True,
    )
    contextStatus: Mapped[str | None] = mapped_column(String, nullable=True)
    imageRejected: Mapped[bool] = mapped_column(Boolean, default=False)
    imageQualityIssue: Mapped[str | None] = mapped_column(String, nullable=True)
    fieldSurveyCtaShown: Mapped[bool] = mapped_column(Boolean, default=False)
    createdAt: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), index=True)
