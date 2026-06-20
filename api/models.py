"""SQLAlchemy models — cloud master copies of the edge data (plan §10)."""

from __future__ import annotations

import time

from sqlalchemy import Boolean, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from .db import Base


class Customer(Base):
    __tablename__ = "customers"
    global_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    name: Mapped[str | None] = mapped_column(String(255), nullable=True)
    phone_hash: Mapped[str | None] = mapped_column(String(64), nullable=True)
    first_seen: Mapped[float] = mapped_column(Float, default=time.time)
    last_seen: Mapped[float] = mapped_column(Float, default=time.time)
    visit_count: Mapped[int] = mapped_column(Integer, default=0)
    avg_visit_gap_days: Mapped[float | None] = mapped_column(Float, nullable=True)
    preferred_zones: Mapped[str] = mapped_column(Text, default="{}")
    is_regular: Mapped[bool] = mapped_column(Boolean, default=False)
    churn_alert_sent: Mapped[bool] = mapped_column(Boolean, default=False)
    anonymized: Mapped[bool] = mapped_column(Boolean, default=False)


class VisitSession(Base):
    __tablename__ = "visit_sessions"
    session_id: Mapped[str] = mapped_column(String(36), primary_key=True)
    global_id: Mapped[str] = mapped_column(String(36), index=True)
    entry_time: Mapped[float] = mapped_column(Float)
    exit_time: Mapped[float | None] = mapped_column(Float, nullable=True)
    zones_visited: Mapped[str] = mapped_column(Text, default="[]")
    reached_billing: Mapped[bool] = mapped_column(Boolean, default=False)
    session_value: Mapped[float | None] = mapped_column(Float, nullable=True)


class ZoneAnalytics(Base):
    __tablename__ = "zone_analytics"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    zone_name: Mapped[str] = mapped_column(String(100), index=True)
    bucket_start: Mapped[float] = mapped_column(Float, index=True)
    visitor_count: Mapped[int] = mapped_column(Integer, default=0)
    unique_visitors: Mapped[int] = mapped_column(Integer, default=0)
    avg_dwell_secs: Mapped[float] = mapped_column(Float, default=0.0)


class CustomerNote(Base):
    __tablename__ = "customer_notes"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    global_id: Mapped[str] = mapped_column(String(36), index=True)
    worker_id: Mapped[str] = mapped_column(String(36))
    note_text: Mapped[str] = mapped_column(Text)
    note_type: Mapped[str] = mapped_column(String(50), default="general")
    created_at: Mapped[float] = mapped_column(Float, default=time.time)


class AlertLog(Base):
    __tablename__ = "alerts_log"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    alert_type: Mapped[str] = mapped_column(String(50))
    message: Mapped[str] = mapped_column(Text)
    priority: Mapped[str] = mapped_column(String(10), default="MEDIUM")
    customer_global_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    suggested_action: Mapped[str] = mapped_column(Text, default="")
    ts: Mapped[float] = mapped_column(Float, default=time.time, index=True)
    acknowledged_by: Mapped[str | None] = mapped_column(String(36), nullable=True)


class AuditLog(Base):
    __tablename__ = "audit_log"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    action: Mapped[str] = mapped_column(String(50))
    subject_id: Mapped[str] = mapped_column(String(36))
    detail: Mapped[str] = mapped_column(Text, default="")
    ts: Mapped[float] = mapped_column(Float, default=time.time)


class PositionSample(Base):
    """Down-sampled positions for heatmap + trajectory training."""
    __tablename__ = "position_samples"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    global_id: Mapped[str] = mapped_column(String(36), index=True)
    x: Mapped[float] = mapped_column(Float)
    y: Mapped[float] = mapped_column(Float)
    zone: Mapped[str] = mapped_column(String(100), default="")
    ts: Mapped[float] = mapped_column(Float, index=True)


class Worker(Base):
    __tablename__ = "workers"
    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    name: Mapped[str] = mapped_column(String(255))
    role: Mapped[str] = mapped_column(String(20), default="worker")  # worker|owner|admin
    password_hash: Mapped[str] = mapped_column(String(255))
