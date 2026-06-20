-- Cloud TimescaleDB schema (plan §10). SQLAlchemy creates equivalent tables
-- automatically; this file is for the docker-compose Postgres init and adds
-- the Timescale hypertables + indexes SQLAlchemy doesn't know about.

CREATE EXTENSION IF NOT EXISTS timescaledb;

CREATE TABLE IF NOT EXISTS customers (
    global_id           VARCHAR(36) PRIMARY KEY,
    name                VARCHAR(255),
    phone_hash          VARCHAR(64),
    first_seen          DOUBLE PRECISION,
    last_seen           DOUBLE PRECISION,
    visit_count         INTEGER DEFAULT 0,
    avg_visit_gap_days  DOUBLE PRECISION,
    preferred_zones     TEXT DEFAULT '{}',
    is_regular          BOOLEAN DEFAULT FALSE,
    churn_alert_sent    BOOLEAN DEFAULT FALSE,
    anonymized          BOOLEAN DEFAULT FALSE
);

CREATE TABLE IF NOT EXISTS visit_sessions (
    session_id      VARCHAR(36) PRIMARY KEY,
    global_id       VARCHAR(36),
    entry_time      DOUBLE PRECISION,
    exit_time       DOUBLE PRECISION,
    zones_visited   TEXT DEFAULT '[]',
    reached_billing BOOLEAN DEFAULT FALSE,
    session_value   DOUBLE PRECISION
);
CREATE INDEX IF NOT EXISTS idx_vs_gid ON visit_sessions (global_id);
CREATE INDEX IF NOT EXISTS idx_vs_entry ON visit_sessions (entry_time);

CREATE TABLE IF NOT EXISTS zone_analytics (
    id              SERIAL,
    zone_name       VARCHAR(100),
    bucket_start    DOUBLE PRECISION NOT NULL,
    visitor_count   INTEGER DEFAULT 0,
    unique_visitors INTEGER DEFAULT 0,
    avg_dwell_secs  DOUBLE PRECISION DEFAULT 0
);

CREATE TABLE IF NOT EXISTS position_samples (
    id          SERIAL,
    global_id   VARCHAR(36),
    x           DOUBLE PRECISION,
    y           DOUBLE PRECISION,
    zone        VARCHAR(100),
    ts          DOUBLE PRECISION NOT NULL
);

-- Hypertables: time-series optimized (epoch-seconds time columns)
SELECT create_hypertable('zone_analytics', 'bucket_start',
                         chunk_time_interval => 86400,
                         if_not_exists => TRUE, migrate_data => TRUE);
SELECT create_hypertable('position_samples', 'ts',
                         chunk_time_interval => 86400,
                         if_not_exists => TRUE, migrate_data => TRUE);

CREATE TABLE IF NOT EXISTS customer_notes (
    id          SERIAL PRIMARY KEY,
    global_id   VARCHAR(36),
    worker_id   VARCHAR(36),
    note_text   TEXT,
    note_type   VARCHAR(50) DEFAULT 'general',
    created_at  DOUBLE PRECISION
);

CREATE TABLE IF NOT EXISTS alerts_log (
    id                  SERIAL PRIMARY KEY,
    alert_type          VARCHAR(50),
    message             TEXT,
    priority            VARCHAR(10) DEFAULT 'MEDIUM',
    customer_global_id  VARCHAR(36),
    suggested_action    TEXT DEFAULT '',
    ts                  DOUBLE PRECISION,
    acknowledged_by     VARCHAR(36)
);

CREATE TABLE IF NOT EXISTS audit_log (
    id          SERIAL PRIMARY KEY,
    action      VARCHAR(50),
    subject_id  VARCHAR(36),
    detail      TEXT DEFAULT '',
    ts          DOUBLE PRECISION
);

CREATE TABLE IF NOT EXISTS workers (
    id              VARCHAR(36) PRIMARY KEY,
    name            VARCHAR(255),
    role            VARCHAR(20) DEFAULT 'worker',
    password_hash   VARCHAR(255)
);

-- Data retention (DPDP §14): positions 90 days, raw tracks live only on edge
SELECT add_retention_policy('position_samples', 86400 * 90::bigint,
                            if_not_exists => TRUE);
