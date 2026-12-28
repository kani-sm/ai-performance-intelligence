# Step 1 Database Correction Report

Date: 2026-12-28

## Summary

Resolved the empty SQLite database issue identified after Step 1:

1. **Deterministic SQLite path resolution** (`backend/app/core/config.py`): Resolved default and relative SQLite URLs relative to `backend/`, independent of process working directory, while preserving `AIPI_DATABASE_URL`, `:memory:`, absolute SQLite paths, SQLite `file:` URIs, and non-SQLite URLs. Loaded `.env` from `backend/.env`.
2. **Alembic URL sync and schema authority** (`backend/alembic.ini`, `backend/alembic/env.py`, `backend/app/data/__init__.py`): Left `sqlalchemy.url` blank in `alembic.ini` so `env.py` uses `get_settings().database_url` (or a programmatic override passed through `resolve_database_url()`). Kept Alembic as the sole schema creation mechanism (no `Base.metadata.create_all()` at startup). Imported `app.data.models` from `app.data.__init__` so ORM metadata is populated on `Base.metadata` whenever `app.data` or `app.main` is imported. Preserved `0001_initial_schema.py` unchanged.
3. **Separated liveness/connectivity from readiness** (`backend/app/api/schemas/health.py`, `backend/app/services/health_service.py`, `backend/app/api/health.py`):
   - `GET /api/v1/health`: Remains HTTP `200` when the process is alive and `SELECT 1` succeeds (even on an empty unmigrated DB).
   - `GET /api/v1/ready`: Returns HTTP `200` (`status: "ready"`) only when DB connectivity succeeds, `alembic_version` exists, all 7 expected tables exist, and the current revision equals the single Alembic head revision (`ScriptDirectory.get_heads()`). Otherwise returns HTTP `503` (`status: "not_ready"`) with structured issue codes and no credentials, URLs, or filesystem paths.
4. **Backed up and migrated the development database**: Copied the original 0-byte `backend/ai_perf_intel.db` to `backend/ai_perf_intel.db.bak` (added `*.db.bak` to `.gitignore`) and applied `alembic upgrade head`.
5. **Added isolated tests** (`backend/tests/test_database_config.py`, `backend/tests/test_readiness_api.py`): All tests use `tmp_path` or in-memory settings overrides and never modify the development database.
6. **Updated documentation**: `README.md` (created), `docs/ARCHITECTURE.md`, and `docs/DATA_MODEL.md`. (`docs/MEASUREMENT_METHODOLOGY.md` required no changes.)

---

## Resolved Database Path & Migration Status

- **Default configured URL:** `sqlite:///C:/ai-performance-intelligence/backend/ai_perf_intel.db`
- **Resolved absolute path (from repo root or `backend/`):** `C:\ai-performance-intelligence\backend\ai_perf_intel.db`
- **Backup path:** `C:\ai-performance-intelligence\backend\ai_perf_intel.db.bak` (`0` bytes, preserved original)
- **Migrated DB size:** `204,800` bytes
- **Current Alembic revision:** `0001_initial_schema (head)`
- **Tables verified present:** `alembic_version`, `benchmark_runs`, `bottleneck_findings`, `experiment_comparisons`, `hardware_profiles`, `metric_samples`, `model_specs`, `workloads`
- **Repository root DB created during startup check:** `False`

---

## Exact Verification Commands & Observed Results

### 1. Backend tests, Ruff lint, and Ruff format check

Command:
```powershell
Set-Location backend
.\.venv\Scripts\python.exe -m pytest tests -v
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\ruff.exe format --check .
```

Result:
- `pytest`: `24 passed, 1 warning in 5.84s` (warning: `StarletteDeprecationWarning` for `httpx` vs `httpx2` in `TestClient`).
  - Covered: architecture boundaries (2), database config / path resolution / metadata registration (5), health API (1), Alembic upgrade/downgrade (1), ORM models & constraints (4), readiness API for empty/unmigrated/migrated/missing-table/wrong-revision DBs (5), Pydantic schemas (6).
- `ruff check .`: `All checks passed!`
- `ruff format --check .`: `32 files already formatted`

### 2. Development database backup & Alembic migration

Command:
```powershell
Set-Location backend
Copy-Item -Path ai_perf_intel.db -Destination ai_perf_intel.db.bak -Force
.\.venv\Scripts\alembic.exe upgrade head
.\.venv\Scripts\alembic.exe current
```

Observed output:
```text
INFO  [alembic.runtime.migration] Context impl SQLiteImpl.
INFO  [alembic.runtime.migration] Will assume non-transactional DDL.
INFO  [alembic.runtime.migration] Running upgrade  -> 0001_initial_schema, Initial schema for AI Performance Intelligence.
INFO  [alembic.runtime.migration] Context impl SQLiteImpl.
INFO  [alembic.runtime.migration] Will assume non-transactional DDL.
0001_initial_schema (head)
```

### 3. Database schema inspection & foreign-key enforcement

Observed output (read-only SQLite check + SQLAlchemy `create_db_engine` FK probe with rollback):
```text
settings.database_url: sqlite:///C:/ai-performance-intelligence/backend/ai_perf_intel.db
db_path: C:\ai-performance-intelligence\backend\ai_perf_intel.db size: 204800
integrity_check: [('ok',)]
foreign_key_check: []
tables: ['alembic_version', 'benchmark_runs', 'bottleneck_findings', 'experiment_comparisons', 'hardware_profiles', 'metric_samples', 'model_specs', 'workloads']
alembic_version: [('0001_initial_schema',)]
pragma_foreign_keys: 1
fk_enforcement_test: PASSED (IntegrityError: FOREIGN KEY constraint failed )
metric_samples_row_count: 0
```

### 4. Backend startup from repository root & from `backend/`

- **From repo root** (`uvicorn --app-dir backend app.main:app --host 127.0.0.1 --port 18001`):
  - `GET /api/v1/health` → `HTTP 200` (`status: "ok"`, `database_status: "ok"`)
  - `GET /api/v1/ready` → `HTTP 200` (`status: "ready"`, `database_connected: true`, `alembic_version_table_present: true`, `current_revision: "0001_initial_schema"`, `expected_revision: "0001_initial_schema"`, `schema_at_head: true`, `missing_tables: []`, `issues: []`)
  - `C:\ai-performance-intelligence\ai_perf_intel.db` exists after probe: `False`
- **From `backend/`** (`uvicorn app.main:app --host 127.0.0.1 --port 18002`):
  - `GET /api/v1/health` → `HTTP 200` (`status: "ok"`, `database_status: "ok"`)
  - `GET /api/v1/ready` → `HTTP 200` (`status: "ready"`, `current_revision: "0001_initial_schema"`, `schema_at_head: true`, `missing_tables: []`, `issues: []`)

### 5. Frontend-to-backend Vite proxy test

Started `uvicorn app.main:app --host 127.0.0.1 --port 8000` (from `backend/`) and Vite dev server (`vite --host 127.0.0.1 --port 5173 --strictPort`, `VITE v6.4.6 ready in 824 ms`) in the same command:
- `GET http://127.0.0.1:8000/api/v1/health` → `HTTP 200` (`status: "ok"`, `database_status: "ok"`)
- `GET http://127.0.0.1:5173/api/v1/health` → `HTTP 200` (`status: "ok"`, `database_status: "ok"`)
- `GET http://127.0.0.1:5173/api/v1/ready` → `HTTP 200` (`status: "ready"`, `current_revision: "0001_initial_schema"`, `schema_at_head: true`, `missing_tables: []`, `issues: []`)

Note: An initial combined probe script timed out waiting for Vite within 15s during cold startup; re-running with a 25s timeout and stdout/stderr diagnostics succeeded cleanly in 14s.

### 6. Frontend typecheck, tests, and production build

Command:
```powershell
Set-Location frontend
npm run typecheck
npm test
npm run build
```

Result:
- `npm run typecheck` (`tsc --noEmit`): Passed (0 errors)
- `npm test` (`vitest run`): `Test Files 1 passed (1), Tests 2 passed (2)` (`52.00s`)
- `npm run build` (`tsc --noEmit && vite build`): Passed (`vite v6.4.6`, 1628 modules, built in `34.96s`)
  - `dist/index.html` `0.47 kB`
  - `dist/assets/index-D3e5h1B1.css` `8.92 kB`
  - `dist/assets/index-DqsbOUy1.js` `192.72 kB`

---

## Remaining Limitations

- **Real-GPU validation:** Not run (no physical NVIDIA GPU/vLLM environment exercised).
- **Database engine scope:** Tested against SQLite only; `resolve_database_url()` preserves PostgreSQL/non-SQLite URLs, but migrations and readiness have not been tested against a live PostgreSQL server.
- **Starlette/httpx warning:** `fastapi.testclient` emits `StarletteDeprecationWarning` recommending `httpx2` instead of `httpx`.
- **Frontend UI readiness display:** `OverviewPage.tsx` still queries `/api/v1/health` only; surfacing `/api/v1/ready` in the UI is deferred until later steps.
- **Existing frontend npm advisories:** Left unchanged (no dependency upgrades performed during this correction task).
- **Not started:** Prompt 2 has not been started.
