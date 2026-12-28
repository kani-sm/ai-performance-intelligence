# AI Performance Intelligence

Single-user MVP for measuring AI inference workloads, tracking strict data provenance, analyzing bottlenecks from persisted evidence, and managing hardware-compatible, quality-gated optimization experiments.

Read [AGENTS.md](./AGENTS.md) before contributing.

## Repository Layout

- `backend/` — FastAPI + Pydantic v2 + SQLAlchemy 2 + Alembic + SQLite (`app/api`, `app/core`, `app/data`, `app/services`, `app/measurement`, `app/intelligence`, `app/experimentation`).
- `frontend/` — React + TypeScript (strict) + Vite + Tailwind CSS + TanStack Query + Recharts + Lucide + Vitest.
- `docs/` — Architecture, data model, measurement methodology, roofline model, diagnostic rules, experiment design, quality evaluation, deferred SaaS architecture, and implementation plan.

## Development Setup

### Backend

```powershell
python -m venv backend\.venv
backend\.venv\Scripts\python.exe -m pip install -e backend[dev]
```

### Database Configuration & Migrations

- Default database URL resolves deterministically to `backend/ai_perf_intel.db` regardless of whether the server starts from the repository root or `backend/`.
- Override with the `AIPI_DATABASE_URL` environment variable (or `backend/.env`). Relative SQLite URLs resolve against `backend/`; absolute SQLite URLs, `:memory:`, and non-SQLite URLs are preserved.
- Alembic is the single source of truth for schema management. The app never runs `Base.metadata.create_all()` on startup.

Apply and inspect migrations from `backend/`:

```powershell
Set-Location backend
.\.venv\Scripts\alembic.exe upgrade head
.\.venv\Scripts\alembic.exe current
```

### Starting the Backend

From `backend/`:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

From the repository root (resolves to the exact same `backend/ai_perf_intel.db`):

```powershell
backend\.venv\Scripts\python.exe -m uvicorn --app-dir backend app.main:app --host 127.0.0.1 --port 8000
```

### Health vs. Readiness

- **`GET /api/v1/health`** — Liveness and basic DB connectivity (`SELECT 1`). Returns HTTP `200` with `status: "ok"` and `database_status: "ok"` even if migrations have not yet been applied.
- **`GET /api/v1/ready`** — Readiness verification. Returns HTTP `200` (`status: "ready"`) only when DB connectivity succeeds, `alembic_version` exists, all 7 application tables exist, and the schema revision matches the single Alembic head revision. Otherwise returns HTTP `503` (`status: "not_ready"`) with structured issue codes (without exposing credentials, URLs, or file paths).

### Frontend

```powershell
Set-Location frontend
npm install
npm run dev      # Vite dev server on :5173 proxying /api -> http://127.0.0.1:8000
npm run typecheck
npm test
npm run build
```

## Verification Commands

```powershell
# Backend tests, lint, and format check
Set-Location backend
.\.venv\Scripts\python.exe -m pytest tests -v
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\ruff.exe format --check .

# Frontend typecheck, unit tests, and production build
Set-Location frontend
npm run typecheck
npm test
npm run build
```
