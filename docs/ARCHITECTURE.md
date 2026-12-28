# Architecture

**AI Performance Intelligence** is a single-user MVP structured around strict, unidirectional subsystem boundaries so that measurement, analysis, experimentation, and interfaces can evolve and be tested independently.

## Subsystem Boundaries

```mermaid
flowchart LR
    UI["Interface Layer (CLI / FastAPI / React / Reports)"] --> SVC["Services"]
    SVC --> MEAS["Measurement Engine"]
    SVC --> INTEL["Intelligence Engine"]
    SVC --> EXP["Experimentation Engine"]
    MEAS --> DATA["Canonical Data Layer (SQLAlchemy / SQLite)"]
    INTEL --> DATA
    EXP --> DATA
```

- **Measurement Engine (`backend/app/measurement/`)**: Executes workloads against configured adapters (`synthetic`, `openai_compatible`, `vllm`), collects application and hardware telemetry, stores raw `/metrics` names and values, normalizes observations into canonical records, and persists them. Contains no diagnostic reasoning.
- **Intelligence Engine (`backend/app/intelligence/`)**: Consumes **only** persisted normalized measurements, `HardwareProfile` records, and `ModelSpec` records. Performs analytical modeling (roofline estimates, bottleneck classification) and produces evidence-backed `BottleneckFinding` records referencing supporting `MetricSample` IDs. **Hard rule:** never imports `measurement` collectors, workload runners, or adapters.
- **Experimentation Engine (`backend/app/experimentation/`)**: Manages baseline and candidate configurations, validates hardware compatibility and allowlisted flags, generates export-mode launch artifacts and diffs, runs statistical comparisons across independent repetitions, and tracks output quality verification status.
- **Canonical Data Layer (`backend/app/data/`)**: SQLAlchemy 2 ORM models, Alembic migrations, and domain Pydantic v2 schemas. Free of collector, HTTP, CLI, or UI framework dependencies.
- **Core (`backend/app/core/`)**: Settings, provenance/status enums, and security validation helpers (credential redaction/rejection).
- **Services (`backend/app/services/`)**: Coordinates use cases across the data layer and engines for interfaces.
- **Interface Layer (`backend/app/api/`, `frontend/`)**: FastAPI REST service (`/api/v1/*`) and React + TypeScript dark-first application shell (`Overview`, `Benchmarks`, `Profiler`, `Experiments`).

## Local Development vs. Remote GPU Collector Topology

```mermaid
flowchart TD
    subgraph Dev["Local Workstation (No Required GPU)"]
        API["FastAPI + SQLite"]
        UI["React Dashboard"]
        SYN["synthetic adapter (SIMULATED)"]
        UI --> API
        SYN --> API
    end

    subgraph Host["Remote Linux GPU Host (Co-located)"]
        VLLM["vLLM Server (:8000 /metrics + OpenAI API)"]
        NVML["Host NVML / DCGM Collector"]
        GPU["NVIDIA GPU (CUDA, UUID)"]
        NVML --> GPU
        VLLM --> GPU
    end

    API -. "HTTP only (no local GPU telemetry attached)" .-> VLLM
```

- **Local development**: Runs FastAPI, SQLite, React, and deterministic `synthetic` workloads tagged `SIMULATED`. Local laptop/workstation GPU telemetry is never attached to a remote server.
- **Remote GPU execution**: Host-level NVML/DCGM telemetry must run on the **same physical host** as the target GPU and vLLM process. A `localhost` or `127.0.0.1` endpoint URL does **not** prove co-location because SSH tunnels, port forwards, and reverse proxies can disguise remote endpoints.
- **Co-location verification**: Before attaching host-level telemetry, confirm explicit co-location and, where supported, record collector host identity, GPU UUID, NVML visibility, and process-to-GPU association. Otherwise mark the relationship `UNAVAILABLE`.

## Adapter Categories (MVP)

| Adapter | Purpose | Telemetry Scope |
| --- | --- | --- |
| `synthetic` | Deterministic dev, test, and showcase runs | Always `SIMULATED` |
| `openai_compatible` | Generic OpenAI-compatible HTTP endpoints | App-level metrics; GPU telemetry only if co-location is explicitly verified |
| `vllm` | Native vLLM integration | Exact vLLM version, raw `/metrics`, launch config validation, verified GPU telemetry |

TGI, Ollama, SGLang, authentication, multi-tenancy, billing, and customer-side remote agents are explicitly excluded from the initial MVP.

## Database Initialization and Health vs. Readiness

- **Deterministic SQLite path:** The default database URL resolves relative to `backend/` (`backend/ai_perf_intel.db`), not the process working directory. Starting FastAPI from the repository root or `backend/` targets the same SQLite file. `AIPI_DATABASE_URL` overrides the default (relative SQLite URLs resolve against `backend/`; absolute SQLite paths, `:memory:`, and non-SQLite URLs are preserved).
- **Alembic as schema authority:** Application startup never runs `Base.metadata.create_all()` or auto-applies migrations. Alembic (`backend/alembic/`) is the sole mechanism for creating or altering the schema. Importing `app.data` registers all ORM models on `Base.metadata` for inspection.
- **Liveness/connectivity (`GET /api/v1/health`):** Returns HTTP `200` with `status: "ok"` when the FastAPI process is alive and `SELECT 1` succeeds against the database (even if tables have not yet been migrated).
- **Readiness (`GET /api/v1/ready`):** Returns HTTP `200` (`status: "ready"`) only when database connectivity succeeds, `alembic_version` exists, all 7 expected application tables exist, and the schema revision matches the single Alembic head revision. Otherwise returns HTTP `503` (`status: "not_ready"`) with structured issue codes and no credentials or filesystem paths.

## Data Provenance Contract

Every metric sample and diagnostic finding carries exactly one provenance tag: `MEASURED`, `SIMULATED`, `ESTIMATED`, `THEORETICAL`, or `UNAVAILABLE`. See [DATA_MODEL.md](./DATA_MODEL.md) and [MEASUREMENT_METHODOLOGY.md](./MEASUREMENT_METHODOLOGY.md).
