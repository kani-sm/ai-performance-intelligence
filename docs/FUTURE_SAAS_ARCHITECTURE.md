# Future SaaS Architecture (Deferred)

The current repository builds a **single-user MVP** running locally or against an explicitly approved single-host Linux GPU environment. Commercial and multi-tenant features are intentionally **deferred** so core measurement, provenance, and diagnostic rigor come first.

## Deferred Functionality (Explicit Non-Goals for MVP)

- **Authentication & authorization**: SSO, RBAC, API key issuance, audit trails.
- **Multi-tenancy & isolation**: Organization/workspace scoping, tenant-isolated object/time-series storage, row-level security.
- **Billing & metering**: Usage tracking, quotas, subscriptions, invoicing.
- **Customer-side remote agent**: Signed outbound collector daemon, mutual TLS enrollment, fleet heartbeats, safe command dispatch.
- **Additional engines**: TGI, Ollama, SGLang adapters.
- **Distributed control plane**: Managed worker queues, Postgres + TimescaleDB/ClickHouse migration, S3 artifact store for raw `/metrics` snapshots and profiler traces.

## Architectural Seams Preserved Now

- UUID string primary keys prevent cross-tenant ID guessing and simplify future Postgres migration.
- Engine isolation (`measurement`, `intelligence`, `experimentation`, `data`, `services`, `api`) maps cleanly to separate future workers/services.
- Explicit `collector_host_id` and `gpu_uuid` fields on `BenchmarkRun` prepare for multi-host fleet telemetry without breaking attribution semantics.
- Raw metric preservation (`raw_metric_name`, `labels_json`) and strict provenance enums preserve auditability when scaling from SQLite to production analytical stores.
- Export-mode experiment safety maps naturally to approval-gated CI/CD or GitOps workflows later.
