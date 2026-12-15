# Product Quality Sprint 5 — Discovery Cost & UI Consistency

**Status:** Planned after Product Quality Sprint 4; scope recovered; implementation
architecture **not** finalized.  
**Date:** 2026-12-15  
**Baseline (roadmap lock):** `85eff9576dbc70558dd0861bc08cf656b30d8c20`  
**Scope:** Discovery cost reduction and cross-subsystem UI consistency (original
post-C3 P2 package).  
**Authority:** Recovered original post-C3 audit scope; Decision 6 authorizes this
binding roadmap document. Do **not** redesign or implement from this document.  
**Related:** [`active_development_priority.md`](active_development_priority.md),
[`product_quality_sprint_4_workflow_continuity.md`](product_quality_sprint_4_workflow_continuity.md),
[`product_quality_sprint_1_async_discovery.md`](product_quality_sprint_1_async_discovery.md).

Do **not** begin Product Quality Sprint 5 implementation from this document.
Do **not** mark the S10 Bulk Review MVP complete.

---

## Objective

Improve laboratory discovery cost and operator-facing UI consistency after
workflow Continuity (Sprint 4), without weakening eligibility, provenance, or
source-selection contracts.

This document locks the **recovered original scope** only. Implementation
architecture, module boundaries, and increment plans remain open until a later
authorized design pass.

---

## Recovered original scope (post-C3 audit)

**Source of truth:** Post-C3 System Architecture, Usability and Performance Audit
recommendation (accepted before Product Quality Sprint 1). No committed Sprint 5
roadmap existed before this document.

### Sprint 5 — Discovery cost & UI consistency (P2)

| Element | Original intent |
| --- | --- |
| Deliverables | Memoized eligibility summaries; inline errors; shared status strip; S9 discovery scaling |
| Evidence | S9 ~2.4 s cold discovery; modal density |
| Priority | P2 (after Continuity) |
| Explicitly later (P3) | U6, live overlays, D0-C |

---

## Gap status at roadmap lock (informational)

| Requirement | Status at baseline | Notes |
| --- | --- | --- |
| Memoized eligibility summaries | Partially pre-satisfied | Some `memoized_validation` already exists in S6–S9 runners; not the full product-quality package |
| Inline errors | Outstanding | Not delivered as a consistency sprint |
| Shared status strip | Outstanding | Not delivered as a consistency sprint |
| S9 discovery scaling | Outstanding | ZoneInfo timestamp sort compatibility is **not** Sprint 5 scaling |
| Async discovery theme | Partially satisfied by PQ Sprint 1 | S2/S4/S5/S6 async discovery/open does not close Sprint 5 |

These notes are recovery facts only. They do **not** authorize implementation
choices or claim partial Sprint 5 completion.

---

## Acceptance direction (scope-level, not finalized)

When Sprint 5 is later designed and authorized, acceptance should demonstrate
measured discovery and UI-consistency improvements without weakening
eligibility, lineage, or explicit source-selection contracts. Exact metrics,
modules, tests, and operator checklist remain **to be designed**.

Prefer sequencing after Product Quality Sprint 4 Continuity unless laboratory
pain elevates discovery/UI consistency earlier under a separate authorization.

---

## Dependencies

| Dependency | Role |
| --- | --- |
| Product Quality Sprint 4 | Preferred predecessor (Continuity) |
| Product Quality Sprint 1 | Related async discovery work; does not close Sprint 5 |
| Existing eligibility / discovery contracts | Must remain authoritative |

---

## Explicit non-goals (this document)

- Finalizing Sprint 5 implementation architecture, increments, or module plans.
- Beginning Sprint 5 coding, tests, or UI redesign.
- Absorbing S10 Bulk Review remaining functional human acceptance.
- Absorbing general technical debt (atomic replace, Qt teardown, WriterLock
  multi-host, Force Override, live overlays, U6, D0-C).
- Treating S9 ZoneInfo discovery-sort compatibility as Sprint 5 scaling closure.
- Marking the S10 Bulk Review MVP complete.
- Creating a release tag from this document.

---

## Open design work (deferred)

Before implementation, a separate authorized design pass must define:

1. Which eligibility surfaces gain memoization and invalidation rules.
2. Shared status-strip ownership and placement across S1–S10.
3. Inline-error conventions vs existing modal patterns.
4. S9 discovery scaling approach and measurement plan.
5. Interaction with Product Quality Sprint 1 async discovery without regressing
   request-identity / stale-discard contracts.
6. Automated and human acceptance gates with concrete thresholds.
