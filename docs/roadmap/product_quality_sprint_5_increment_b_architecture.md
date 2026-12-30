# Product Quality Sprint 5 Increment B — S9 Discovery and Authoritative Validation

**Status:** Increment B, including B.1–B.4, accepted and integrated.  
**Date:** 2026-12-24  
**Baseline:** `e1c79554fa696124e17f51099b6913b6c8553a0b`  
**Sprint 5:** not complete. Increment C.0 is accepted. Increment C.1 is
accepted and integrated. Increment C.2a is accepted and integrated. Increment
C.2b is the next planned increment. Increment C.5 is planned and not started.  
**Related:** [`product_quality_sprint_5_discovery_and_ui_consistency.md`](product_quality_sprint_5_discovery_and_ui_consistency.md),
[`active_development_priority.md`](active_development_priority.md).

This note records the implemented Increment B architecture. It does not
authorize Increment C.5, Sprint 5 completion, or S10 Bulk Review MVP
completion.

---

## Discovery versus authoritative validation

S9 candidate listing and selected-source confirmation are separate operations.

- Listing walks S8 candidates and existing S9/export packages inside an
  operation-scoped discovery reuse table. Listed candidates are never marked
  S9-ready. Eligible-looking S8 rows stay `packaging pending`.
- Selected-source confirmation runs asynchronously on the existing GUI task
  infrastructure. Confirmation uses a fresh authoritative evidence scope and
  is the first point at which a source may become S9-ready.
- Unvalidated candidates cannot authorize packaging. Previous GUI confirmation
  never authorizes execution.
- S8 listing still classifies downstream S8 eligibility. The Increment B split
  is packaging-specific parquet/sync confirmation versus candidate listing.

Headless controller APIs remain synchronous for tests. Pages collect on a
worker and apply on the GUI thread, with request-identity and stale-result
rejection.

---

## Operation-scoped evidence reuse

Discovery may reuse successful identical work for one listing walk.
Authoritative scientific boundaries collect fresh evidence and may reuse
identical successful evidence only inside that same boundary.

- Nested authoritative calls share the current evidence scope.
- Independent publication revalidation starts a fresh nested scope.
- Process-local validation memos and digest caches remain for discovery.
  Authoritative boundaries never trust a historical process-local hit and do
  not clear those caches.
- Failures are recomputed. Cached mappings and DataFrames are protected from
  consumer mutation.

This is not a persistent, TTL, or expanded fingerprint eligibility cache.

---

## Immutable consumed snapshots

The authoritative invariant is:

The bytes hashed for identity are the same bytes parsed to construct the
scientific input.

`AuthoritativeEvidenceScope.consume_snapshot()` captures those bytes once.
JSON, parquet, and prepared-sync consumption parse the snapshot. Later digest
reuse returns the snapshot digest and does not treat a second open of the
original path as proof of previously consumed bytes.

| Size | Capture |
| --- | --- |
| `<= 64 MiB` | In-memory snapshot |
| `> 64 MiB` | Private `bsuite-auth-snap-*` temporary file written while hashing |

If a digest recorded earlier in the same scope disagrees with the snapshot
digest, validation fails closed. Temporary snapshots are discarded when the
authoritative scope ends, including after exceptions. Creation or write
failure fails closed and does not leave a reusable snapshot.

Replacement of the original source after capture does not change the consumed
bytes. A later independent publication revalidation still inspects live
sources.

Session E consumed tables fit in memory. Focused regression coverage exercises
the real `> 64 MiB` temporary-file path with disposable synthetic artifacts.

---

## Independent publication freshness validation

Packaging publication starts an authoritative scope, consumes source
snapshots, builds package tables, then revalidates in a fresh authoritative
scope immediately before publish. Recorded S8 states/bouts and prepared-sync
digests must still match. Prepared-video identity remains the existing path
plus recorded SHA256 or, when no content hash was recorded, size/mtime
fingerprint.

A successful publication therefore requires both:

1. consumed-byte consistency inside the execution scope;
2. live-source freshness at the independent publication boundary.

---

## Fingerprint-only and filesystem concurrency limitations

- Prepared video is not snapshotted or decoded. A content-identical
  replacement that also preserves size and mtime is not distinguished by the
  fingerprint-only path.
- S6 features, S7 predictions, and prepared video remain lineage hashes.
  Same-size preserved-mtime replacement of those unparsed lineage files can
  still reuse a same-scope digest when size and mtime are unchanged.
- No filesystem lock was added. Concurrent writers can still race with
  capture; fail-closed digest mismatch and independent publication
  revalidation are the protections.
- Temporary snapshots larger than 64 MiB live in the process temp directory
  for the duration of one authoritative scope. A crash can leave
  `bsuite-auth-snap-*` files until later cleanup. No general temporary-storage
  manager was added.
- Historical artifacts that omit recorded `session_root` skip the identity
  check. Intact foreign prepared-sync/video paths still fail closed because
  those paths must resolve under the packaging session. Same-session legacy
  artifacts without `session_root` remain usable. Remaining limitation:
  rewriting a foreign run's prepared-source paths onto the packaging session
  can satisfy path containment while the selected S8 science remains foreign.

---

## Performance evidence

Session E measurements from the accepted B.4 correction, disposable copy,
offscreen:

| Measurement | Result |
| --- | --- |
| Authority confirmation | 3.568 s |
| Execution preflight | 2.509 s |
| Final publication validation | 2.902 s |
| Total packaging | 16.055 s, `completed_with_warnings` |
| Bytes hashed, confirmation/preflight | 751,864,741 |
| Snapshot memory | 37,956,474 |
| Temporary snapshot storage on Session E | 0 |

Increment A Session E GUI isolation remains the predecessor measurement:
S2 `set_session` returns immediately while scientific work continues off the
GUI thread.

No additional speculative optimization was pursued during Increment B
integration.

---

## Remaining system-wide exposure after Increment B

Increment B did not replace S9 modal discovery/packaging error dialogs with
inline errors. Under the accepted revised sequence, inline discovery-error
consistency belongs to Increment D.

Also still outstanding after Increment B:

- S10 scientific authorization (Increment C.2b), the next planned increment.
- Overlay and PI authorization (Increment C.2c).
- S6 execution and digest freshness (Increment C.3).
- Cross-session identity and legacy compatibility (Increment C.4).
- Scientific output-integrity audit (Increment C.5), planned and not started.
- Shared status and error presentation (Increment D).
- Responsive layout, including S10 Bulk minimum-height (Increment E).
- Remaining Sprint 5 verification and acceptance (Increment F).
- S10 Refresh draft/WriterLock semantics (Sprint 5 Decision 10).
- Known Windows/Qt native teardown aborts. Aborting runs are not classified
  as passed.
- System-wide scientific cache/fingerprint exposure outside the S9
  authoritative packaging boundary, except where a later authorized increment
  closes a named boundary.

Do not begin Increments C.2b, C.2c, or C.3–C.5 from this document.
Do not mark Product Quality Sprint 5 complete.
Do not mark the S10 Bulk Review MVP complete.
