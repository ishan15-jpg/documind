# ADR 003: Stateless Single-File Session Model

## Status
Accepted

## Context
We need to define how user sessions work: document lifecycle, data isolation, and cleanup.

## Decision

### Session Lifecycle

```
1. User uploads PDF → POST /api/upload
   → Backend generates session_id (UUID)
   → BackgroundTask: process PDF → ChromaDB collection named `session_{session_id}`
   → Returns { session_id, filename, chunk_count, status: "ready" }

2. User asks questions → POST /api/chat (with session_id)
   → Retriever searches `session_{session_id}` collection
   → LLM streams answer via SSE

3. Session ends → DELETE /api/session/{session_id} (optional)
   → Backend deletes ChromaDB collection
   → Or: TTL expiry (1 hour) → background cleanup
```

### Data Isolation

- **One ChromaDB collection per session** — `session_{uuid}`
- **No shared state** between sessions
- **No user identity** — anonymous sessions
- **In-memory/ephemeral ChromaDB** — data lost on server restart (acceptable for MVP)

### Cleanup Strategy

| Trigger | Action |
|---------|--------|
| Explicit DELETE | Immediate collection deletion |
| TTL expiry (1hr) | Background task sweeps stale collections |
| Server restart | All data lost (ephemeral) |
| Upload new PDF | Previous session abandoned (frontend handles) |

### Frontend Session Handling

- Single active session at a time
- New upload → implicit new session (old session_id discarded)
- No session list, no history, no "switch session"
- Page refresh = new session (user re-uploads)

## Consequences

**Positive:**
- Zero auth complexity
- No database migrations
- No multi-tenancy concerns
- Simple horizontal scaling (stateless)
- Privacy by default — no data persists

**Negative:**
- User loses context on refresh
- Re-upload required for same document
- No "recent documents" feature
- Can't compare across documents

## Alternatives Considered
- **Persistent sessions with SQLite** — Adds DB, migrations, cleanup jobs
- **Multi-document sessions** — Complex retrieval (which doc?), namespace isolation
- **Auth + user documents** — Entire auth system, overkill for MVP