# Contracts with external systems

These documents are the agreement between this repo and the parts built by colleagues. The machine-readable versions live in `packages/contracts` as zod schemas and are exported to JSON Schema (`packages/contracts/dist/json-schema/`), so a Python service can validate against the same definitions.

| Contract | Counterpart | Status |
|---|---|---|
| [omnimix.md](omnimix.md) | OmniMix-1 (GPU cluster) | v0.1 draft, to review with the OmniMix owner |
| [ingestion.md](ingestion.md) | Data ingestion / scraper | v0.1 draft, details to be defined with the ingestion owner |
| [llm-providers.md](llm-providers.md) | LLM backends and `llm-bridge` | v0.1 draft, internal |

## Rules for every HTTP contract

**Versioning.** Each request carries `contractVersion` (`"0.1"`). Additive changes (new optional fields) keep the minor version. Breaking changes bump it, and both sides support the old version until the other side has moved.

**Calls into the counterpart.** Use `Authorization: Bearer <API key>`, one key per counterpart, from env. Requests are idempotent on the id we send (`jobId`, `requestId`): sending the same id again must return the existing job, not start a new one.

**Webhooks back to us** are `POST` with a JSON body and these headers:

```
Content-Type: application/json
X-OmniRecord-Event-Id: <uuid, unique per event, the same on every retry of that event>
X-OmniRecord-Signature: t=<unix seconds>,v1=<hex HMAC-SHA256(secret, "<t>.<raw body>")>
```

- We reject a signature that is older than 5 minutes or doesn't match (`401`).
- We answer `2xx` once the event is stored. Anything else means "retry": back off 1 min, 5 min, 15 min, then hourly for up to 24 h.
- We deduplicate by `X-OmniRecord-Event-Id`, so retries are safe.
- Events may arrive out of order. Every event carries `occurredAt`, and we never move a status backwards.

Reference signer (Python):

```python
import hmac, hashlib, time, json

def sign(secret: bytes, body: bytes) -> str:
    t = str(int(time.time()))
    mac = hmac.new(secret, f"{t}.".encode() + body, hashlib.sha256).hexdigest()
    return f"t={t},v1={mac}"

body = json.dumps(payload, separators=(",", ":")).encode()
headers = {"Content-Type": "application/json",
           "X-OmniRecord-Event-Id": event_id,
           "X-OmniRecord-Signature": sign(SECRET, body)}
```

Sign the exact bytes you send. Don't re-serialize after signing.

**Errors** use one shape: `{ "error": { "code": "snake_case_code", "message": "human readable", "retryable": true } }`.
