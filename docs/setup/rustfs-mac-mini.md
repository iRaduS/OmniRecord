# Setting up RustFS on the Mac mini

**Status: done 2026-12-12.** The results, endpoints and open items are in [INFRA.md §5](../INFRA.md#5-external-s3-storage-rustfs-on-the-mac-mini), and the full handoff is on the Mac mini at `~/services/rustfs/HANDOFF.md`.

RustFS runs on the Mac mini as a standalone S3 service, outside OmniRecord's stack ([ADR-0003](../decisions/0003-rustfs-object-storage.md)). It was set up by a separate Claude session running **on the Mac mini**, with the prompt below. When that session finishes, copy the non-secret values from its `~/services/rustfs/HANDOFF.md` into [INFRA.md §5](../INFRA.md#5-external-s3-storage-rustfs-on-the-mac-mini) and `.env.example`, and hand each teammate their key file privately.

## Prompt

````text
Set up RustFS (S3-compatible object storage) on this Mac mini as a standalone, team-shared service.

Context
- It stores videos for OmniRecord, a hackathon project whose code lives in another repo on another machine. That project treats this as a third-party S3 provider: it only knows an endpoint, a bucket and access keys. So this setup must be fully independent of that repo.
- Work only in ~/services/rustfs/. Don't touch anything else on this machine (Ollama, the ChatGPT/Codex app, other containers or services).
- Ask me before you install software, change firewall or system settings, or expose anything to the internet.

Step 1: look before you act. Check and report:
- macOS version and chip
- whether Docker is installed and running (Docker Desktop, OrbStack or colima)
- whether Tailscale is installed and signed in, plus this machine's Tailscale IPv4 and MagicDNS name
- free space on the internal disk and on any external disks
Then stop and ask me:
- where the data should live (internal SSD or an external disk)
- the names of the teammates who need personal keys

Step 2: read the current RustFS docs. Use the official repository (github.com/rustfs/rustfs) and the docs it links to. Find:
- the image name and the latest stable release tag (pin it, never "latest")
- the environment variables for root credentials
- the S3 API and console ports
- the data volume layout
- how to manage users, policies, bucket CORS and lifecycle (console, S3 API, or an admin CLI)
Don't rely on memory; RustFS changes fast. Tell me what you verified and where.

Step 3: run it
- docker compose in ~/services/rustfs/docker-compose.yml, with:
  - the pinned image tag
  - restart: unless-stopped
  - a healthcheck
  - data on the disk I chose
- If Docker isn't available and I don't want it installed, use the official native binary under launchd instead.
- Root credentials: generate strong random values and store them in ~/services/rustfs/.env with chmod 600. Never use default credentials.
- Network: bind the S3 API and the web console to 127.0.0.1 and this machine's Tailscale IP only. Never 0.0.0.0, never the LAN, never public.
- Do NOT set up public access (Tailscale Funnel, Cloudflare Tunnel, port forwarding). That comes later for a demo. Only describe in the handoff how it would be done.
- Make sure it comes back after a reboot (Docker starting at login, or the launchd job).

Step 4: configure
1. Bucket omnirecord-media: private, no anonymous access. If supported, add a lifecycle rule that aborts incomplete multipart uploads after 1 day.
2. One user and access key per consumer, each with a policy limited to the omnirecord-media bucket:
   - omnirecord-api: list, read, write, delete
   - omnirecord-worker: list, read, write (no delete)
   - one per teammate (names from me): list, read, write, delete
   If RustFS can't scope a policy to one bucket, tell me and propose the closest option before going on.
3. Write each key pair to ~/services/rustfs/credentials/<name>.env (chmod 600, folder chmod 700) as:
   S3_ACCESS_KEY_ID=...
   S3_SECRET_ACCESS_KEY=...
   Never print secret keys or root credentials in your replies; refer to the file paths instead.
4. CORS on the bucket:
   - allowed origins: http://localhost:5173, http://localhost:5174, http://localhost:5175
   - methods: GET, PUT, HEAD
   - allowed headers: *
   - expose header: ETag
   - max age: 3600
   Keep the CORS config in a file in ~/services/rustfs/ so origins (the demo hostnames) can be added later with one command.
5. Clients will use path-style addressing, region us-east-1, and endpoint http://<MagicDNS name>:<S3 port>.

Step 5: verify. Run each check and report pass/fail:
- the health endpoint responds, and the service is back after a restart
- with the omnirecord-api key (via the AWS CLI or another S3 client; ask before installing one): list the bucket, put, get, delete an object
- presigned PUT, then presigned GET, with curl, signed against the MagicDNS hostname (not localhost); SigV4 signs the host, so this must work
- a CORS preflight succeeds: curl -X OPTIONS with "Origin: http://localhost:5175" and "Access-Control-Request-Method: PUT" returns the expected Access-Control-Allow-* headers
- the omnirecord-worker key can't delete
- a teammate key can't reach other buckets (create a temporary second bucket to test, then remove it)
- an anonymous GET on an object is denied

Step 6: backups (ask me first). If I have an external disk, add a nightly launchd job that mirrors the bucket there and keeps 7 days.

Deliverable: ~/services/rustfs/HANDOFF.md with:
- what runs, the version, where the data lives, how it restarts after a reboot
- endpoints: S3 API URL and console URL (Tailscale), region, path-style
- the bucket, its policies and CORS, and how to add a CORS origin
- the list of keys and their file paths (no secret values)
- commands to start, stop, view logs, upgrade (change the pinned tag), add a teammate key, rotate a key, revoke a key
- the verification results
- open items: public HTTPS for the demo (Tailscale Funnel or Cloudflare Tunnel, and why browsers need HTTPS there), backups if skipped
- this env block for the OmniRecord services, with secrets left as placeholders:
  S3_ENDPOINT=http://<magicdns-name>:<s3-port>
  S3_PUBLIC_ENDPOINT=http://<magicdns-name>:<s3-port>   # same until the demo tunnel exists
  S3_REGION=us-east-1
  S3_BUCKET=omnirecord-media
  S3_FORCE_PATH_STYLE=true
  S3_ACCESS_KEY_ID=<from credentials/omnirecord-api.env>
  S3_SECRET_ACCESS_KEY=<from credentials/omnirecord-api.env>

When done, show me HANDOFF.md (it contains no secrets).
````
