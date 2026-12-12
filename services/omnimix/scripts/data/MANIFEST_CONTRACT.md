# T02 manifest contract (shared by all `data/manifests/*.csv` written by T02)

Every manifest is a UTF-8 CSV with a header row, written with Python's `csv` module (QUOTE_MINIMAL).
Required columns, in this order first (set-specific columns may follow):

| column | meaning |
|---|---|
| `id` | unique within the set, filesystem-safe (`[A-Za-z0-9_.-]`), e.g. `yt_dQw4w9WgXcQ`, `pexels_2022395`, `mtgj_1234`, `ia_<item>_<n>` |
| `url` | human-facing source URL (page or watch URL) |
| `licence` | licence text, e.g. `Pexels License`, `CC BY 4.0`, `MTG-Jamendo terms (non-commercial research); track: CC BY-NC-SA 3.0` |
| `licence_url` | licence URL if known, else empty |
| `tier` | `T0`, `T1` or `T2` (CLAUDE.md rule 8) |
| `split` | `train`, `val` or `demo_test` |
| `fetch_method` | `http` (plain GET of `fetch_url`, redirects followed), `ytdlp_video`, `ytdlp_audio`, or `tar_member` (HTTP Range read of `tar_size` bytes at `tar_offset` from the tar at `fetch_url`) |
| `fetch_url` | what the fetcher downloads |
| `out_ext` | file extension for the output (`mp4`, `mp3`, ...); empty for yt-dlp (it chooses) |
| `expect_streams` | `va` (video+audio), `v` (video only acceptable), `a` (audio) |
| `duration_s` | source duration in seconds (float/int), empty if unknown |
| `est_bytes` | expected bytes (exact if known from HEAD/metadata, else estimate), empty if unknown |
| `tar_offset`, `tar_size` | only for `tar_member` (bytes); empty otherwise |

Files land at `data/raw/<dir>/<id>.<ext>` (dir: demo, v1, a1, r). Status rows go to `data/manifests/<set>_status.csv`.
