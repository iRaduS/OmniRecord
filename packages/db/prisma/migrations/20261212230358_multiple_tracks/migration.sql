-- DropIndex
DROP INDEX "tracks_event_id_key";

-- CreateIndex
CREATE INDEX "tracks_event_id_idx" ON "tracks"("event_id");
