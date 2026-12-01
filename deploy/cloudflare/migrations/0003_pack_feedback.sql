-- "Did this pack work for you?" thumbs up / down on each available pack (the PI, 2026-11-30). Counts only; a reader
-- counts once per paper per day (salted hash in dedup_hashes, deleted after 48 hours), like votes.
CREATE TABLE IF NOT EXISTS pack_feedback (
  doi TEXT PRIMARY KEY,
  up INTEGER NOT NULL DEFAULT 0,
  down INTEGER NOT NULL DEFAULT 0,
  updated_at TEXT NOT NULL
);
