-- Usage counter (spec 004; the PI, 2026-11-30): "already counted" marks so a repeat visit within the hour is counted
-- once even when it reaches another Cloudflare machine or location (the per-location edge cache missed repeats).
-- Holds only a salted hash of (day, network, browser, page) and its time; the hourly cron deletes rows after 2 hours.
CREATE TABLE IF NOT EXISTS page_seen (
  hash TEXT PRIMARY KEY,
  created_at INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_page_seen_created ON page_seen (created_at);
