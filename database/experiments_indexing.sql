-- SolarGuard: indexing + partition experiment on energy_reading (~360,000 rows)
-- Run each statement ONE BY ONE in DBeaver (Ctrl+Enter), not as a script.
-- Run each EXPLAIN twice and note the 2nd "Execution Time" (first run warms the cache).
-- Screenshot the plan text for the report.

-- 0. Start clean (no index on panel_id/recorded_at yet)
DROP INDEX IF EXISTS idx_energy_panel_time;
ANALYZE energy_reading;

-- ============ PART 1: BEFORE the index ============

-- Query A: one panel, one month (partition pruning applies)
EXPLAIN (ANALYZE, BUFFERS)
SELECT date_trunc('day', recorded_at) AS day, avg(power_w) AS avg_power_w
FROM energy_reading
WHERE panel_id = 'P0055'
  AND recorded_at >= '2026-11-01' AND recorded_at < '2026-12-01'
GROUP BY 1 ORDER BY 1;

-- Query B: one panel, all 90 days (no date filter, every partition is read)
EXPLAIN (ANALYZE, BUFFERS)
SELECT date_trunc('day', recorded_at) AS day, avg(power_w) AS avg_power_w
FROM energy_reading
WHERE panel_id = 'P0055'
GROUP BY 1 ORDER BY 1;

-- ============ PART 2: create the index ============
CREATE INDEX idx_energy_panel_time ON energy_reading (panel_id, recorded_at);
ANALYZE energy_reading;

-- ============ PART 3: AFTER the index (re-run A and B) ============

EXPLAIN (ANALYZE, BUFFERS)
SELECT date_trunc('day', recorded_at) AS day, avg(power_w) AS avg_power_w
FROM energy_reading
WHERE panel_id = 'P0055'
  AND recorded_at >= '2026-11-01' AND recorded_at < '2026-12-01'
GROUP BY 1 ORDER BY 1;

EXPLAIN (ANALYZE, BUFFERS)
SELECT date_trunc('day', recorded_at) AS day, avg(power_w) AS avg_power_w
FROM energy_reading
WHERE panel_id = 'P0055'
GROUP BY 1 ORDER BY 1;

-- ============ PART 4: partition pruning check ============
-- With a date filter only energy_reading_2026_11 should appear in the plan.
EXPLAIN
SELECT count(*) FROM energy_reading
WHERE recorded_at >= '2026-11-01' AND recorded_at < '2026-12-01';

-- Without a date filter, every partition appears.
EXPLAIN
SELECT count(*) FROM energy_reading;

-- Partition sizes (rows per partition)
SELECT tableoid::regclass AS partition, count(*) AS rows
FROM energy_reading GROUP BY 1 ORDER BY 1;