-- Demo for the views (for screenshots). Run each statement separately (Ctrl+Enter).

-- 1. The alert list (what the dashboard shows as "fix these first")
SELECT * FROM v_maintenance_alerts LIMIT 20;

-- 2. How many alerts per farm
SELECT farm_name, count(*) AS alerts FROM v_maintenance_alerts GROUP BY 1 ORDER BY 2 DESC;

-- 3. Speed: live view (recomputes from 360,000 readings). Run twice, note the 2nd time.
EXPLAIN (ANALYZE) SELECT * FROM v_panel_overview_live WHERE farm_id = 1;

-- 4. Speed: materialized view (reads stored result). Run twice, note the 2nd time.
EXPLAIN (ANALYZE) SELECT * FROM mv_panel_overview WHERE farm_id = 1;

-- 5. Refresh after new data arrives
REFRESH MATERIALIZED VIEW CONCURRENTLY mv_panel_overview;