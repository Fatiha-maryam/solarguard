-- SolarGuard views: one live view, one materialized view, one alert view.
-- Run the whole file (Execute Script, Alt+X) on the solarguard connection.

-- 1. LIVE view: recomputes everything every time (slow: scans energy_reading).
--    rel_performance_pct = how a panel performs compared with the average panel
--    of its own farm over the last 14 days of data, per rated watt.
--    Weather affects all panels of a farm equally, so it cancels out.
DROP MATERIALIZED VIEW IF EXISTS mv_panel_overview CASCADE;
DROP VIEW IF EXISTS v_panel_overview_live CASCADE;

CREATE VIEW v_panel_overview_live AS
WITH last_reading AS (
    SELECT max(recorded_at) AS t FROM energy_reading
),
perf AS (
    SELECT e.panel_id, avg(e.power_w / p.rated_power_w) AS pr
    FROM energy_reading e
    JOIN solar_panel p ON p.panel_id = e.panel_id
    CROSS JOIN last_reading l
    WHERE e.recorded_at > l.t - INTERVAL '14 days'
    GROUP BY e.panel_id
),
farm_perf AS (
    SELECT p.farm_id, avg(pf.pr) AS farm_pr
    FROM perf pf JOIN solar_panel p ON p.panel_id = pf.panel_id
    GROUP BY p.farm_id
),
latest_defect AS (
    SELECT DISTINCT ON (i.panel_id)
           i.panel_id, d.defect_type, d.area_px, d.severity, i.inspected_at
    FROM inspection i
    JOIN defect d ON d.inspection_id = i.inspection_id
    ORDER BY i.panel_id, i.inspected_at DESC, d.area_px DESC
)
SELECT p.panel_id, p.farm_id, f.farm_name, f.city, p.zone, p.row_no, p.col_no,
       p.latitude, p.longitude, p.status,
       ld.defect_type, ld.area_px, ld.severity, ld.inspected_at,
       round(((pf.pr / fp.farm_pr) - 1) * 100, 2) AS rel_performance_pct
FROM solar_panel p
JOIN solar_farm f      ON f.farm_id = p.farm_id
LEFT JOIN latest_defect ld ON ld.panel_id = p.panel_id
LEFT JOIN perf pf      ON pf.panel_id = p.panel_id
LEFT JOIN farm_perf fp ON fp.farm_id = p.farm_id;

-- 2. MATERIALIZED view: the same result, stored on disk (fast to read).
--    Refresh it after new inspections or readings arrive:
--        REFRESH MATERIALIZED VIEW CONCURRENTLY mv_panel_overview;
CREATE MATERIALIZED VIEW mv_panel_overview AS
SELECT * FROM v_panel_overview_live;

CREATE UNIQUE INDEX idx_mv_panel_overview_panel ON mv_panel_overview (panel_id);
CREATE INDEX idx_mv_panel_overview_farm ON mv_panel_overview (farm_id, status);

-- 3. ALERT view: panels that need maintenance (used by the Maintenance page).
--    Severe status OR performing at least 8% below the farm average.
CREATE VIEW v_maintenance_alerts AS
SELECT panel_id, farm_name, city, zone, row_no, col_no, latitude, longitude,
       status, defect_type, area_px, severity, rel_performance_pct
FROM mv_panel_overview
WHERE status = 'severe' OR rel_performance_pct <= -8
ORDER BY CASE severity WHEN 'High' THEN 1 WHEN 'Medium' THEN 2 ELSE 3 END,
         rel_performance_pct;