-- Demo / test for the trigger and the stored procedure (for screenshots).
-- Run each block separately (select it, then Ctrl+Enter).

-- ===== TRIGGER =====
-- 1. status before
SELECT panel_id, status FROM solar_panel WHERE panel_id = 'P0001';

-- 2. a new inspection finds a High severity crack (same as analyze() output)
WITH i AS (
    INSERT INTO inspection (panel_id, image_type) VALUES ('P0001', 'EL') RETURNING inspection_id
)
INSERT INTO defect (inspection_id, defect_type, area_px, severity)
SELECT inspection_id, 'crack', 1500, 'High' FROM i;

-- 3. status after: the trigger changed it to 'severe' by itself
SELECT panel_id, status FROM solar_panel WHERE panel_id = 'P0001';

-- ===== STORED PROCEDURE =====
CALL mark_panel_fixed('P0001', 'replace panel');

SELECT panel_id, status FROM solar_panel WHERE panel_id = 'P0001';   -- healthy
SELECT * FROM maintenance WHERE panel_id = 'P0001';                  -- new 'done' row

-- Error case: unknown panel (shows the error message)
CALL mark_panel_fixed('P9999');

-- ===== TRANSACTION (all or nothing) =====
SELECT count(*) AS severe_before FROM solar_panel WHERE status = 'severe';

DO $$
DECLARE v TEXT;
BEGIN
    SELECT panel_id INTO v FROM solar_panel WHERE status = 'severe' LIMIT 1;
    CALL mark_panel_fixed(v);          -- works
    CALL mark_panel_fixed('P9999');    -- fails, so the whole block is rolled back
END $$;

SELECT count(*) AS severe_after FROM solar_panel WHERE status = 'severe';  -- same number as before