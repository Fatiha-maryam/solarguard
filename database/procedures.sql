-- SolarGuard stored procedure: "Mark fixed" button on the Maintenance page.
-- Everything inside runs as ONE transaction: if any step fails, nothing changes.
--
--   CALL mark_panel_fixed('P0055', 'replace panel');

CREATE OR REPLACE PROCEDURE mark_panel_fixed(
    p_panel_id TEXT,
    p_action   TEXT DEFAULT 'repair'
)
LANGUAGE plpgsql
AS $$
DECLARE
    v_defect_id INT;
BEGIN
    -- 1. the panel must exist
    IF NOT EXISTS (SELECT 1 FROM solar_panel WHERE panel_id = p_panel_id) THEN
        RAISE EXCEPTION 'Panel % does not exist', p_panel_id;
    END IF;

    -- 2. find the panel's latest real defect (if any)
    SELECT d.defect_id INTO v_defect_id
    FROM defect d
    JOIN inspection i ON i.inspection_id = d.inspection_id
    WHERE i.panel_id = p_panel_id AND d.defect_type <> 'none'
    ORDER BY i.inspected_at DESC, d.defect_id DESC
    LIMIT 1;

    -- 3. close open maintenance records; if there was none, log a finished one
    UPDATE maintenance
    SET status = 'done', maintenance_date = CURRENT_DATE
    WHERE panel_id = p_panel_id AND status IN ('pending', 'in_progress');

    IF NOT FOUND THEN
        INSERT INTO maintenance (panel_id, defect_id, maintenance_date, action, status)
        VALUES (p_panel_id, v_defect_id, CURRENT_DATE, p_action, 'done');
    END IF;

    -- 4. the panel is healthy again
    UPDATE solar_panel SET status = 'healthy' WHERE panel_id = p_panel_id;
END;
$$;