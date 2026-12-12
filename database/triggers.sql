-- SolarGuard trigger: keep solar_panel.status in sync with new defect results.
-- After any defect row is inserted, look at ALL defects of that inspection and
-- set the panel status to the worst one:
--   any real defect with severity High   -> 'severe'
--   any other real defect                -> 'minor'
--   only 'none' rows                     -> 'healthy'

CREATE OR REPLACE FUNCTION fn_set_panel_status()
RETURNS TRIGGER
LANGUAGE plpgsql
AS $$
DECLARE
    v_panel_id TEXT;
    v_status   TEXT;
BEGIN
    SELECT panel_id INTO v_panel_id
    FROM inspection
    WHERE inspection_id = NEW.inspection_id;

    SELECT CASE
             WHEN bool_or(defect_type <> 'none' AND severity = 'High') THEN 'severe'
             WHEN bool_or(defect_type <> 'none')                       THEN 'minor'
             ELSE 'healthy'
           END
    INTO v_status
    FROM defect
    WHERE inspection_id = NEW.inspection_id;

    UPDATE solar_panel SET status = v_status WHERE panel_id = v_panel_id;
    RETURN NEW;
END;
$$;

DROP TRIGGER IF EXISTS trg_defect_set_status ON defect;
CREATE TRIGGER trg_defect_set_status
AFTER INSERT ON defect
FOR EACH ROW
EXECUTE FUNCTION fn_set_panel_status();