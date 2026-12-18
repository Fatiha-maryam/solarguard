"""
SolarGuard fake data generator (database side)

Fills the database with:
  - 3 farms and 1000 panels laid out on a grid, with GPS coordinates
  - 90 days of energy and sensor readings per panel
  - one inspection per panel, with image paths and defect results in the
    same format as analyze()
  - a few maintenance records

In the real project the images are real dataset images. The farms, locations,
readings and defects here are SIMULATED. Say this clearly in the report.

Usage (from the project root):
    pip install psycopg2-binary
    python scripts/generate_data.py             # first run
    python scripts/generate_data.py --reset     # wipe everything and regenerate

Connection settings come from environment variables (defaults in brackets):
    DB_HOST [127.0.0.1]  DB_PORT [5433]  DB_NAME [solarguard]
    DB_USER [fatiha_solar]  DB_PASSWORD [asked when you run the script]
"""
import argparse
import getpass
import io
import math
import os
import random
from datetime import date, datetime, time, timedelta, timezone

import psycopg2
from psycopg2.extras import execute_values

SEED = 42
READ_HOURS = [9, 11, 13, 15]            # readings per day (local time)
TZ = timezone(timedelta(hours=5))        # Pakistan time
LAT_STEP = 0.000027                      # about 3 m between rows
LON_STEP = 0.000032                      # about 3 m between columns

# name, city, origin lat, origin lon, rows, cols
FARMS = [
    ("Islamabad Solar Farm", "Islamabad", 33.6844, 73.0479, 25, 14),
    ("Lahore Solar Farm",    "Lahore",    31.5204, 74.3587, 25, 14),
    ("Multan Solar Farm",    "Multan",    30.1575, 71.5249, 20, 15),
]

# type: (min area px, max area px, (min loss, max loss), probability among defects)
DEFECTS = {
    "crack":   (200, 2500, (0.08, 0.15), 0.5),
    "hotspot": (100, 1500, (0.10, 0.20), 0.3),
    "dirt":    (300, 3000, (0.03, 0.06), 0.2),
}
ACTIONS = {"crack": "replace panel", "hotspot": "inspect junction box", "dirt": "clean panel"}


def severity_from_area(area):
    if area < 200:
        return "Low"
    if area <= 1000:
        return "Medium"
    return "High"


def connect():
    password = os.getenv("DB_PASSWORD") or getpass.getpass("Database password: ")
    return psycopg2.connect(
        host=os.getenv("DB_HOST", "127.0.0.1"),
        port=int(os.getenv("DB_PORT", "5433")),
        dbname=os.getenv("DB_NAME", "solarguard"),
        user=os.getenv("DB_USER", "fatiha_solar"),
        password=password,
    )


def build_panels(rng, farm_ids, days):
    """Create panel dicts for every farm, including simulated defects."""
    panels = []
    n = 0
    for idx, (name, city, lat0, lon0, rows, cols) in enumerate(FARMS):
        hot_zone = rng.choice("ABC")   # one zone has more problems (a pattern to find)
        for r in range(rows):
            for c in range(cols):
                n += 1
                zone = "ABC"[min(2, c * 3 // cols)]
                p = {
                    "id": f"P{n:04d}", "farm_idx": idx, "farm_id": farm_ids[idx],
                    "zone": zone, "row": r, "col": c,
                    "lat": round(lat0 + r * LAT_STEP, 7),
                    "lon": round(lon0 + c * LON_STEP, 7),
                    "rated": rng.choice([545, 550, 555]),
                    "install": date(rng.randint(2022, 2025), rng.randint(1, 12), rng.randint(1, 28)),
                    "defect": None,
                }
                if rng.random() < (0.15 if zone == hot_zone else 0.03):
                    dtype = rng.choices(list(DEFECTS), [DEFECTS[k][3] for k in DEFECTS])[0]
                    lo, hi, (l0, l1), _ = DEFECTS[dtype]
                    area = rng.randint(lo, hi)
                    p["defect"] = {
                        "type": dtype, "area": area, "severity": severity_from_area(area),
                        "loss": rng.uniform(l0, l1),
                        "onset": rng.randint(int(days * 0.25), int(days * 0.75)),  # day index
                    }
                if p["defect"] is None:
                    p["status"] = "healthy"
                elif p["defect"]["severity"] == "High":
                    p["status"] = "severe"
                else:
                    p["status"] = "minor"
                panels.append(p)
    return panels


def make_readings(rng, panels, start, days):
    """Return two CSV buffers: energy readings and sensor readings."""
    weather = {f: [rng.uniform(0.9, 1.0) if rng.random() < 0.7 else rng.uniform(0.5, 0.85)
                   for _ in range(days)] for f in range(len(FARMS))}
    ambient = {f: [rng.uniform(8, 20) for _ in range(days)] for f in range(len(FARMS))}
    energy, sensor = io.StringIO(), io.StringIO()
    for p in panels:
        d = p["defect"]
        for day in range(days):
            day_date = start + timedelta(days=day)
            w, amb = weather[p["farm_idx"]][day], ambient[p["farm_idx"]][day]
            faulty = d is not None and day >= d["onset"]
            for h in READ_HOURS:
                ts = datetime.combine(day_date, time(h, 0), TZ).isoformat()
                irr = 1000 * math.sin(math.pi * (h - 6) / 12) * w * rng.uniform(0.97, 1.03)
                temp = amb + irr * 0.025
                if faulty and d["type"] == "hotspot":
                    temp += rng.uniform(6, 12)
                loss = d["loss"] if faulty else 0.0
                power = p["rated"] * irr / 1000 * (1 - 0.0035 * (temp - 25)) * (1 - loss) * rng.uniform(0.98, 1.02)
                volt = 41.5 * (1 - 0.002 * (temp - 25))
                amp = power / volt
                energy.write(f"{p['id']},{ts},{power:.2f},{volt:.2f},{amp:.2f}\n")
                sensor.write(f"{p['id']},{ts},{temp:.2f},{irr:.2f}\n")
    energy.seek(0)
    sensor.seek(0)
    return energy, sensor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reset", action="store_true", help="delete all data first")
    ap.add_argument("--days", type=int, default=90, help="days of readings (default 90)")
    args = ap.parse_args()

    rng = random.Random(SEED)
    conn = connect()
    cur = conn.cursor()

    cur.execute("SELECT count(*) FROM solar_farm")
    if cur.fetchone()[0] > 0:
        if not args.reset:
            print("Database already has data. Run with --reset to wipe and regenerate.")
            return
        cur.execute("TRUNCATE solar_farm, farm_defect_summary, panel_degradation_daily, "
                    "defect_energy_impact, maintenance_priority RESTART IDENTITY CASCADE")
        print("Old data removed.")

    # 1. farms
    farm_ids = []
    for name, city, lat, lon, _, _ in FARMS:
        cur.execute("INSERT INTO solar_farm (farm_name, city, location) "
                    "VALUES (%s, %s, ST_SetSRID(ST_MakePoint(%s, %s), 4326)) RETURNING farm_id",
                    (name, city, lon, lat))
        farm_ids.append(cur.fetchone()[0])

    # 2. panels
    end = date.today()
    start = end - timedelta(days=args.days - 1)
    panels = build_panels(rng, farm_ids, args.days)
    execute_values(
        cur,
        "INSERT INTO solar_panel (panel_id, farm_id, zone, row_no, col_no, rated_power_w, "
        "install_date, status, latitude, longitude, geom) VALUES %s",
        [(p["id"], p["farm_id"], p["zone"], p["row"], p["col"], p["rated"], p["install"],
          p["status"], p["lat"], p["lon"], p["lon"], p["lat"]) for p in panels],
        template="(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s, ST_SetSRID(ST_MakePoint(%s,%s),4326))",
        page_size=2000)

    # 3. energy + sensor readings (COPY is fast)
    energy, sensor = make_readings(rng, panels, start, args.days)
    cur.copy_expert("COPY energy_reading (panel_id, recorded_at, power_w, voltage_v, current_a) "
                    "FROM STDIN WITH (FORMAT csv)", energy)
    cur.copy_expert("COPY sensor_reading (panel_id, recorded_at, temperature_c, irradiance_w_m2) "
                    "FROM STDIN WITH (FORMAT csv)", sensor)

    # 4. inspections (one per panel, in the last 3 days, after any defect started)
    insp_rows = [(p["id"], datetime.combine(end - timedelta(days=rng.randint(0, 2)), time(10, 0), TZ), "EL")
                 for p in panels]
    res = execute_values(cur, "INSERT INTO inspection (panel_id, inspected_at, image_type) VALUES %s "
                              "RETURNING inspection_id, panel_id", insp_rows, page_size=2000, fetch=True)
    insp_of = {panel_id: insp_id for insp_id, panel_id in res}

    # 5. image metadata (paths are relative to the project root)
    execute_values(cur, "INSERT INTO image_metadata (inspection_id, image_path, processed_image_path, width, height) VALUES %s",
                   [(insp_of[p["id"]], f"data/raw/{p['id']}.jpg", f"data/processed/{p['id']}.jpg", 300, 300)
                    for p in panels], page_size=2000)

    # 6. defects (no defect found -> type 'none', area 0, severity 'Low', same as analyze())
    def_rows = [(insp_of[p["id"]], *( (p["defect"]["type"], p["defect"]["area"], p["defect"]["severity"])
                                      if p["defect"] else ("none", 0, "Low") )) for p in panels]
    res = execute_values(cur, "INSERT INTO defect (inspection_id, defect_type, area_px, severity) VALUES %s "
                              "RETURNING defect_id, inspection_id", def_rows, page_size=2000, fetch=True)
    defect_of = {insp_id: defect_id for defect_id, insp_id in res}

    # 7. maintenance: the 8 largest defects get a record
    worst = sorted([p for p in panels if p["defect"]], key=lambda p: -p["defect"]["area"])[:8]
    execute_values(cur, "INSERT INTO maintenance (panel_id, defect_id, maintenance_date, action, status) VALUES %s",
                   [(p["id"], defect_of[insp_of[p["id"]]],
                     end if i >= 5 else None, ACTIONS[p["defect"]["type"]],
                     "in_progress" if i >= 5 else "pending") for i, p in enumerate(worst)])

    conn.commit()

    # summary
    print(f"Done. Data from {start} to {end}.")
    for table in ["solar_farm", "solar_panel", "inspection", "image_metadata", "defect",
                  "energy_reading", "sensor_reading", "maintenance"]:
        cur.execute(f"SELECT count(*) FROM {table}")
        print(f"  {table:15s} {cur.fetchone()[0]:>8}")
    cur.execute("SELECT defect_type, severity, count(*) FROM defect WHERE defect_type <> 'none' "
                "GROUP BY 1, 2 ORDER BY 1, 2")
    print("Defects:", cur.fetchall())
    conn.close()


if __name__ == "__main__":
    main()