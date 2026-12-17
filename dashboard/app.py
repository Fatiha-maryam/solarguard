import hashlib
import json
import subprocess
import tempfile
from pathlib import Path
from io import BytesIO

import streamlit as st
from PIL import Image

from dashboard.db import (
    read_query,
    get_farms,
    get_panel_overview,
    get_maintenance_alerts,
    get_table_count,
    save_prediction,
    get_prediction_history,
    get_prediction_stats,
)

# ---------------------------------------------------------
# PROJECT PATHS
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

TF_PYTHON = ROOT / "venv-tf" / "Scripts" / "python.exe"
CNN_SCRIPT = ROOT / "scripts" / "predict_pv_multiclass.py"


# ---------------------------------------------------------
# STREAMLIT CONFIGURATION
# ---------------------------------------------------------

st.set_page_config(
    page_title="SolarGuard | Solar Intelligence",
    page_icon="☀️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------
# CUSTOM STYLING
# ---------------------------------------------------------


st.markdown("""
<style>

/* ================= GLOBAL THEME ================= */

.stApp {
    background-color: #0B1120;
    color: #F1F5F9;
}

[data-testid="stAppViewContainer"] {
    background-color: #0B1120;
}

[data-testid="stHeader"] {
    background-color: #111827;
}

[data-testid="stToolbar"] {
    background-color: transparent;
}

.main .block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

/* ================= TEXT VISIBILITY ================= */

h1, h2, h3, h4, h5 {
    color: #F8FAFC !important;
    font-weight: 700;
}

p, li, label, span {
    color: inherit;
}

.stMarkdown p,
.stMarkdown li {
    color: #CBD5E1;
}

.subtitle {
    color: #AAB8CC !important;
    font-size: 16px;
}

.stCaption,
[data-testid="stCaptionContainer"] {
    color: #AAB8CC !important;
}

/* ================= SIDEBAR ================= */

[data-testid="stSidebar"] {
    background-color: #111827;
    border-right: 1px solid #263449;
}

[data-testid="stSidebar"] * {
    color: #E2E8F0;
}

[data-testid="stSidebar"] h1 {
    color: #F8FAFC !important;
}

[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
    color: #AAB8CC !important;
}

[data-testid="stSidebar"] label {
    color: #CBD5E1 !important;
    font-weight: 600;
}

/* ================= BUTTONS ================= */

.stButton > button {
    background-color: #2563EB !important;
    color: #FFFFFF !important;
    border: 1px solid #3B82F6 !important;
    border-radius: 9px;
    min-height: 45px;
    font-weight: 600;
    transition: 0.2s ease;
}

.stButton > button p,
.stButton > button span {
    color: #FFFFFF !important;
}

.stButton > button:hover {
    background-color: #1D4ED8 !important;
    border-color: #60A5FA !important;
    color: #FFFFFF !important;
}

.stButton > button:focus {
    border-color: #93C5FD !important;
    color: #FFFFFF !important;
}

/* ================= INPUTS AND SELECTBOXES ================= */

.stTextInput input,
.stNumberInput input,
.stTextArea textarea {
    background-color: #1E293B !important;
    color: #F8FAFC !important;
    border: 1px solid #475569 !important;
}

[data-baseweb="select"] > div {
    background-color: #1E293B !important;
    color: #F8FAFC !important;
    border-color: #475569 !important;
}

[data-baseweb="select"] input {
    color: #F8FAFC !important;
}

[data-baseweb="popover"],
[data-baseweb="menu"] {
    background-color: #1E293B !important;
}

[data-baseweb="menu"] * {
    color: #F8FAFC !important;
}

/* ================= FILE UPLOADER ================= */

[data-testid="stFileUploader"] {
    background-color: #17243A;
    border: 1px dashed #64748B;
    border-radius: 12px;
    padding: 12px;
}

[data-testid="stFileUploader"] section {
    background-color: #1E293B;
}

[data-testid="stFileUploader"] label,
[data-testid="stFileUploader"] small,
[data-testid="stFileUploader"] span {
    color: #F1F5F9 !important;
}

[data-testid="stFileUploader"] button {
    background-color: #2563EB !important;
    color: #FFFFFF !important;
}

/* ================= METRIC CARDS ================= */

[data-testid="stMetric"] {
    background-color: #17243A;
    border: 1px solid #334155;
    padding: 20px;
    border-radius: 12px;
}

[data-testid="stMetricLabel"] {
    color: #CBD5E1 !important;
}

[data-testid="stMetricValue"] {
    color: #38BDF8 !important;
}

[data-testid="stMetricDelta"] {
    color: #A7F3D0 !important;
}

/* ================= DATAFRAMES AND TABLES ================= */

[data-testid="stDataFrame"],
[data-testid="stTable"] {
    border: 1px solid #334155;
    border-radius: 9px;
}

[data-testid="stDataFrame"] * {
    color: #F1F5F9;
}

/* ================= ALERTS AND STATUS MESSAGES ================= */

[data-testid="stAlert"] {
    border-radius: 10px;
}

[data-testid="stAlert"] p {
    color: inherit !important;
}

/* ================= RADIO BUTTONS ================= */

[data-testid="stRadio"] label {
    color: #E2E8F0 !important;
}

/* ================= DIVIDERS ================= */

hr {
    border-color: #334155 !important;
}

/* ================= CHECKBOXES ================= */

[data-testid="stCheckbox"] label {
    color: #E2E8F0 !important;
}

/* ================= EXPANDERS ================= */

[data-testid="stExpander"] {
    background-color: #17243A;
    border: 1px solid #334155;
    border-radius: 10px;
}

[data-testid="stExpander"] summary {
    color: #F8FAFC !important;
}

/* ================= CHART CONTAINERS ================= */

[data-testid="stVegaLiteChart"],
[data-testid="stArrowVegaLiteChart"] {
    background-color: #17243A;
    border-radius: 10px;
    padding: 10px;
}

</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# SIDEBAR NAVIGATION
# ---------------------------------------------------------

with st.sidebar:
    st.title("☀️ SolarGuard")
    st.caption("Solar Farm Inspection & Intelligence")
    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Overview",
            "Image Inspection",
            "Analytics",
            "Maintenance",
            "Database",
        ],
    )

    st.divider()
    st.caption("SolarGuard | Project Dashboard")
    st.caption("PostgreSQL + PySpark + AI")


# ---------------------------------------------------------
# OVERVIEW PAGE
# ---------------------------------------------------------

def show_overview():

    st.title("Solar Intelligence Overview")

    st.markdown(
        '<p class="subtitle">Monitor solar farms, panel conditions, '
        'inspections and maintenance activity.</p>',
        unsafe_allow_html=True,
    )

    st.warning(
        "Demo Dataset: Operational farm, panel, inspection and "
        "sensor records currently use simulated project data."
    )

    try:
        farms = get_farms()
        panels = get_panel_overview()
        alerts = get_maintenance_alerts()

        total_panels = get_table_count("solar_panel")
        total_inspections = get_table_count("inspection")
        total_defects = get_table_count("defect")
        total_maintenance = get_table_count("maintenance")

        st.success(
            "PostgreSQL database connected successfully."
        )

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Solar Farms", len(farms))
        col2.metric("Total Panels", f"{total_panels:,}")
        col3.metric("Inspections", f"{total_inspections:,}")
        col4.metric("Maintenance Alerts", len(alerts))

        st.divider()

        st.subheader("Farm Locations")

        st.dataframe(
            farms,
            use_container_width=True,
            hide_index=True,
        )

        st.subheader("Panel Status Distribution")

        if "status" in panels.columns:

            status_counts = (
                panels["status"]
                .value_counts()
                .rename_axis("Panel Status")
                .reset_index(name="Panel Count")
            )

            col1, col2 = st.columns([1, 2])

            with col1:
                st.dataframe(
                    status_counts,
                    use_container_width=True,
                    hide_index=True,
                )

            with col2:
                st.bar_chart(
                    status_counts.set_index("Panel Status"),
                    use_container_width=True,
                )

        st.divider()

        st.subheader("Recent Maintenance Alerts")

        if alerts.empty:
            st.info("No maintenance alerts found.")
        else:
            st.dataframe(
                alerts.head(10),
                use_container_width=True,
                hide_index=True,
            )

        st.caption(
            f"Total defect records: {total_defects:,} | "
            f"Maintenance records: {total_maintenance:,}"
        )

    except Exception as error:
        st.error("Unable to load dashboard data.")
        st.exception(error)


# ---------------------------------------------------------
# SVM IMAGE CLASSIFICATION
# ---------------------------------------------------------

def run_svm_prediction(image_path):

    from dip.classifier import classify_image

    return classify_image(image_path)


# ---------------------------------------------------------
# CNN IMAGE CLASSIFICATION
# ---------------------------------------------------------

def run_cnn_prediction(image_path):

    if not TF_PYTHON.exists():
        raise FileNotFoundError(
            f"TensorFlow interpreter not found: {TF_PYTHON}"
        )

    if not CNN_SCRIPT.exists():
        raise FileNotFoundError(
            f"CNN prediction script not found: {CNN_SCRIPT}"
        )

    process = subprocess.run(
        [
            str(TF_PYTHON),
            str(CNN_SCRIPT),
            "--image",
            str(image_path),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )

    if not process.stdout.strip():
        raise RuntimeError(
            "CNN prediction returned no output. "
            f"Details: {process.stderr[-2000:]}"
        )

    try:
        result = json.loads(process.stdout.strip())
    except json.JSONDecodeError as error:
        raise RuntimeError(
            "Could not interpret CNN prediction output. "
            f"Details: {process.stderr[-2000:]}"
        ) from error

    if process.returncode != 0 or not result.get("success"):
        raise RuntimeError(
            result.get("error", "CNN prediction failed.")
        )

    return result


# ---------------------------------------------------------
# IMAGE INSPECTION PAGE
# ---------------------------------------------------------

def show_image_inspection():

    st.title("Solar Panel Image Inspection")

    st.markdown(
        '<p class="subtitle">Upload a solar panel image and '
        'analyze it using the trained SolarGuard AI models.</p>',
        unsafe_allow_html=True,
    )

    st.divider()

    st.subheader("1. Upload Solar Panel Image")

    uploaded_file = st.file_uploader(
        "Choose a solar panel image",
        type=["jpg", "jpeg", "png"],
        help="Supported formats: JPG, JPEG and PNG.",
    )

    if uploaded_file is None:
        st.info(
            "Upload an image to begin solar panel inspection."
        )
        return

    image_bytes = uploaded_file.getvalue()

    # Validate image before prediction
    try:
        with Image.open(BytesIO(image_bytes)) as image:
            image.verify()

        with Image.open(BytesIO(image_bytes)) as image:
            image_format = image.format
            image_size = image.size

    except Exception:
        st.error(
            "The uploaded file is not a valid image. "
            "Please upload a valid JPG, JPEG or PNG file."
        )
        return

    if image_format not in ["JPEG", "PNG"]:
        st.error("Unsupported image format.")
        return

    if len(image_bytes) > 10 * 1024 * 1024:
        st.error("Image size exceeds the 10 MB upload limit.")
        return

    col1, col2 = st.columns([1, 1])

    with col1:
        st.image(
            image_bytes,
            caption=uploaded_file.name,
            use_container_width=True,
        )

    with col2:
        st.markdown("### Image Information")

        st.write("**Filename:**", uploaded_file.name)
        st.write("**Format:**", image_format)
        st.write(
            "**Dimensions:**",
            f"{image_size[0]} × {image_size[1]} pixels",
        )
        st.write(
            "**File size:**",
            f"{len(image_bytes) / 1024:.2f} KB",
        )

    st.divider()

    st.subheader("2. Select AI Classification Model")

    selected_model = st.selectbox(
        "Choose a model",
        [
            "CNN - MobileNetV2 (Six-Class Classification)",
            "SVM - Binary Classification",
        ],
    )

    if selected_model.startswith("CNN"):
        st.info(
            "MobileNetV2 identifies six panel conditions: "
            "Bird-drop, Clean, Dusty, Electrical-damage, "
            "Physical-Damage and Snow-Covered."
        )
    else:
        st.info(
            "SVM classifies an image as Healthy or Defective "
            "using the existing ELPV-trained feature pipeline."
        )

    st.divider()


    # -----------------------------------------------------
    # RUN PREDICTION
    # -----------------------------------------------------

    image_hash = hashlib.sha256(image_bytes).hexdigest()

    prediction_key = f"{image_hash}_{selected_model}"

    if st.session_state.get("prediction_key") != prediction_key:
        st.session_state["prediction_key"] = prediction_key
        st.session_state["prediction_result"] = None
        st.session_state["prediction_model"] = None
        st.session_state["prediction_saved"] = False
        st.session_state["saved_prediction_id"] = None

    if st.button(
        "Run Image Inspection",
        type="primary",
        use_container_width=True,
    ):

        with st.spinner(
            f"Analyzing image using {selected_model.split(' - ')[0]}..."
        ):

            try:
                with tempfile.TemporaryDirectory(
                    prefix="solarguard_upload_"
                ) as temp_dir:

                    suffix = Path(uploaded_file.name).suffix.lower()
                    image_path = Path(temp_dir) / f"uploaded_image{suffix}"
                    image_path.write_bytes(image_bytes)

                    if selected_model.startswith("CNN"):
                        result = run_cnn_prediction(image_path)
                        model_type = "CNN"
                    else:
                        result = run_svm_prediction(image_path)
                        model_type = "SVM"

                if not result or result.get("success") is False:
                    raise ValueError(
                        result.get("error", "The model returned no prediction.")
                    )

                st.session_state["prediction_result"] = result
                st.session_state["prediction_model"] = model_type
                st.session_state["prediction_saved"] = False
                st.session_state["saved_prediction_id"] = None

                st.success("Image analysis completed.")

            except subprocess.TimeoutExpired:
                st.error(
                    "The model took too long to respond. Please try again."
                )

            except Exception as error:
                st.error("Image inspection failed.")
                st.exception(error)

    # -----------------------------------------------------
    # DISPLAY PERSISTENT PREDICTION
    # -----------------------------------------------------

    result = st.session_state.get("prediction_result")
    model_type = st.session_state.get("prediction_model")

    if result is not None:

        st.divider()
        st.subheader("3. Inspection Results")

        if model_type == "CNN":

            col1, col2 = st.columns(2)

            col1.metric(
                "Predicted Condition",
                result["predicted_class"],
            )

            col2.metric(
                "Model Confidence",
                f'{result["confidence"]:.2f}%',
            )

            st.subheader("Class Probability Distribution")

            probabilities = result["probabilities"]

            st.bar_chart(
                probabilities,
                horizontal=True,
            )

            st.dataframe(
                [
                    {
                        "Panel Condition": name,
                        "Model Score (%)": score,
                    }
                    for name, score in probabilities.items()
                ],
                use_container_width=True,
                hide_index=True,
            )

        else:

            col1, col2 = st.columns(2)

            col1.metric(
                "Predicted Condition",
                result["label"],
            )

            col2.metric(
                "SVM Decision Score",
                f'{result["decision_score"]:.4f}',
            )

            st.metric(
                "Extracted Features",
                result["feature_count"],
            )

            st.caption(
                "The SVM decision score is a classification "
                "margin, not a probability or confidence percentage."
            )

        st.divider()

        st.caption(
            "AI predictions are model outputs and should be "
            "reviewed by a qualified inspector before "
            "maintenance or operational decisions."
        )

        # -------------------------------------------------
        # SAVE PREDICTION TO DATABASE
        # -------------------------------------------------

        if st.session_state.get("prediction_saved"):
            st.success(
                f"Prediction saved successfully. "
                f"Database ID: {st.session_state['saved_prediction_id']}"
            )

        else:
            if st.button(
                "Save Prediction to Database",
                type="secondary",
                use_container_width=True,
            ):

                try:
                    if model_type == "CNN":
                        prediction_id = save_prediction(
                            image_name=uploaded_file.name,
                            model_name="CNN",
                            predicted_class=result["predicted_class"],
                            confidence_pct=result["confidence"],
                            probabilities=result["probabilities"],
                        )

                    else:
                        predicted_class = (
                            "Healthy"
                            if result["label"] == "Healthy"
                            else "Defective"
                        )

                        prediction_id = save_prediction(
                            image_name=uploaded_file.name,
                            model_name="SVM",
                            predicted_class=predicted_class,
                            decision_score=result["decision_score"],
                            feature_count=result["feature_count"],
                        )

                    st.session_state["prediction_saved"] = True
                    st.session_state["saved_prediction_id"] = prediction_id

                    st.success(
                        f"Prediction saved successfully. "
                        f"Database ID: {prediction_id}"
                    )

                except Exception as error:
                    st.error("Could not save prediction to PostgreSQL.")
                    st.exception(error)

# ---------------------------------------------------------


# ---------------------------------------------------------
# ANALYTICS PAGE
# ---------------------------------------------------------

def show_analytics():
    st.title("Solar Analytics")
    st.caption("AI inspection insights and PySpark-generated performance analytics.")

    # ---------------------------------------------------------
    # AI MODEL PREDICTION ANALYTICS
    # ---------------------------------------------------------

    st.header("AI Model Prediction Analytics")

    try:
        prediction_stats = get_prediction_stats()
        prediction_history = get_prediction_history(limit=100)

        cnn_count = int(
            prediction_stats.loc[
                prediction_stats["model_name"] == "CNN",
                "total_predictions"
            ].sum()
        )

        svm_count = int(
            prediction_stats.loc[
                prediction_stats["model_name"] == "SVM",
                "total_predictions"
            ].sum()
        )

        total_predictions = cnn_count + svm_count

        col1, col2, col3 = st.columns(3)
        col1.metric("Total AI Predictions", f"{total_predictions:,}")
        col2.metric("CNN Predictions", f"{cnn_count:,}")
        col3.metric("SVM Predictions", f"{svm_count:,}")

        st.subheader("Prediction Distribution by Class")

        if not prediction_history.empty:
            class_distribution = (
                prediction_history.groupby("predicted_class")
                .size()
                .reset_index(name="prediction_count")
                .set_index("predicted_class")
            )
            st.bar_chart(class_distribution)

            st.subheader("Recent Prediction History")

            model_filter = st.selectbox(
                "Filter by AI model",
                ["All Models", "CNN", "SVM"],
                key="prediction_model_filter"
            )

            filtered_history = prediction_history.copy()

            if model_filter != "All Models":
                filtered_history = filtered_history[
                    filtered_history["model_name"] == model_filter
                ]

            st.dataframe(
                filtered_history,
                use_container_width=True,
                hide_index=True
            )
        else:
            st.info("No saved AI predictions are available yet.")

    except Exception as error:
        st.error("Unable to load AI prediction analytics.")
        st.exception(error)

    st.divider()

    # ---------------------------------------------------------
    # EXISTING PYSPARK ANALYTICS
    # ---------------------------------------------------------

    try:
        defects = read_query("""
            SELECT f.farm_name, s.zone, s.defect_type,
                   s.defect_count, s.affected_panels, s.avg_severity
            FROM farm_defect_summary s
            JOIN solar_farm f ON f.farm_id = s.farm_id
            ORDER BY f.farm_name, s.defect_count DESC;
        """)

        degradation = read_query("""
            SELECT reading_date, AVG(degradation_pct) AS avg_degradation_pct
            FROM panel_degradation_daily
            GROUP BY reading_date
            ORDER BY reading_date;
        """)

        energy = read_query("""
            SELECT defect_type,
                   COUNT(*) AS affected_records,
                   AVG(estimated_loss_pct) AS avg_estimated_loss_pct
            FROM defect_energy_impact
            GROUP BY defect_type
            ORDER BY affected_records DESC;
        """)

        col1, col2, col3 = st.columns(3)
        col1.metric("Defect Records", f"{int(defects['defect_count'].sum()):,}" if not defects.empty else "0")
        col2.metric("Affected Panels", f"{int(defects['affected_panels'].sum()):,}" if not defects.empty else "0")
        col3.metric("Energy Impact Records", f"{len(energy):,}")

        st.subheader("Defect Distribution")
        if not defects.empty:
            defect_chart = (
                defects.groupby("defect_type", as_index=False)["defect_count"]
                .sum()
                .set_index("defect_type")
            )
            st.bar_chart(defect_chart)
            st.dataframe(defects, use_container_width=True, hide_index=True)
        else:
            st.info("No defect summary records are available.")

        st.divider()
        st.subheader("Panel Degradation Trend")
        if not degradation.empty:
            st.line_chart(
                degradation.set_index("reading_date")[["avg_degradation_pct"]]
            )
        else:
            st.info("No degradation records are available.")

        st.divider()
        st.subheader("Estimated Energy Impact by Defect")
        st.caption("These are analytical estimates, not proof that a defect caused the measured energy loss.")
        if not energy.empty:
            st.dataframe(energy, use_container_width=True, hide_index=True)
            st.bar_chart(
                energy.set_index("defect_type")[["avg_estimated_loss_pct"]]
            )
        else:
            st.info("No energy impact records are available.")

    except Exception as error:
        st.error("Unable to load analytics. Check that the PySpark output tables exist.")
        st.exception(error)


# ---------------------------------------------------------
# MAINTENANCE PAGE
# ---------------------------------------------------------

def show_maintenance():
    st.title("Maintenance Management")
    st.caption("Review maintenance alerts and prioritize panel servicing.")

    try:
        priorities = read_query("""
            SELECT mp.panel_id, f.farm_name, p.zone,
                   mp.latest_severity, mp.degradation_pct,
                   mp.priority_score, mp.priority_level,
                   mp.generated_at
            FROM maintenance_priority mp
            JOIN solar_farm f ON f.farm_id = mp.farm_id
            JOIN solar_panel p ON p.panel_id = mp.panel_id
            ORDER BY mp.priority_score DESC;
        """)

        alerts = get_maintenance_alerts()

        records = read_query("""
            SELECT maintenance_id, panel_id, maintenance_date,
                   action, status
            FROM maintenance
            ORDER BY maintenance_date DESC
            LIMIT 100;
        """)

        col1, col2, col3 = st.columns(3)
        col1.metric("Priority Cases", f"{len(priorities):,}")
        col2.metric("Maintenance Alerts", f"{len(alerts):,}")
        col3.metric(
            "Pending Tasks",
            f"{int(records['status'].astype(str).str.lower().eq('pending').sum()):,}"
            if not records.empty else "0"
        )

        st.subheader("Prioritized Maintenance Queue")
        if not priorities.empty:
            st.dataframe(priorities, use_container_width=True, hide_index=True)
        else:
            st.info("No maintenance priority records are available.")

        st.divider()
        st.subheader("Current Maintenance Alerts")
        if not alerts.empty:
            st.dataframe(alerts, use_container_width=True, hide_index=True)
        else:
            st.success("No maintenance alerts currently reported.")

        st.divider()
        st.subheader("Maintenance History")
        if not records.empty:
            st.dataframe(records, use_container_width=True, hide_index=True)
        else:
            st.info("No maintenance history records are available.")

    except Exception as error:
        st.error("Unable to load maintenance information.")
        st.exception(error)


# ---------------------------------------------------------
# DATABASE EXPLORER PAGE
# ---------------------------------------------------------

def show_database():
    st.title("Database Explorer")
    st.caption("Read-only overview of the SolarGuard PostgreSQL database.")

    tables = [
        "solar_farm",
        "solar_panel",
        "inspection",
        "defect",
        "maintenance",
        "energy_reading",
        "sensor_reading",
        "farm_defect_summary",
        "panel_degradation_daily",
        "defect_energy_impact",
        "maintenance_priority",
        "image_analysis",
        "model_prediction_history",
    ]

    try:
        counts = []
        for table in tables:
            try:
                counts.append({
                    "Table": table,
                    "Records": get_table_count(table),
                    "Status": "Available",
                })
            except Exception as table_error:
                counts.append({
                    "Table": table,
                    "Records": None,
                    "Status": "Unavailable",
                })

        count_df = __import__("pandas").DataFrame(counts)
        available = sum(row["Status"] == "Available" for row in counts)
        total_records = sum(row["Records"] or 0 for row in counts)

        col1, col2, col3 = st.columns(3)
        col1.metric("Database Tables", len(tables))
        col2.metric("Available Tables", available)
        col3.metric("Total Records", f"{total_records:,}")

        st.subheader("Table Record Counts")
        st.dataframe(count_df, use_container_width=True, hide_index=True)

        st.caption(
            "This explorer uses read-only queries. It does not insert, update, "
            "or delete database records."
        )

    except Exception as error:
        st.error("Unable to retrieve database information.")
        st.exception(error)


# PAGE ROUTING
# ---------------------------------------------------------

if page == "Overview":

    show_overview()

elif page == "Image Inspection":

    show_image_inspection()

elif page == "Analytics":

    show_analytics()

elif page == "Maintenance":

    show_maintenance()

elif page == "Database":

    show_database()
