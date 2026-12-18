# SolarGuard
## An Intelligent Solar Panel Inspection, Monitoring and Performance Analytics Platform

---

# 1. Project Overview

SolarGuard is an intelligent solar panel inspection and monitoring platform that combines Digital Image Processing (DIP), Artificial Intelligence, PostgreSQL/PostGIS, Apache Spark, and Streamlit.

The system is designed to identify solar panel defects, maintain inspection records, monitor panel performance, analyze energy impact, and prioritize maintenance activities.

Instead of simply identifying a panel as healthy or defective, SolarGuard supports two classification approaches:

- **CNN – MobileNetV2:** Six-class classification of solar panel conditions.
- **SVM:** Binary classification into Healthy and Defective.

The platform also stores predictions in PostgreSQL and uses Apache Spark to generate analytical results that can be displayed through the dashboard.

## 1.1 Main Objectives

1. Detect solar panel defects using AI-based image classification.
2. Identify different categories of solar panel conditions.
3. Store inspection and prediction records in a centralized database.
4. Monitor solar panel degradation over time.
5. Analyze the relationship between defects and energy production.
6. Prioritize panels that require maintenance.
7. Provide an interactive dashboard for inspection and analytics.

---

# 2. Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.10.11 | Main programming language |
| TensorFlow 2.15.1 | CNN model development and prediction |
| MobileNetV2 | Six-class image classification |
| Scikit-learn | SVM classification |
| OpenCV / Image Processing | Image processing operations |
| PostgreSQL 16 | Relational database |
| PostGIS | Geographic and spatial data support |
| Docker | Database containerization |
| PySpark 4.2.1 | Large-scale data processing and analytics |
| Java 21 | Runtime required by the Spark environment |
| JDBC PostgreSQL Driver 42.7.4 | Spark-to-PostgreSQL connectivity |
| Streamlit | Interactive web dashboard |
| Pandas | Data manipulation and analysis |
| Git and Git LFS | Version control and model-file management |

---

# 3. System Architecture

SolarGuard consists of five major layers.

## 3.1 Image Inspection and AI Layer

This layer accepts a solar panel image and processes it using the selected classification model.

**CNN – MobileNetV2**

Classifies images into six categories:

1. Bird-drop
2. Clean
3. Dusty
4. Electrical-damage
5. Physical-Damage
6. Snow-Covered

The model produces a predicted class and class probabilities/confidence information.

**SVM – Binary Classification**

Uses extracted image features to classify an image as:

- Healthy
- Defective

The SVM model uses an 8,116-feature representation and provides a decision score.

## 3.2 Digital Image Processing Layer

The DIP component provides image-processing functionality and supports the inspection workflow.

The existing SVM pipeline uses image features such as:

- Histogram of Oriented Gradients (HOG)
- Local Binary Patterns (LBP)
- Statistical image features

The original ELPV dataset was used in the binary-classification experimentation.

The separate PV Panel Defect Dataset was used for six-class CNN experimentation.

## 3.3 Database Layer

PostgreSQL stores the project's operational information, including:

- Solar farms
- Solar panels
- Inspections
- Image metadata
- Defect records
- Energy readings
- Sensor readings
- Maintenance records
- AI prediction history
- Spark analytics outputs

PostGIS provides spatial support for geographic information associated with farms and panels.

## 3.4 Big Data Analytics Layer

Apache Spark reads operational data from PostgreSQL, performs analytics, and writes the resulting datasets back into PostgreSQL.

The four analytics jobs are:

1. Farm Defect Summary
2. Panel Degradation Analysis
3. Defect Energy Impact
4. Maintenance Priority

## 3.5 Dashboard Layer

Streamlit provides the user interface.

It brings together image inspection, AI predictions, analytics, maintenance information, and database exploration.

---

# 4. AI Models

## 4.1 CNN – MobileNetV2

**Purpose:** Multiclass solar panel classification.

The model is based on MobileNetV2, a convolutional neural network architecture suitable for image classification.

The project uses transfer learning and fine-tuning.

Known training configuration:

| Parameter | Value |
|---|---|
| Architecture | MobileNetV2 |
| Input image size | 160 × 160 |
| Batch size | 8 |
| Training epochs | 20 |
| Framework | TensorFlow 2.15.1 |
| Environment | Separate TensorFlow virtual environment |

The model achieved approximately 94.73% validation accuracy during the recorded training experiment.

This is validation accuracy, not a guarantee of equivalent real-world performance.

Model file:

`models/pv_multiclass_mobilenetv2_best.keras`

## 4.2 SVM – Binary Classification

**Purpose:** Binary solar panel classification.

The SVM model classifies solar panel images as:

- Healthy
- Defective

Feature extraction uses:

- HOG
- LBP
- Statistical features

Total extracted feature count: 8,116.

The project also experimented with SVM hyperparameter tuning and class weighting to improve classification performance.

The SVM model is separate from the CNN model and uses a different prediction pipeline.

## 4.3 Why Two Models?

The two models provide different classification capabilities.

| Feature | CNN | SVM |
|---|---|---|
| Classification | Multiclass | Binary |
| Output | Six classes | Healthy / Defective |
| Model type | Deep learning | Traditional machine learning |
| Framework | TensorFlow | Scikit-learn |
| Confidence/probabilities | Class probabilities | Decision score |
| Input | Solar panel image | Extracted image features |

The dashboard allows the user to select the model before performing image inspection.

---

# 5. Database Architecture

## 5.1 Database Configuration

| Setting | Value |
|---|---|
| Database | solarguard |
| Database user | fatiha_solar |
| Database server | PostgreSQL |
| Docker container | solarguard_db |
| Host port | 5433 |
| Container port | 5432 |
| Database image | postgis/postgis:16-3.4 |

The database password is configured through the environment and must not be committed to GitHub.

## 5.2 Main Database Tables

### solar_farm

Stores solar farm information.

Includes farm identifiers, city information, and geographic location.

### solar_panel

Stores individual solar panel records.

Includes:

- Panel ID
- Farm relationship
- Zone
- Row and column
- Latitude and longitude
- Spatial geometry
- Panel status

### inspection

Stores inspection records for solar panels.

Supports inspection types such as:

- Electroluminescence (EL)
- Thermal
- Visual

### image_metadata

Stores metadata associated with inspection images.

### defect

Stores detected panel defects.

Known defect categories include:

- Crack
- Hotspot
- Dirt
- None

Severity categories include:

- Low
- Medium
- High

### energy_reading

Stores solar panel energy readings and is partitioned by time.

### sensor_reading

Stores sensor measurements used for monitoring and analysis.

### maintenance

Stores maintenance activities and their status.

### image_analysis

Stores DIP-related image analysis results.

### model_prediction_history

Stores AI model predictions.

Important fields include:

- prediction_id
- image_name
- model_name
- predicted_class
- confidence_pct
- probabilities
- decision_score
- feature_count
- created_at

CNN predictions can store confidence and class probabilities.

SVM predictions store decision scores and feature counts. A null CNN confidence value for an SVM prediction is expected.

## 5.3 Analytics Output Tables

Spark writes its results into four PostgreSQL tables:

| Table | Purpose |
|---|---|
| farm_defect_summary | Farm-level defect summaries |
| panel_degradation_daily | Daily panel degradation analysis |
| defect_energy_impact | Analysis of defect impact on energy |
| maintenance_priority | Prioritized maintenance information |

## 5.4 Views and Database Objects

The schema also includes:

- `v_panel_overview_live`
- `mv_panel_overview`
- `v_maintenance_alerts`

Additional database functionality includes:

- `trg_defect_set_status` trigger
- `mark_panel_fixed` stored procedure

The trigger updates panel status based on defect information, while the procedure supports marking a panel as fixed.

---

# 6. Apache Spark Analytics

The analytics pipeline is implemented in the `analytics` directory.

## 6.1 Analytics Files

| File | Responsibility |
|---|---|
| common.py | Shared analytics functionality |
| spark_session.py | Spark session and JDBC configuration |
| farm_defects.py | Farm defect summary |
| degradation.py | Panel degradation analysis |
| energy_impact.py | Defect energy impact analysis |
| maintenance_priority.py | Maintenance prioritization |
| run_all.py | Executes all analytics jobs |
| test_spark_connection.py | Spark connection testing |

## 6.2 Job Execution Order

The `run_all.py` file executes the jobs in this order:

1. `farm_defects.run(spark)`
2. `degradation.run(spark)`
3. `energy_impact.run(spark)`
4. `maintenance_priority.run(spark)`

## 6.3 Verified Analytics Output

During the latest successful full pipeline execution, the following records were generated:

| Output table | Records |
|---|---:|
| farm_defect_summary | 19 |
| panel_degradation_daily | 90,000 |
| defect_energy_impact | 55 |
| maintenance_priority | 55 |

Terminal confirmation:

`All Spark jobs finished.`

---

# 7. Streamlit Dashboard

The dashboard is implemented in:

`dashboard/app.py`

Database helper functions are implemented in:

`dashboard/db.py`

The dashboard has five main pages.

## 7.1 Overview

Provides a high-level summary of the SolarGuard system.

It presents the main operational information and monitoring indicators.

## 7.2 Image Inspection

Allows users to:

1. Select an image.
2. Choose an AI classification model.
3. Run the selected model.
4. View the prediction.
5. Review classification information.
6. Save the prediction to PostgreSQL.

Available models:

- CNN – MobileNetV2 (Six-Class Classification)
- SVM – Binary Classification

## 7.3 Analytics

Displays analytical information from the database and Spark outputs.

It also presents AI prediction statistics and prediction history.

## 7.4 Maintenance

Provides maintenance-related information, including:

- Priority cases
- Maintenance alerts
- Pending maintenance tasks
- Prioritized maintenance queue
- Panel and farm information
- Defect severity
- Degradation percentage
- Priority scores
- Maintenance history

## 7.5 Database

Provides database exploration functionality.

It allows users to inspect the available database information, including the AI prediction history table.

---

# 8. Project Folder Structure

The major project components are organized as follows:

```text
SolarGuard-integrated/
│
├── analytics/
│   ├── common.py
│   ├── spark_session.py
│   ├── farm_defects.py
│   ├── degradation.py
│   ├── energy_impact.py
│   ├── maintenance_priority.py
│   ├── run_all.py
│   └── test_spark_connection.py
│
├── dashboard/
│   ├── app.py
│   └── db.py
│
├── database/
│   ├── schema.sql
│   └── prediction_repository.py
│
├── dip/
│   ├── analyzer.py
│   ├── segmentation.py
│   └── severity.py
│
├── models/
│   ├── pv_multiclass_mobilenetv2_best.keras
│   └── svm.joblib
│
├── data/
│   ├── raw/
│   └── processed/
│
├── scripts/
│   ├── train_pv_multiclass.py
│   └── predict_pv_multiclass.py
│
├── docker-compose.yml
├── .gitattributes
├── .gitignore
└── README.md
```

This is a logical overview of the major components, not a verified exhaustive listing of every file in the repository.

---

# 9. Python Environments

SolarGuard uses two Python environments because TensorFlow and the main application have different dependency requirements.

## 9.1 Main Environment

Environment directory:

`venv`

Python version:

`3.10.11`

Used for:

- Streamlit dashboard
- PostgreSQL connectivity
- Pandas
- Scikit-learn
- PySpark
- Database operations
- SVM inference

## 9.2 TensorFlow Environment

Environment directory:

`venv-tf`

TensorFlow version:

`2.15.1`

Used for:

- CNN training
- CNN prediction
- TensorFlow model operations

**Important:** Do not install or upgrade TensorFlow dependencies in the main environment just to run the dashboard. Keep the environments separate.

---

# 10. How to Run SolarGuard

These instructions are for the Windows PowerShell development setup.

## Step 1: Open the project

Open PowerShell and navigate to the project folder:

```powershell
cd C:\Users\umnas\Desktop\SolarGuard-integrated
```

## Step 2: Start Docker

Make sure Docker Desktop is running.

Start the PostgreSQL container:

```powershell
docker start solarguard_db
```

Verify the container:

```powershell
docker ps --filter "name=solarguard_db"
```

It should show the database container as running.

If this is a fresh setup and the container does not exist, use the project's Docker Compose configuration:

```powershell
docker compose up -d db
```

## Step 3: Configure the database password

For the existing Docker container, retrieve the configured password into the current PowerShell session:

```powershell
$passwordEntry = docker inspect solarguard_db --format '{{range .Config.Env}}{{println .}}{{end}}' |
    Where-Object { $_ -match '^POSTGRES_PASSWORD=' } |
    Select-Object -First 1

if ($passwordEntry) {
    $env:DB_PASSWORD = $passwordEntry -replace '^POSTGRES_PASSWORD=', ''
    Write-Host "Database password configured."
}
else {
    Write-Host "Database password not found."
}
```

Do not share or commit the actual password.

For a fresh installation, configure `DB_PASSWORD` according to the database credentials in the project's Docker Compose configuration.

## Step 4: Activate the main environment

```powershell
.\venv\Scripts\Activate.ps1
```

Alternatively, run commands using the environment's Python executable directly:

```powershell
.\venv\Scripts\python.exe
```

## Step 5: Run the dashboard

Execute:

```powershell
.\venv\Scripts\python.exe -m streamlit run dashboard/app.py --server.port 8502
```

Open the dashboard in your browser:

http://localhost:8502

The dashboard should display the five main sections:

1. Overview
2. Image Inspection
3. Analytics
4. Maintenance
5. Database

## Step 6: Run CNN predictions

The TensorFlow environment is used for CNN operations.

Activate it when needed:

```powershell
.\venv-tf\Scripts\Activate.ps1
```

Check TensorFlow:

```powershell
python -c "import tensorflow as tf; print(tf.__version__)"
```

Expected version:

`2.15.1`

The CNN prediction can also be run using the project's prediction script, for example:

```powershell
python scripts/predict_pv_multiclass.py --image "path\to\your\image.jpg"
```

## Step 7: Run the Spark analytics pipeline

Return to the project root.

Configure the PostgreSQL JDBC driver:

```powershell
$env:SPARK_JDBC_JAR = "C:\Users\umnas\.solarguard\drivers\postgresql-42.7.4.jar"
```

The JDBC JAR must exist on the computer. Each teammate should configure their own local path.

Make sure the main environment's Python executable is used:

```powershell
.\venv\Scripts\python.exe .\analytics\run_all.py
```

Successful execution should display the record counts for all four output tables and:

`All Spark jobs finished.`

**Note:** Java 21 is configured for the tested Spark setup. The Java installation path may be different on another computer.

---

# 11. How to Verify the Database

To access PostgreSQL:

```powershell
docker exec -it solarguard_db psql -U fatiha_solar -d solarguard
```

Check the main tables:

```sql
\dt
```

Check AI prediction history:

```sql
SELECT
    prediction_id,
    image_name,
    model_name,
    predicted_class,
    confidence_pct,
    decision_score,
    created_at
FROM model_prediction_history
ORDER BY prediction_id DESC;
```

Check Spark output counts:

```sql
SELECT 'farm_defect_summary' AS table_name, COUNT(*) AS total_records
FROM farm_defect_summary

UNION ALL

SELECT 'panel_degradation_daily', COUNT(*)
FROM panel_degradation_daily

UNION ALL

SELECT 'defect_energy_impact', COUNT(*)
FROM defect_energy_impact

UNION ALL

SELECT 'maintenance_priority', COUNT(*)
FROM maintenance_priority;
```

Exit PostgreSQL:

```sql
\q
```

---

# 12. How to Access the Project from Another Computer

The teammate should first clone the correct branch:

```powershell
git clone -b feature/database-analytics https://github.com/Fatiha-maryam/solarguard.git

cd solarguard
```

Install Git LFS and download the model files:

```powershell
git lfs install
git lfs pull
```

Then:

1. Install Python 3.10.11.
2. Install Docker Desktop.
3. Install Java 21.
4. Install Git and Git LFS.
5. Configure the PostgreSQL environment variables.
6. Create the Python environments.
7. Install the project's dependencies from its dependency files, if provided.
8. Configure the PostgreSQL JDBC JAR path.
9. Start the database.
10. Run the dashboard.

Each computer needs its own local environments, Docker database, JDBC driver, and environment variables.

The teammate should not copy your local `venv` or `venv-tf` folders. These should be created independently.

---

# 13. Common Problems and Solutions

## Problem 1: Database password missing

Message:

`Set DB_PASSWORD first`

Solution: Configure `$env:DB_PASSWORD` in the current PowerShell session.

## Problem 2: PostgreSQL JDBC driver missing

Message:

`ClassNotFoundException: org.postgresql.Driver`

Solution:

```powershell
$env:SPARK_JDBC_JAR = "C:\Users\umnas\.solarguard\drivers\postgresql-42.7.4.jar"
```

Verify that the JAR exists.

## Problem 3: TensorFlow not found

Message:

`ModuleNotFoundError: No module named 'tensorflow'`

Solution: Activate `venv-tf` and use that environment for CNN operations.

## Problem 4: Database container is stopped

Solution:

```powershell
docker start solarguard_db
```

## Problem 5: CNN model file missing

Solution:

```powershell
git lfs pull
```

Check that the model file exists inside `models`.

## Problem 6: Spark Hadoop warnings

Warnings about missing `winutils.exe` or the native Hadoop library may appear on Windows.

In the verified SolarGuard execution, these warnings did not prevent the analytics jobs from completing.

---

# 14. Verified Project Testing

The following tests have been performed during project integration:

| Test | Result |
|---|---|
| PostgreSQL database connection | Passed |
| Database schema and views | Passed |
| CNN prediction | Passed |
| SVM prediction | Passed |
| Prediction history persistence | Passed |
| Dashboard Overview | Passed |
| Dashboard Image Inspection | Passed |
| Dashboard Analytics | Passed |
| Dashboard Maintenance | Passed |
| Dashboard Database | Passed |
| Full Spark analytics pipeline | Passed |
| Python compileall check | Passed |
| Database helper imports | Passed |
| Git branch synchronization | Passed |
| Git LFS synchronization | Passed |

The latest successful Spark execution produced:

- 19 farm defect summary records
- 90,000 panel degradation records
- 55 defect energy impact records
- 55 maintenance priority records

---

# 15. Final Project Workflow

The complete intended workflow is:

1. User opens the SolarGuard dashboard.
2. User selects an image for inspection.
3. User chooses CNN or SVM.
4. The selected AI model processes the image.
5. The predicted class is displayed.
6. The prediction is stored in PostgreSQL.
7. Inspection and operational data remain available in the database.
8. Spark reads the relevant database tables.
9. Spark performs farm, degradation, energy impact, and maintenance analytics.
10. Results are written back into PostgreSQL.
11. The Streamlit dashboard displays the available analytical and maintenance information.

---

# 16. Final Notes

SolarGuard integrates computer vision, machine learning, relational database management, spatial data, big data processing, and interactive visualization.

The project has two complementary AI classification approaches, a centralized PostgreSQL database, four Spark analytics jobs, and a five-page Streamlit dashboard.

The latest integration tests confirm that the dashboard, model predictions, prediction history, and complete Spark analytics pipeline have been exercised successfully.

Before final submission, the team should:

- Review untracked local files.
- Verify the final GitHub repository contains every required source file.
- Keep model files synchronized through Git LFS.
- Finalize installation and dependency documentation.
- Capture final dashboard screenshots.
- Prepare the project demonstration and viva presentation.

**Project repository:**  
https://github.com/Fatiha-maryam/solarguard

**Dashboard:**  
http://localhost:8502
