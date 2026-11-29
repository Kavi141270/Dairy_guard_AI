"""
database.py - SQLite Database Storage and Operations for DairyGuard AI
---------------------------------------------------------------------
Handles all persistent data operations:
1. Initializes the SQLite schema.
2. Seeds realistic baseline historical samples if empty (so dashboard charts show real data right away).
3. Saves sample records, measurements, predictions, explanations, and PDF paths.
4. Provides queries for dashboard analytics, history search/filtering, and sample deletion.
"""

import os
import sys
import json
import sqlite3
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)
DB_PATH = os.path.join(BASE_DIR, "dairyguard.db")


def get_db_connection():
    """Returns a connection to the SQLite database with row factory enabled."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Initializes tables and seeds initial historical samples if database is empty."""
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS samples (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        sample_id TEXT UNIQUE NOT NULL,
        supplier_name TEXT NOT NULL,
        collection_date TEXT NOT NULL,
        milk_type TEXT NOT NULL,
        temperature REAL NOT NULL,
        ph REAL NOT NULL,
        acidity REAL NOT NULL,
        fat REAL NOT NULL,
        protein REAL NOT NULL,
        lactose REAL,
        density REAL,
        conductivity REAL,
        somatic_cell_count REAL,
        bacterial_count REAL,
        overall_status TEXT NOT NULL,
        primary_anomaly TEXT NOT NULL,
        secondary_anomalies TEXT,
        confidence_score REAL NOT NULL,
        class_probabilities TEXT,
        audit_results TEXT,
        corrective_actions TEXT,
        pdf_filename TEXT,
        created_at TEXT NOT NULL
    );
    """)

    cursor.execute("CREATE INDEX IF NOT EXISTS idx_sample_id ON samples(sample_id);")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_status ON samples(overall_status);")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_primary_anomaly ON samples(primary_anomaly);")

    conn.commit()

    # Check if empty; if so, populate representative baseline demonstration records
    cursor.execute("SELECT COUNT(*) FROM samples;")
    count = cursor.fetchone()[0]
    if count == 0:
        seed_baseline_records(conn)

    conn.close()


def seed_baseline_records(conn):
    """
    Seeds initial realistic samples into the database so the user's dashboard
    has real interactive charts and history immediately on first launch.
    """
    from model import predictor

    sample_seed_data = [
        {
            "sample_id": "DG-2026-101",
            "supplier_name": "Green Valley Dairy Farms",
            "collection_date": "2026-11-24 07:30",
            "milk_type": "Cow",
            "temperature": 3.4,
            "ph": 6.66,
            "acidity": 0.14,
            "fat": 3.85,
            "protein": 3.32,
            "lactose": 4.75,
            "density": 1.0308,
            "conductivity": 4.62,
            "somatic_cell_count": 115.0,
            "bacterial_count": 35.0
        },
        {
            "sample_id": "DG-2026-102",
            "supplier_name": "Highland Buffalo Co-op",
            "collection_date": "2026-11-24 08:15",
            "milk_type": "Buffalo",
            "temperature": 3.2,
            "ph": 6.69,
            "acidity": 0.15,
            "fat": 7.30,
            "protein": 3.92,
            "lactose": 5.10,
            "density": 1.0326,
            "conductivity": 4.40,
            "somatic_cell_count": 95.0,
            "bacterial_count": 42.0
        },
        {
            "sample_id": "DG-2026-103",
            "supplier_name": "Sunrise Chilling Depot",
            "collection_date": "2026-11-24 09:40",
            "milk_type": "Cow",
            "temperature": 13.8,
            "ph": 6.62,
            "acidity": 0.145,
            "fat": 3.80,
            "protein": 3.28,
            "lactose": 4.65,
            "density": 1.0301,
            "conductivity": 4.70,
            "somatic_cell_count": 130.0,
            "bacterial_count": 110.0
        },
        {
            "sample_id": "DG-2026-104",
            "supplier_name": "Meadowland Bulk Milk Tanker 4",
            "collection_date": "2026-11-24 11:20",
            "milk_type": "Cow",
            "temperature": 8.5,
            "ph": 5.60,
            "acidity": 0.235,
            "fat": 3.75,
            "protein": 3.22,
            "lactose": 4.30,
            "density": 1.0295,
            "conductivity": 5.30,
            "somatic_cell_count": 260.0,
            "bacterial_count": 920.0
        },
        {
            "sample_id": "DG-2026-105",
            "supplier_name": "Alpha Vendor Direct",
            "collection_date": "2026-11-25 06:10",
            "milk_type": "Cow",
            "temperature": 4.0,
            "ph": 6.72,
            "acidity": 0.110,
            "fat": 2.50,
            "protein": 2.45,
            "lactose": 3.50,
            "density": 1.0225,
            "conductivity": 3.60,
            "somatic_cell_count": 110.0,
            "bacterial_count": 55.0
        },
        {
            "sample_id": "DG-2026-106",
            "supplier_name": "Riverbend Pastoral Herd 12",
            "collection_date": "2026-11-25 07:50",
            "milk_type": "Cow",
            "temperature": 3.5,
            "ph": 6.88,
            "acidity": 0.135,
            "fat": 3.35,
            "protein": 3.10,
            "lactose": 4.20,
            "density": 1.0288,
            "conductivity": 5.90,
            "somatic_cell_count": 520.0,
            "bacterial_count": 140.0
        },
        {
            "sample_id": "DG-2026-107",
            "supplier_name": "Blue Sky Pure Buffalo",
            "collection_date": "2026-11-25 08:30",
            "milk_type": "Buffalo",
            "temperature": 3.1,
            "ph": 6.67,
            "acidity": 0.152,
            "fat": 7.15,
            "protein": 3.88,
            "lactose": 5.02,
            "density": 1.0324,
            "conductivity": 4.45,
            "somatic_cell_count": 105.0,
            "bacterial_count": 30.0
        }
    ]

    cursor = conn.cursor()
    for s in sample_seed_data:
        pred_res = predictor.predict(s)
        cursor.execute("""
            INSERT INTO samples (
                sample_id, supplier_name, collection_date, milk_type,
                temperature, ph, acidity, fat, protein, lactose, density,
                conductivity, somatic_cell_count, bacterial_count,
                overall_status, primary_anomaly, secondary_anomalies,
                confidence_score, class_probabilities, audit_results,
                corrective_actions, pdf_filename, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            s["sample_id"],
            s["supplier_name"],
            s["collection_date"],
            s["milk_type"],
            pred_res["measurements"]["temperature"],
            pred_res["measurements"]["ph"],
            pred_res["measurements"]["acidity"],
            pred_res["measurements"]["fat"],
            pred_res["measurements"]["protein"],
            pred_res["measurements"]["lactose"],
            pred_res["measurements"]["density"],
            pred_res["measurements"]["conductivity"],
            pred_res["measurements"]["somatic_cell_count"],
            pred_res["measurements"]["bacterial_count"],
            pred_res["overall_status"],
            pred_res["primary_anomaly"],
            json.dumps(pred_res["secondary_anomalies"]),
            pred_res["confidence"],
            json.dumps(pred_res["class_probabilities"]),
            json.dumps(pred_res["audit_results"]),
            json.dumps(pred_res["corrective_actions"]),
            f"{s['sample_id']}.pdf",
            datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ))
    conn.commit()
    print("[✓] Initial baseline samples seeded into database.")


def save_sample_analysis(form_data: dict, prediction_result: dict, pdf_filename: str = None) -> int:
    """
    Saves a completed milk sample analysis into the database.
    Returns the integer primary key id.
    """
    conn = get_db_connection()
    cursor = conn.cursor()

    sample_id = form_data.get("sample_id", "").strip()
    if not sample_id:
        sample_id = f"DG-{datetime.now().strftime('%Y%m%d-%H%M%S')}"

    supplier_name = form_data.get("supplier_name", "Unknown Supplier").strip()
    collection_date = form_data.get("collection_date", datetime.now().strftime("%Y-%m-%d %H:%M"))
    milk_type = prediction_result.get("milk_type", "Cow")
    m = prediction_result["measurements"]

    cursor.execute("""
        INSERT INTO samples (
            sample_id, supplier_name, collection_date, milk_type,
            temperature, ph, acidity, fat, protein, lactose, density,
            conductivity, somatic_cell_count, bacterial_count,
            overall_status, primary_anomaly, secondary_anomalies,
            confidence_score, class_probabilities, audit_results,
            corrective_actions, pdf_filename, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        sample_id,
        supplier_name,
        collection_date,
        milk_type,
        m["temperature"],
        m["ph"],
        m["acidity"],
        m["fat"],
        m["protein"],
        m.get("lactose"),
        m.get("density"),
        m.get("conductivity"),
        m.get("somatic_cell_count"),
        m.get("bacterial_count"),
        prediction_result["overall_status"],
        prediction_result["primary_anomaly"],
        json.dumps(prediction_result.get("secondary_anomalies", [])),
        prediction_result["confidence"],
        json.dumps(prediction_result.get("class_probabilities", {})),
        json.dumps(prediction_result.get("audit_results", [])),
        json.dumps(prediction_result.get("corrective_actions", [])),
        pdf_filename or f"{sample_id}.pdf",
        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ))

    inserted_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return inserted_id


def get_sample_by_id(sample_id: str):
    """
    Fetches a single sample record by sample_id, deserializing JSON structures.
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM samples WHERE sample_id = ?;", (sample_id,))
    row = cursor.fetchone()
    conn.close()

    if not row:
        return None

    sample_dict = dict(row)
    try:
        sample_dict["secondary_anomalies"] = json.loads(sample_dict.get("secondary_anomalies") or "[]")
    except Exception:
        sample_dict["secondary_anomalies"] = []

    try:
        sample_dict["class_probabilities"] = json.loads(sample_dict.get("class_probabilities") or "{}")
    except Exception:
        sample_dict["class_probabilities"] = {}

    try:
        sample_dict["audit_results"] = json.loads(sample_dict.get("audit_results") or "[]")
    except Exception:
        sample_dict["audit_results"] = []

    try:
        sample_dict["corrective_actions"] = json.loads(sample_dict.get("corrective_actions") or "[]")
    except Exception:
        sample_dict["corrective_actions"] = []

    return sample_dict


def get_all_samples(search_query: str = None, status_filter: str = None, anomaly_filter: str = None, milk_type_filter: str = None):
    """
    Queries samples with optional search criteria and filters.
    """
    conn = get_db_connection()
    cursor = conn.cursor()

    query = "SELECT * FROM samples WHERE 1=1"
    params = []

    if search_query:
        query += " AND (sample_id LIKE ? OR supplier_name LIKE ?)"
        like_str = f"%{search_query.strip()}%"
        params.extend([like_str, like_str])

    if status_filter and status_filter.upper() != "ALL":
        query += " AND overall_status = ?"
        params.append(status_filter.upper())

    if anomaly_filter and anomaly_filter != "ALL":
        query += " AND primary_anomaly = ?"
        params.append(anomaly_filter)

    if milk_type_filter and milk_type_filter != "ALL":
        query += " AND milk_type = ?"
        params.append(milk_type_filter)

    query += " ORDER BY id DESC"

    cursor.execute(query, params)
    rows = cursor.fetchall()
    conn.close()

    results = []
    for r in rows:
        item = dict(r)
        try:
            item["secondary_anomalies"] = json.loads(item.get("secondary_anomalies") or "[]")
        except Exception:
            item["secondary_anomalies"] = []
        try:
            item["audit_results"] = json.loads(item.get("audit_results") or "[]")
        except Exception:
            item["audit_results"] = []
        try:
            item["corrective_actions"] = json.loads(item.get("corrective_actions") or "[]")
        except Exception:
            item["corrective_actions"] = []
        results.append(item)

    return results


def delete_sample_by_id(sample_id: str) -> bool:
    """Deletes a sample by sample_id and removes its associated PDF."""
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT pdf_filename FROM samples WHERE sample_id = ?;", (sample_id,))
    row = cursor.fetchone()

    if not row:
        conn.close()
        return False

    pdf_filename = row[0]
    cursor.execute("DELETE FROM samples WHERE sample_id = ?;", (sample_id,))
    conn.commit()
    conn.close()

    # Also clean up generated PDF file if it exists
    if pdf_filename:
        pdf_path = os.path.join(BASE_DIR, "generated_reports", pdf_filename)
        if os.path.exists(pdf_path):
            try:
                os.remove(pdf_path)
            except Exception as e:
                print(f"[!] Could not remove PDF file: {e}")

    return True


def get_dashboard_statistics() -> dict:
    """
    Computes real-time statistics from the SQLite database:
    - Total samples
    - Normal vs abnormal counts
    - Anomaly category breakdowns
    - Recent 5 analysis records
    - Percentages for Chart.js
    """
    conn = get_db_connection()
    cursor = conn.cursor()

    cursor.execute("SELECT COUNT(*) FROM samples;")
    total_samples = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM samples WHERE overall_status = 'NORMAL';")
    normal_samples = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM samples WHERE overall_status = 'ABNORMAL';")
    abnormal_samples = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM samples WHERE primary_anomaly = 'Spoilage-Related Anomaly';")
    spoilage_anomalies = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM samples WHERE primary_anomaly = 'Temperature Anomaly';")
    temp_anomalies = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM samples WHERE primary_anomaly = 'Possible Adulteration';")
    adulteration_anomalies = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM samples WHERE primary_anomaly = 'Composition Anomaly';")
    composition_anomalies = cursor.fetchone()[0]

    # Fetch recent 5 samples
    cursor.execute("SELECT * FROM samples ORDER BY id DESC LIMIT 5;")
    recent_rows = cursor.fetchall()
    conn.close()

    recent_samples = []
    for r in recent_rows:
        item = dict(r)
        try:
            item["secondary_anomalies"] = json.loads(item.get("secondary_anomalies") or "[]")
        except Exception:
            item["secondary_anomalies"] = []
        recent_samples.append(item)

    normal_pct = round((normal_samples / total_samples * 100), 1) if total_samples > 0 else 0
    abnormal_pct = round((abnormal_samples / total_samples * 100), 1) if total_samples > 0 else 0

    return {
        "total_samples": total_samples,
        "normal_samples": normal_samples,
        "abnormal_samples": abnormal_samples,
        "normal_percentage": normal_pct,
        "abnormal_percentage": abnormal_pct,
        "spoilage_anomalies": spoilage_anomalies,
        "temperature_anomalies": temp_anomalies,
        "adulteration_anomalies": adulteration_anomalies,
        "composition_anomalies": composition_anomalies,
        "recent_samples": recent_samples,
        "chart_data": {
            "normal_vs_abnormal": {
                "labels": ["Normal Milk", "Abnormal Milk"],
                "data": [normal_samples, abnormal_samples],
                "colors": ["#10b981", "#ef4444"]
            },
            "anomaly_breakdown": {
                "labels": ["Spoilage", "Temperature", "Adulteration", "Composition"],
                "data": [spoilage_anomalies, temp_anomalies, adulteration_anomalies, composition_anomalies],
                "colors": ["#f59e0b", "#3b82f6", "#ec4899", "#8b5cf6"]
            }
        }
    }


if __name__ == "__main__":
    init_db()
    stats = get_dashboard_statistics()
    print("[✓] Database initialized. Dashboard stats:", stats)
