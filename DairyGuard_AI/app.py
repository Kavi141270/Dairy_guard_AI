"""
app.py - DairyGuard AI Flask Web Application
--------------------------------------------
Main application entry point. Coordinates:
- Web dashboard routes
- Sample input ingestion and form validation
- Real-time Gaussian Naive Bayes anomaly classification
- Dynamic ReportLab PDF report generation and download
- SQLite analysis history search, filtering, and record management
- Academic ML performance metrics and explainability dashboard
"""

import os
import sys
import json
from datetime import datetime

# Ensure project root is in sys.path regardless of execution directory
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    flash,
    send_file,
    jsonify,
    abort
)

from database import (
    init_db,
    save_sample_analysis,
    get_sample_by_id,
    get_all_samples,
    delete_sample_by_id,
    get_dashboard_statistics
)
from model import predictor
from report_generator import generate_pdf_report
from train_model import train_and_evaluate_models

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPORTS_DIR = os.path.join(BASE_DIR, "generated_reports")
os.makedirs(REPORTS_DIR, exist_ok=True)

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "dairyguard-ai-secret-key-2026-secure-salt")

# Initialize database schema and baseline records upon startup
with app.app_context():
    init_db()


@app.route("/")
def index():
    """Home Dashboard with real-time analytics from SQLite database."""
    stats = get_dashboard_statistics()
    return render_template("index.html", stats=stats)


@app.route("/analyze", methods=["GET", "POST"])
def analyze_sample():
    """
    Milk sample quality input form.
    GET: Displays the input form with preset testing buttons.
    POST: Validates inputs, executes Gaussian Naive Bayes prediction,
          generates PDF report, saves to SQLite, and redirects to results.
    """
    if request.method == "POST":
        sample_id = request.form.get("sample_id", "").strip()
        supplier_name = request.form.get("supplier_name", "").strip()
        collection_date = request.form.get("collection_date", "").strip()
        milk_type = request.form.get("milk_type", "Cow").strip()

        # Generate sample_id if omitted
        if not sample_id:
            sample_id = f"DG-{datetime.now().strftime('%Y%m%d-%H%M%S')}"

        if not supplier_name:
            supplier_name = "Independent Dairy Farm"

        if not collection_date:
            collection_date = datetime.now().strftime("%Y-%m-%d %H:%M")

        # Basic numeric validation
        try:
            temp = float(request.form.get("temperature", 4.0))
            ph = float(request.form.get("ph", 6.65))
            acidity = float(request.form.get("acidity", 0.14))
            fat = float(request.form.get("fat", 3.8))
            protein = float(request.form.get("protein", 3.3))
        except (ValueError, TypeError):
            flash("Invalid input values. Please enter valid numerical values for core measurements.", "error")
            return redirect(url_for("analyze_sample"))

        # Optional fields
        lactose_raw = request.form.get("lactose")
        density_raw = request.form.get("density")
        cond_raw = request.form.get("conductivity")
        scc_raw = request.form.get("somatic_cell_count")
        bact_raw = request.form.get("bacterial_count")

        form_data = {
            "sample_id": sample_id,
            "supplier_name": supplier_name,
            "collection_date": collection_date,
            "milk_type": milk_type,
            "temperature": temp,
            "ph": ph,
            "acidity": acidity,
            "fat": fat,
            "protein": protein,
            "lactose": float(lactose_raw) if lactose_raw not in [None, ""] else None,
            "density": float(density_raw) if density_raw not in [None, ""] else None,
            "conductivity": float(cond_raw) if cond_raw not in [None, ""] else None,
            "somatic_cell_count": float(scc_raw) if scc_raw not in [None, ""] else None,
            "bacterial_count": float(bact_raw) if bact_raw not in [None, ""] else None
        }

        # Run Machine Learning Diagnostic Pipeline
        prediction_result = predictor.predict(form_data)

        # Prepare payload for PDF report generation
        pdf_filename = f"{sample_id}.pdf"
        report_payload = {
            "sample_id": sample_id,
            "supplier_name": supplier_name,
            "collection_date": collection_date,
            "milk_type": milk_type,
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "overall_status": prediction_result["overall_status"],
            "primary_anomaly": prediction_result["primary_anomaly"],
            "secondary_anomalies": prediction_result["secondary_anomalies"],
            "confidence_score": prediction_result["confidence"],
            "class_probabilities": prediction_result["class_probabilities"],
            "audit_results": prediction_result["audit_results"],
            "corrective_actions": prediction_result["corrective_actions"]
        }

        # Generate official PDF report
        try:
            generate_pdf_report(report_payload, output_filename=pdf_filename)
        except Exception as e:
            print(f"[!] Warning: PDF generation failed during intake: {e}")

        # Persist analysis in SQLite database
        try:
            save_sample_analysis(form_data, prediction_result, pdf_filename=pdf_filename)
            flash(f"Milk sample {sample_id} analyzed successfully!", "success")
        except Exception as e:
            flash(f"Analysis completed, but error saving to database: {e}", "warning")

        return redirect(url_for("view_result", sample_id=sample_id))

    return render_template("analyze.html")


@app.route("/result/<sample_id>")
def view_result(sample_id):
    """Detailed diagnosis and result page for a specific sample."""
    sample = get_sample_by_id(sample_id)
    if not sample:
        flash(f"Sample record '{sample_id}' not found.", "error")
        return redirect(url_for("history"))

    return render_template("result.html", sample=sample)


@app.route("/history")
def history():
    """Analysis history page with multi-parameter search and filters."""
    search_query = request.args.get("search", "").strip()
    status_filter = request.args.get("status", "ALL")
    anomaly_filter = request.args.get("anomaly", "ALL")
    milk_type_filter = request.args.get("milk_type", "ALL")

    samples = get_all_samples(
        search_query=search_query if search_query else None,
        status_filter=status_filter if status_filter != "ALL" else None,
        anomaly_filter=anomaly_filter if anomaly_filter != "ALL" else None,
        milk_type_filter=milk_type_filter if milk_type_filter != "ALL" else None
    )

    return render_template(
        "history.html",
        samples=samples,
        search_query=search_query,
        status_filter=status_filter,
        anomaly_filter=anomaly_filter,
        milk_type_filter=milk_type_filter
    )


@app.route("/download-report/<sample_id>")
def download_report(sample_id):
    """Downloads the official generated PDF report for a given sample."""
    sample = get_sample_by_id(sample_id)
    if not sample:
        flash(f"Sample record '{sample_id}' does not exist.", "error")
        return redirect(url_for("history"))

    pdf_filename = sample.get("pdf_filename") or f"{sample_id}.pdf"
    pdf_path = os.path.join(REPORTS_DIR, pdf_filename)

    # If PDF does not exist on disk, generate it on demand
    if not os.path.exists(pdf_path):
        try:
            generate_pdf_report(sample, output_filename=pdf_filename)
        except Exception as e:
            flash(f"Error generating PDF report on demand: {e}", "error")
            return redirect(url_for("view_result", sample_id=sample_id))

    return send_file(
        pdf_path,
        as_attachment=True,
        download_name=f"DairyGuard_Report_{sample_id}.pdf",
        mimetype="application/pdf"
    )


@app.route("/delete-sample/<sample_id>", methods=["POST"])
def delete_sample(sample_id):
    """Deletes a sample record and its associated PDF."""
    success = delete_sample_by_id(sample_id)
    if success:
        flash(f"Sample '{sample_id}' and associated reports were permanently deleted.", "success")
    else:
        flash(f"Could not delete sample '{sample_id}'. Record not found.", "error")
    return redirect(url_for("history"))


@app.route("/model-info")
def model_info():
    """Academic page detailing Naive Bayes mathematics, confusion matrix, and metrics."""
    metrics = predictor.get_evaluation_metrics()
    return render_template("model_info.html", metrics=metrics)


@app.route("/retrain-model", methods=["POST"])
def retrain_model_route():
    """Triggers dataset re-generation and model retraining."""
    try:
        train_and_evaluate_models()
        predictor.load_artifacts()
        flash("Gaussian Naive Bayes model retrained and evaluated successfully!", "success")
    except Exception as e:
        flash(f"Error retraining model: {e}", "error")
    return redirect(url_for("model_info"))


@app.route("/about")
def about():
    """Reference guide for milk quality standards, legal limits, and lab assays."""
    return render_template("about.html")


@app.route("/api/dashboard-data")
def api_dashboard_data():
    """JSON API endpoint for dashboard statistics and Chart.js integration."""
    return jsonify(get_dashboard_statistics())


@app.errorhandler(404)
def page_not_found(e):
    return render_template("base.html", content_override="""
        <div class="text-center py-5">
            <h1 class="display-4 fw-bold text-dark">404</h1>
            <p class="text-muted">The requested page or sample record could not be found.</p>
            <a href="/" class="btn btn-dairy-primary">Return to Dashboard</a>
        </div>
    """), 404


@app.errorhandler(500)
def server_error(e):
    return render_template("base.html", content_override="""
        <div class="text-center py-5">
            <h1 class="display-4 fw-bold text-danger">500</h1>
            <p class="text-muted">An internal server error occurred while processing the analysis.</p>
            <a href="/" class="btn btn-dairy-primary">Return to Dashboard</a>
        </div>
    """), 500


if __name__ == "__main__":
    # Ensure database is initialized
    init_db()
    print("[*] DairyGuard AI server starting on http://127.0.0.1:5000 ...")
    app.run(debug=True, host="127.0.0.1", port=5000)
