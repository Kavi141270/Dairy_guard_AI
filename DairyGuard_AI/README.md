# DairyGuard AI – Intelligent Milk Quality Analysis and Anomaly Detection System

> **Tagline:** Intelligent Milk Quality Monitoring and Anomaly Detection  
> **Academic Project Reference:** *"Applying a Naive Bayes Classifier for Anomaly Detection in the Food Industry – Dairy Industry"*

---

## 📌 Executive Summary

**DairyGuard AI** is a full-stack, production-grade web application engineered for dairy processing plants, milk chilling centers, and quality control laboratories. It leverages an academic **Gaussian Naive Bayes (GaussianNB)** machine learning pipeline to perform non-destructive, rapid screening of raw and chilled milk samples.

The application determines:
1. **Overall Conformance:** Whether a milk batch is **NORMAL** or **ABNORMAL**.
2. **Primary Diagnostic Category:**
   - *Normal Milk*
   - *Spoilage-Related Anomaly* (active bacterial lactic fermentation, souring, high CFU)
   - *Temperature Anomaly* (cold-chain breach, elevated temperature > 6.0 °C)
   - *Possible Adulteration* (water dilution, fat skimming with reconstituted solids/salts, chemical neutralizers)
   - *Composition Anomaly* (subclinical mastitis with elevated SCC, nutritional imbalances)
3. **Multi-Label Co-occurrence:** Detects secondary anomalies (e.g., bacterial proliferation accelerating inside a warm container).
4. **Physico-Chemical Parameter Auditing:** Compares actual measurements against validated regulatory standards (**Codex Alimentarius STAN 206-1999** and **FSSAI** specifications) calibrated specifically for **Cow Milk** and **Buffalo Milk**.
5. **Plain-English Root Cause Explanation:** Explains *why* a sample deviated so that dairy operators and students can understand the biological/chemical cause.
6. **Prescribed Dairy-Industry Corrective Actions:** Actionable HACCP and laboratory follow-up protocols.
7. **Downloadable PDF Reports:** Official publication-grade laboratory reports generated on-the-fly via **ReportLab**.

---

## 🛠️ Technology Stack

| Layer | Technologies Used | Description |
|---|---|---|
| **Frontend** | HTML5, CSS3, JavaScript (ES6+), Bootstrap 5.3, Bootstrap Icons | Responsive dashboard, dairy green/slate theme, mobile-friendly navigation. |
| **Data Visualization** | Chart.js 4.4 | Interactive donut conformance chart and anomaly category distribution bar charts. |
| **Backend** | Python 3.12+, Flask 3.x | RESTful routing, request validation, template rendering, and error handling. |
| **Machine Learning** | Scikit-learn, NumPy, Pandas, Joblib | Continuous Gaussian Naive Bayes classifier, multi-label binary sub-models, StandardScaler. |
| **Database** | SQLite 3 | Relational database storing sample traceability, measurements, predictions, and PDF references. |
| **PDF Generation** | ReportLab 5.x | Generates dynamic 2-page laboratory analysis certificates with custom headers, tables, and pagination. |

---

## 🔬 Academic Machine Learning Architecture

### Why Gaussian Naive Bayes?
In rapid food quality screening, measurements (temperature, pH, titratable acidity, fat %, protein %, density, electrical conductivity) are continuous physical variables. Gaussian Naive Bayes calculates class posterior probabilities using Bayes' Theorem:

$$P(C_k \mid X) = \frac{P(C_k) \prod_{i=1}^n P(x_i \mid C_k)}{P(X)}$$

For each continuous feature $x_i$, the likelihood is modeled via the Gaussian normal distribution:

$$P(x_i \mid C_k) = \frac{1}{\sqrt{2\pi \sigma_{ik}^2}} \exp\left( - \frac{(x_i - \mu_{ik})^2}{2\sigma_{ik}^2} \right)$$

where $\mu_{ik}$ (mean) and $\sigma^2_{ik}$ (variance) are estimated via Maximum Likelihood Estimation from training cohorts.

### Benchmark Model Evaluation Metrics:
- **Total Samples in Benchmark Dataset:** 2,500 samples (stratified 80% train / 20% test)
- **Model Accuracy:** **98.60%**
- **Macro Precision:** **98.48%**
- **Macro Recall:** **98.44%**
- **Macro F1-Score:** **98.45%**
- **Weighted F1-Score:** **98.59%**

---

## 📁 Project Directory Structure

```text
DairyGuard_AI/
├── app.py                      # Flask main entry point and web routes
├── model.py                    # Inference engine, parameter audit, and diagnostic logic
├── train_model.py              # Benchmark dataset generator, GaussianNB training & evaluation
├── database.py                 # SQLite database schema, seeding, queries, and statistics
├── report_generator.py         # ReportLab professional PDF certificate generator
├── requirements.txt            # Python package dependencies
├── test_app.py                 # Automated test suite (10 unit & integration tests)
├── README.md                   # Comprehensive documentation and run guide
├── dataset/
│   ├── milk_quality_dataset.csv # Labelled benchmark dataset (2,500 samples)
│   └── dataset_metadata.json   # Dataset provenance and parameter documentation
├── models/
│   ├── naive_bayes_model.pkl   # Serialized primary GaussianNB classifier
│   ├── scaler.pkl              # Serialized StandardScaler
│   ├── sub_models.pkl          # Serialized multi-label anomaly domain sub-models
│   └── evaluation_metrics.json # Accuracy, precision, recall, confusion matrix
├── templates/
│   ├── base.html               # Base layout (Navbar, footer, flash alerts)
│   ├── index.html              # Home intelligence dashboard with Chart.js charts
│   ├── analyze.html            # Milk sample intake form with 1-click test presets
│   ├── result.html             # Detailed diagnostic result, probabilities & recommendations
│   ├── history.html            # Historical records table with live search and filters
│   ├── model_info.html         # Academic Bayesian formulas, confusion matrix & metrics
│   └── about.html              # Codex & FSSAI dairy standards and lab assay guide
├── static/
│   ├── css/
│   │   └── style.css           # Custom dairy green theme styling
│   ├── js/
│   │   ├── main.js             # General UI helpers and auto-dismissing alerts
│   │   ├── dashboard_charts.js # Chart.js doughnut and bar chart rendering
│   │   └── form_validation.js  # 1-click test presets and dynamic reference hints
│   └── images/
│       └── logo.svg            # DairyGuard AI vector emblem
└── generated_reports/          # Folder storing downloadable PDF analysis reports
```

---

## 🚀 Quick Start Guide (Step-by-Step for Beginners)

### 1. Prerequisites
Ensure you have **Python 3.10+** installed on your system. Check in terminal or PowerShell:
```powershell
python --version
pip --version
```

### 2. Navigate into the Project Folder
Open your terminal or VS Code in the project root:
```powershell
cd "c:\Users\Nagaveena R\Desktop\BDT\DairyGuard_AI"
```

### 3. Install Required Dependencies
Run:
```powershell
pip install -r requirements.txt
```
*(Dependencies installed: `flask`, `scikit-learn`, `pandas`, `numpy`, `reportlab`, `pillow`, `joblib`)*

### 4. (Optional) Retrain or Re-generate Models
The repository includes pre-trained models. If you ever want to re-train the models from scratch:
```powershell
python train_model.py
```

### 5. Run the Automated Test Suite
To confirm all 10 unit and integration tests pass:
```powershell
python test_app.py
```
You should see:
```text
----------------------------------------------------------------------
Ran 10 tests in 0.428s

OK
```

### 6. Start the DairyGuard AI Web Application
Run:
```powershell
python app.py
```
Output:
```text
[*] DairyGuard AI server starting on http://127.0.0.1:5000 ...
 * Serving Flask app 'app'
 * Debug mode: on
 * Running on http://127.0.0.1:5000
```

### 7. Open in Your Browser
Open your browser and navigate to:
👉 **[http://127.0.0.1:5000](http://127.0.0.1:5000)**

---

## 💻 How to Open and Run in VS Code

1. Launch **Visual Studio Code**.
2. Click **File** ➔ **Open Folder...** ➔ Select `DairyGuard_AI`.
3. Open a new terminal inside VS Code: `Ctrl + ~` (or **Terminal** ➔ **New Terminal**).
4. Run:
   ```powershell
   python app.py
   ```
5. Click on the URL `http://127.0.0.1:5000` or press `Ctrl + Click` to open the web dashboard.

---

## 🧪 Testing Scenarios: Normal vs Abnormal Milk Samples

On the **Analyze Sample** page (`/analyze`), you can click any of the **Quick Test Presets** to automatically load typical field test cases:

### Case 1: Standard Conforming Cow Milk (NORMAL)
- **Preset Button:** `🥛 Normal Cow`
- **Values:**
  - Milk Type: `Cow`
  - Temperature: `3.5 °C` (Chilled)
  - pH: `6.66` (Fresh)
  - Acidity: `0.14 %`
  - Fat: `3.85 %`
  - Protein: `3.32 %`
- **Expected Result:**
  - Status: **NORMAL**
  - Primary Anomaly: *Normal Milk*
  - Recommendations: Normal intake and processing approved.

### Case 2: Standard Buffalo Milk (NORMAL)
- **Preset Button:** `🐃 Normal Buffalo`
- **Values:**
  - Milk Type: `Buffalo`
  - Temperature: `3.2 °C`
  - pH: `6.68`
  - Acidity: `0.15 %`
  - Fat: `7.20 %` (Richer fat profile)
  - Protein: `3.90 %`
- **Expected Result:**
  - Status: **NORMAL**
  - Primary Anomaly: *Normal Milk*

### Case 3: Temperature Abuse / Cold-Chain Failure (ABNORMAL)
- **Preset Button:** `🌡️ Temp Abuse`
- **Values:**
  - Milk Type: `Cow`
  - Temperature: `14.8 °C` (Severe violation, storage must be ≤ 6.0 °C)
  - pH: `6.63`
  - Acidity: `0.145 %`
  - Fat: `3.80 %`
  - Protein: `3.30 %`
- **Expected Result:**
  - Status: **ABNORMAL**
  - Primary Anomaly: **Temperature Anomaly**
  - Corrective Actions: Segregate milk; inspect chiller compressors and transit loggers; perform Resazurin viability assay.

### Case 4: Bacterial Spoilage & Acidification (ABNORMAL)
- **Preset Button:** `⚠️ Spoilage / Acidic`
- **Values:**
  - Milk Type: `Cow`
  - Temperature: `9.5 °C`
  - pH: `5.45` (Sour, lactic fermentation)
  - Acidity: `0.260 %` (High developed acidity)
  - Bacterial Count: `980 x10³ CFU/mL` (High microbial load)
- **Expected Result:**
  - Status: **ABNORMAL**
  - Primary Anomaly: **Spoilage-Related Anomaly**
  - Corrective Actions: Clot-on-Boiling (COB) test; inspect farm hygiene and milking equipment sanitation (CIP).

### Case 5: Water Dilution Adulteration (ABNORMAL)
- **Preset Button:** `🧪 Watered / Adulterated`
- **Values:**
  - Milk Type: `Cow`
  - Temperature: `3.8 °C`
  - pH: `6.72`
  - Acidity: `0.110 %`
  - Fat: `2.30 %` (Severely deficient)
  - Protein: `2.35 %` (Deficient)
  - Density: `1.0220 g/cm³` (Far below 1.0280 g/cm³)
- **Expected Result:**
  - Status: **ABNORMAL**
  - Primary Anomaly: **Possible Adulteration**
  - Corrective Actions: Confirmatory Cryoscope testing for Freezing Point Depression (FPD); quarantine shipment.

### Case 6: Composition Defect / Subclinical Mastitis (ABNORMAL)
- **Preset Button:** `🔬 Mastitis / Defect`
- **Values:**
  - Milk Type: `Cow`
  - Somatic Cell Count: `550 x10³ cells/mL` (Healthy is < 200 x10³)
  - Electrical Conductivity: `5.95 mS/cm` (Elevated due to plasma leak)
  - pH: `6.88`
- **Expected Result:**
  - Status: **ABNORMAL**
  - Primary Anomaly: **Composition Anomaly**
  - Corrective Actions: California Mastitis Test (CMT); segregate infected animal quarters; herd veterinary review.

---

## 📄 Downloading Analysis PDF Reports

1. Immediately after submitting an analysis, the **Result Page** displays a prominent green button:  
   **"Download PDF Report"**.
2. Clicking the button downloads an official **ReportLab** generated PDF certificate containing:
   - Official DairyGuard AI branding and sample ID.
   - Traceability info (Supplier, species, date/time).
   - Executive verdict banner (NORMAL in Green / ABNORMAL in Red).
   - Full 10-parameter measurement audit table with exact reference deviations.
   - Gaussian Naive Bayes posterior probability distribution table.
   - Plain-English diagnostic explanations.
   - Prescribed dairy-industry corrective actions and laboratory guidance.
   - Mandatory food safety and regulatory disclaimer.
   - Two-pass `"Page X of Y"` dynamic pagination.
3. You can also re-download any past PDF report anytime from the **Analysis History** page (`/history`).

---

## ⚖️ Food Safety and Scientific Disclaimer

> **IMPORTANT SCIENTIFIC NOTICE:**  
> DairyGuard AI is an academic machine learning decision-support system designed for non-destructive rapid screening. Model predictions represent statistical likelihoods under a continuous Gaussian Naive Bayes model.  
> **Model confidence must never be confused with biological safety certification.**  
> Commercial intake decisions must always be corroborated by official wet-chemistry analytical procedures (e.g. Gerber fat test ISO 1211, Kjeldahl protein ISO 8968, Freezing Point Cryoscope ISO 5764, and microbiological culture).

---

## 📜 License
Developed for academic research and educational demonstration in AI/ML applications in food quality assurance and dairy technology.
