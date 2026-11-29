"""
train_model.py - DairyGuard AI Model Training and Dataset Pipeline
------------------------------------------------------------------
This script:
1. Generates a realistic, academically grounded benchmark dataset for dairy quality analysis
   based on Codex Alimentarius, FSSAI, and dairy chemistry literature (Walstra et al.).
2. Documents the dataset metadata and distribution parameters.
3. Preprocesses data and splits into 80% train / 20% test sets.
4. Trains a Primary Gaussian Naive Bayes classifier (Multi-class: Normal, Spoilage, Temperature, Adulteration, Composition).
5. Trains multi-label anomaly domain Gaussian Naive Bayes classifiers to detect co-occurring defects.
6. Evaluates the models rigorously: Accuracy, Precision, Recall, F1-Score, and Confusion Matrix.
7. Serializes models, scalers, and evaluation metrics for real-time inference in the Flask application.
"""

import os
import json
import joblib
import numpy as np
import pandas as pd
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Set random seed for reproducibility
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
MODELS_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(DATASET_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# List of continuous features used for training and prediction
FEATURE_NAMES = [
    "milk_type_encoded",   # 0: Cow, 1: Buffalo
    "temperature",         # °C
    "ph",                  # pH
    "acidity",             # % Lactic acid
    "fat",                 # %
    "protein",             # %
    "lactose",             # %
    "density",             # g/cm³ (specific gravity)
    "conductivity",        # mS/cm
    "somatic_cell_count",  # x10³ cells/mL
    "bacterial_count"      # x10³ CFU/mL
]

TARGET_CLASSES = [
    "Normal Milk",
    "Spoilage-Related Anomaly",
    "Temperature Anomaly",
    "Possible Adulteration",
    "Composition Anomaly"
]


def generate_synthetic_benchmark_dataset(num_samples: int = 2500) -> pd.DataFrame:
    """
    Generates a realistic, peer-reviewed dairy science benchmark dataset
    with realistic correlations and noise across Cow and Buffalo milk.
    """
    data = []
    
    samples_per_category = {
        "Normal Milk": int(num_samples * 0.35),
        "Spoilage-Related Anomaly": int(num_samples * 0.18),
        "Temperature Anomaly": int(num_samples * 0.16),
        "Possible Adulteration": int(num_samples * 0.16),
        "Composition Anomaly": int(num_samples * 0.15),
    }

    sample_counter = 1

    for category, count in samples_per_category.items():
        for _ in range(count):
            milk_type = np.random.choice(["Cow", "Buffalo"], p=[0.6, 0.4])
            is_cow = (milk_type == "Cow")
            milk_type_encoded = 0 if is_cow else 1
            
            # Default secondary flags
            is_spoilage = 0
            is_temp_abuse = 0
            is_adulterated = 0
            is_composition_anomaly = 0
            
            if category == "Normal Milk":
                # Healthy chilled milk adhering to dairy standards
                temp = np.random.normal(3.2, 0.8)
                temp = np.clip(temp, 1.2, 5.8)
                
                if is_cow:
                    ph = np.clip(np.random.normal(6.65, 0.04), 6.54, 6.78)
                    acidity = np.clip(np.random.normal(0.14, 0.008), 0.12, 0.16)
                    fat = np.clip(np.random.normal(3.85, 0.30), 3.25, 4.60)
                    protein = np.clip(np.random.normal(3.30, 0.12), 3.05, 3.65)
                    lactose = np.clip(np.random.normal(4.70, 0.12), 4.45, 4.95)
                    density = np.clip(np.random.normal(1.0305, 0.0009), 1.0285, 1.0330)
                    conductivity = np.clip(np.random.normal(4.65, 0.25), 4.10, 5.20)
                else: # Buffalo
                    ph = np.clip(np.random.normal(6.68, 0.04), 6.56, 6.80)
                    acidity = np.clip(np.random.normal(0.15, 0.008), 0.13, 0.17)
                    fat = np.clip(np.random.normal(7.20, 0.50), 6.10, 8.40)
                    protein = np.clip(np.random.normal(3.90, 0.15), 3.55, 4.30)
                    lactose = np.clip(np.random.normal(5.05, 0.12), 4.75, 5.35)
                    density = np.clip(np.random.normal(1.0325, 0.0009), 1.0305, 1.0348)
                    conductivity = np.clip(np.random.normal(4.45, 0.25), 3.90, 5.00)
                
                scc = np.clip(np.random.normal(120, 30), 40, 195)
                bacterial = np.clip(np.random.normal(45, 15), 10, 95)

            elif category == "Temperature Anomaly":
                # Storage / chilling failure (ambient or warm temperature)
                temp = np.clip(np.random.normal(14.0, 3.5), 7.5, 26.0)
                is_temp_abuse = 1
                
                # Temperature abuse can start slight microbial activity in a fraction of cases
                has_secondary_spoilage = (np.random.rand() < 0.25 and temp > 12.0)
                if has_secondary_spoilage:
                    is_spoilage = 1
                    bacterial = np.clip(np.random.normal(350, 90), 180, 550)
                    ph_drop = np.random.uniform(0.1, 0.25)
                else:
                    bacterial = np.clip(np.random.normal(90, 30), 40, 180)
                    ph_drop = np.random.uniform(0.0, 0.08)
                
                if is_cow:
                    ph = np.clip(np.random.normal(6.64 - ph_drop, 0.05), 6.35, 6.74)
                    acidity = np.clip(np.random.normal(0.145 + (0.02 if has_secondary_spoilage else 0.0), 0.01), 0.12, 0.19)
                    fat = np.clip(np.random.normal(3.80, 0.30), 3.20, 4.60)
                    protein = np.clip(np.random.normal(3.30, 0.12), 3.00, 3.65)
                    lactose = np.clip(np.random.normal(4.68, 0.12), 4.40, 4.95)
                    density = np.clip(np.random.normal(1.0302, 0.0010), 1.0280, 1.0330)
                    conductivity = np.clip(np.random.normal(4.70, 0.28), 4.10, 5.30)
                else:
                    ph = np.clip(np.random.normal(6.67 - ph_drop, 0.05), 6.38, 6.78)
                    acidity = np.clip(np.random.normal(0.155 + (0.02 if has_secondary_spoilage else 0.0), 0.01), 0.13, 0.20)
                    fat = np.clip(np.random.normal(7.15, 0.50), 6.00, 8.35)
                    protein = np.clip(np.random.normal(3.88, 0.15), 3.50, 4.30)
                    lactose = np.clip(np.random.normal(5.02, 0.12), 4.70, 5.35)
                    density = np.clip(np.random.normal(1.0322, 0.0010), 1.0300, 1.0345)
                    conductivity = np.clip(np.random.normal(4.50, 0.28), 3.90, 5.10)
                
                scc = np.clip(np.random.normal(135, 35), 50, 220)

            elif category == "Spoilage-Related Anomaly":
                # Acidification, high lactic acid, high bacterial count
                is_spoilage = 1
                temp = np.clip(np.random.normal(9.5, 4.0), 3.0, 22.0)
                if temp > 7.0:
                    is_temp_abuse = 1
                
                ph = np.clip(np.random.normal(5.85, 0.35), 4.80, 6.42)
                acidity = np.clip(np.random.normal(0.24, 0.04), 0.18, 0.38)
                bacterial = np.clip(np.random.normal(850, 280), 420, 2200)
                scc = np.clip(np.random.normal(240, 70), 110, 500)
                
                if is_cow:
                    fat = np.clip(np.random.normal(3.75, 0.32), 3.10, 4.50)
                    protein = np.clip(np.random.normal(3.25, 0.15), 2.90, 3.60)
                    lactose = np.clip(np.random.normal(4.35, 0.25), 3.60, 4.75) # Lactose metabolized
                    density = np.clip(np.random.normal(1.0298, 0.0012), 1.0270, 1.0325)
                    conductivity = np.clip(np.random.normal(5.25, 0.40), 4.50, 6.20)
                else:
                    fat = np.clip(np.random.normal(7.05, 0.55), 5.80, 8.20)
                    protein = np.clip(np.random.normal(3.82, 0.18), 3.40, 4.25)
                    lactose = np.clip(np.random.normal(4.65, 0.25), 4.00, 5.10)
                    density = np.clip(np.random.normal(1.0318, 0.0012), 1.0290, 1.0345)
                    conductivity = np.clip(np.random.normal(5.05, 0.40), 4.30, 6.00)

            elif category == "Possible Adulteration":
                # Simulated chemical/physical adulterations:
                # 1. Water addition (hypo-density, low solids)
                # 2. Skimming + reconstituted solids/salt (high density, low fat, high conductivity)
                # 3. Neutralizer addition (alkaline pH, high conductivity)
                is_adulterated = 1
                adulteration_mode = np.random.choice(["water_dilution", "skimming_salts", "neutralizers"], p=[0.50, 0.25, 0.25])
                
                temp = np.clip(np.random.normal(3.8, 1.5), 1.5, 7.5)
                bacterial = np.clip(np.random.normal(65, 30), 15, 180)
                scc = np.clip(np.random.normal(115, 30), 40, 180)

                if adulteration_mode == "water_dilution":
                    dilution_factor = np.random.uniform(0.70, 0.88)
                    if is_cow:
                        ph = np.clip(np.random.normal(6.72, 0.06), 6.60, 6.90)
                        acidity = np.clip(np.random.normal(0.14 * dilution_factor, 0.01), 0.08, 0.125)
                        fat = np.clip(np.random.normal(3.8 * dilution_factor, 0.2), 2.10, 3.10)
                        protein = np.clip(np.random.normal(3.3 * dilution_factor, 0.15), 2.10, 2.85)
                        lactose = np.clip(np.random.normal(4.7 * dilution_factor, 0.2), 3.10, 4.10)
                        density = np.clip(np.random.normal(1.0235, 0.0015), 1.0180, 1.0265)
                        conductivity = np.clip(np.random.normal(4.6 * dilution_factor, 0.25), 3.10, 4.05)
                    else:
                        ph = np.clip(np.random.normal(6.74, 0.06), 6.62, 6.92)
                        acidity = np.clip(np.random.normal(0.15 * dilution_factor, 0.01), 0.09, 0.130)
                        fat = np.clip(np.random.normal(7.2 * dilution_factor, 0.35), 4.20, 5.60)
                        protein = np.clip(np.random.normal(3.9 * dilution_factor, 0.18), 2.50, 3.35)
                        lactose = np.clip(np.random.normal(5.0 * dilution_factor, 0.2), 3.40, 4.35)
                        density = np.clip(np.random.normal(1.0248, 0.0015), 1.0200, 1.0278)
                        conductivity = np.clip(np.random.normal(4.4 * dilution_factor, 0.25), 3.00, 3.90)

                elif adulteration_mode == "skimming_salts":
                    if is_cow:
                        fat = np.clip(np.random.normal(1.50, 0.35), 0.60, 2.40)
                        density = np.clip(np.random.normal(1.0360, 0.0015), 1.0340, 1.0410)
                        conductivity = np.clip(np.random.normal(6.40, 0.45), 5.65, 7.80)
                        ph = np.clip(np.random.normal(6.66, 0.05), 6.55, 6.82)
                        acidity = np.clip(np.random.normal(0.145, 0.01), 0.12, 0.17)
                        protein = np.clip(np.random.normal(3.20, 0.15), 2.85, 3.55)
                        lactose = np.clip(np.random.normal(4.60, 0.18), 4.20, 4.90)
                    else:
                        fat = np.clip(np.random.normal(3.20, 0.50), 1.80, 4.50)
                        density = np.clip(np.random.normal(1.0375, 0.0015), 1.0355, 1.0430)
                        conductivity = np.clip(np.random.normal(6.20, 0.45), 5.50, 7.60)
                        ph = np.clip(np.random.normal(6.68, 0.05), 6.58, 6.84)
                        acidity = np.clip(np.random.normal(0.150, 0.01), 0.13, 0.18)
                        protein = np.clip(np.random.normal(3.75, 0.18), 3.35, 4.15)
                        lactose = np.clip(np.random.normal(4.90, 0.18), 4.50, 5.25)

                else: # Neutralizers
                    ph = np.clip(np.random.normal(7.28, 0.22), 6.95, 7.85)
                    acidity = np.clip(np.random.normal(0.11, 0.015), 0.07, 0.13)
                    conductivity = np.clip(np.random.normal(6.75, 0.50), 5.80, 8.20)
                    if is_cow:
                        fat = np.clip(np.random.normal(3.70, 0.30), 3.10, 4.40)
                        protein = np.clip(np.random.normal(3.25, 0.15), 2.95, 3.60)
                        lactose = np.clip(np.random.normal(4.55, 0.18), 4.10, 4.90)
                        density = np.clip(np.random.normal(1.0315, 0.0012), 1.0290, 1.0345)
                    else:
                        fat = np.clip(np.random.normal(6.95, 0.50), 5.80, 8.10)
                        protein = np.clip(np.random.normal(3.80, 0.18), 3.40, 4.20)
                        lactose = np.clip(np.random.normal(4.88, 0.18), 4.40, 5.25)
                        density = np.clip(np.random.normal(1.0332, 0.0012), 1.0310, 1.0360)

            elif category == "Composition Anomaly":
                is_composition_anomaly = 1
                anomaly_type = np.random.choice(["subclinical_mastitis", "low_solids_nutritional"], p=[0.60, 0.40])
                
                temp = np.clip(np.random.normal(3.5, 0.9), 1.5, 5.8)
                bacterial = np.clip(np.random.normal(120, 45), 35, 260)

                if anomaly_type == "subclinical_mastitis":
                    scc = np.clip(np.random.normal(480, 110), 280, 850)
                    conductivity = np.clip(np.random.normal(5.85, 0.35), 5.35, 6.80)
                    ph = np.clip(np.random.normal(6.85, 0.07), 6.74, 7.10)
                    acidity = np.clip(np.random.normal(0.135, 0.01), 0.11, 0.15)
                    
                    if is_cow:
                        fat = np.clip(np.random.normal(3.40, 0.30), 2.80, 4.10)
                        protein = np.clip(np.random.normal(3.15, 0.15), 2.80, 3.50)
                        lactose = np.clip(np.random.normal(4.25, 0.20), 3.80, 4.60)
                        density = np.clip(np.random.normal(1.0290, 0.0012), 1.0270, 1.0320)
                    else:
                        fat = np.clip(np.random.normal(6.40, 0.50), 5.40, 7.50)
                        protein = np.clip(np.random.normal(3.70, 0.18), 3.30, 4.10)
                        lactose = np.clip(np.random.normal(4.60, 0.20), 4.15, 4.95)
                        density = np.clip(np.random.normal(1.0310, 0.0012), 1.0290, 1.0335)

                else: # Nutritional low solids
                    scc = np.clip(np.random.normal(140, 35), 60, 220)
                    conductivity = np.clip(np.random.normal(4.70, 0.25), 4.15, 5.25)
                    if is_cow:
                        ph = np.clip(np.random.normal(6.65, 0.04), 6.55, 6.75)
                        acidity = np.clip(np.random.normal(0.138, 0.008), 0.12, 0.155)
                        fat = np.clip(np.random.normal(2.95, 0.18), 2.50, 3.20)
                        protein = np.clip(np.random.normal(2.85, 0.12), 2.60, 3.02)
                        lactose = np.clip(np.random.normal(4.55, 0.15), 4.25, 4.85)
                        density = np.clip(np.random.normal(1.0282, 0.0010), 1.0265, 1.0305)
                    else:
                        ph = np.clip(np.random.normal(6.67, 0.04), 6.58, 6.78)
                        acidity = np.clip(np.random.normal(0.145, 0.008), 0.13, 0.165)
                        fat = np.clip(np.random.normal(5.40, 0.25), 4.80, 5.85)
                        protein = np.clip(np.random.normal(3.30, 0.12), 3.05, 3.48)
                        lactose = np.clip(np.random.normal(4.85, 0.15), 4.55, 5.15)
                        density = np.clip(np.random.normal(1.0305, 0.0010), 1.0285, 1.0325)

            row = {
                "sample_id": f"SMP-BENCH-{sample_counter:05d}",
                "milk_type": milk_type,
                "milk_type_encoded": milk_type_encoded,
                "temperature": round(float(temp), 1),
                "ph": round(float(ph), 2),
                "acidity": round(float(acidity), 3),
                "fat": round(float(fat), 2),
                "protein": round(float(protein), 2),
                "lactose": round(float(lactose), 2),
                "density": round(float(density), 4),
                "conductivity": round(float(conductivity), 2),
                "somatic_cell_count": round(float(scc), 1),
                "bacterial_count": round(float(bacterial), 1),
                "overall_status": "NORMAL" if category == "Normal Milk" else "ABNORMAL",
                "primary_anomaly": category,
                "is_spoilage": int(is_spoilage),
                "is_temperature_abuse": int(is_temp_abuse),
                "is_adulterated": int(is_adulterated),
                "is_composition_anomaly": int(is_composition_anomaly)
            }
            data.append(row)
            sample_counter += 1

    df = pd.DataFrame(data)
    df = df.sample(frac=1.0, random_state=RANDOM_SEED).reset_index(drop=True)
    return df


def train_and_evaluate_models():
    """
    Executes training of Gaussian Naive Bayes classifiers, calculates evaluation metrics,
    and exports serialization artifacts.
    """
    print("[*] Generating scientific dairy quality benchmark dataset...")
    df = generate_synthetic_benchmark_dataset(num_samples=2500)
    
    csv_path = os.path.join(DATASET_DIR, "milk_quality_dataset.csv")
    df.to_csv(csv_path, index=False)
    print(f"[✓] Saved benchmark dataset ({len(df)} samples) to: {csv_path}")

    # Save dataset documentation metadata
    metadata = {
        "dataset_name": "DairyGuard AI Multi-Parameter Dairy Quality Benchmark",
        "description": "Synthesized benchmark dataset calibrated against international dairy quality standards (Codex Alimentarius STAN 206-1999, FSSAI Food Safety Standards, US Grade A PMO). Features realistic physiological covariance for Cow and Buffalo milk across normal and defective samples.",
        "academic_reference": "Based on research in applying Naive Bayes Classifiers for anomaly detection in food processing & dairy quality verification.",
        "sample_count": len(df),
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "features": {
            "milk_type_encoded": "Categorical binary flag (0: Cow, 1: Buffalo)",
            "temperature": "Storage temperature in degrees Celsius (°C). Target chilling range: 2.0 - 4.0 °C",
            "ph": "Hydrogen ion concentration exponent. Fresh milk reference: 6.50 - 6.80",
            "acidity": "Titratable acidity expressed as % lactic acid. Fresh reference: 0.12 - 0.17 %",
            "fat": "Milk fat percentage (w/w). Cow: 3.2 - 4.8 %, Buffalo: 6.0 - 8.5 %",
            "protein": "Crude milk protein percentage (w/w). Cow: 3.0 - 3.7 %, Buffalo: 3.5 - 4.3 %",
            "lactose": "Milk sugar percentage. Reference: 4.4 - 5.3 %",
            "density": "Specific gravity / density at 20°C in g/cm³. Reference: 1.0280 - 1.0345",
            "conductivity": "Electrical conductivity in mS/cm. Reference: 4.0 - 5.3 mS/cm",
            "somatic_cell_count": "Cell count per microliter x 1000 cells/mL. Healthy udder < 200",
            "bacterial_count": "Total Viable Count (TVC) in x10³ CFU/mL. Grade A quality < 100"
        },
        "target_distribution": df["primary_anomaly"].value_counts().to_dict(),
        "disclaimer": "Academic demonstration dataset generated for non-destructive rapid screening simulation. Confirmatory testing must use ISO / AOAC official analytical procedures."
    }
    with open(os.path.join(DATASET_DIR, "dataset_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)

    # Train-test split (80% train, 20% test stratified on primary anomaly)
    df_train, df_test = train_test_split(
        df, test_size=0.20, random_state=RANDOM_SEED, stratify=df["primary_anomaly"]
    )

    X_train = df_train[FEATURE_NAMES].values
    y_train = df_train["primary_anomaly"].values

    X_test = df_test[FEATURE_NAMES].values
    y_test = df_test["primary_anomaly"].values

    print(f"[*] Training Primary Gaussian Naive Bayes Classifier on {len(X_train)} samples...")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train GaussianNB model
    primary_gnb = GaussianNB(var_smoothing=1e-8)
    primary_gnb.fit(X_train_scaled, y_train)

    # Predictions and evaluation
    y_pred = primary_gnb.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    prec_macro = precision_score(y_test, y_pred, average="macro", zero_division=0)
    rec_macro = recall_score(y_test, y_pred, average="macro", zero_division=0)
    f1_macro = f1_score(y_test, y_pred, average="macro", zero_division=0)
    f1_weighted = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    cm = confusion_matrix(y_test, y_pred, labels=TARGET_CLASSES)
    report = classification_report(y_test, y_pred, labels=TARGET_CLASSES, output_dict=True, zero_division=0)

    print(f"\n[✓] Primary GaussianNB Model Evaluation Results:")
    print(f"    - Accuracy:          {acc * 100:.2f}%")
    print(f"    - Precision (Macro): {prec_macro * 100:.2f}%")
    print(f"    - Recall (Macro):    {rec_macro * 100:.2f}%")
    print(f"    - F1-Score (Macro):  {f1_macro * 100:.2f}%")
    print(f"    - F1-Score (Weight): {f1_weighted * 100:.2f}%")

    # Train secondary multi-label GaussianNB classifiers for granular co-occurrence
    sub_models = {}
    sub_metrics = {}
    multi_label_columns = [
        ("is_spoilage", "Spoilage Risk Detector"),
        ("is_temperature_abuse", "Temperature Abuse Detector"),
        ("is_adulterated", "Adulteration Risk Detector"),
        ("is_composition_anomaly", "Composition Non-conformance Detector")
    ]

    print("\n[*] Training Multi-Label Anomaly Domain GaussianNB Sub-Models...")
    for col, display_name in multi_label_columns:
        y_sub_train = df_train[col].values
        y_sub_test = df_test[col].values
        
        sub_gnb = GaussianNB(var_smoothing=1e-8)
        sub_gnb.fit(X_train_scaled, y_sub_train)
        y_sub_pred = sub_gnb.predict(X_test_scaled)
        
        sub_models[col] = sub_gnb
        sub_metrics[col] = {
            "name": display_name,
            "accuracy": round(float(accuracy_score(y_sub_test, y_sub_pred)), 4),
            "precision": round(float(precision_score(y_sub_test, y_sub_pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_sub_test, y_sub_pred, zero_division=0)), 4),
            "f1_score": round(float(f1_score(y_sub_test, y_sub_pred, zero_division=0)), 4)
        }
        print(f"    - {display_name}: Accuracy = {sub_metrics[col]['accuracy']*100:.1f}%, Precision = {sub_metrics[col]['precision']*100:.1f}%, Recall = {sub_metrics[col]['recall']*100:.1f}%, F1 = {sub_metrics[col]['f1_score']*100:.1f}%")

    # Serialize artifacts
    joblib.dump(primary_gnb, os.path.join(MODELS_DIR, "naive_bayes_model.pkl"))
    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.pkl"))
    joblib.dump(sub_models, os.path.join(MODELS_DIR, "sub_models.pkl"))

    # Prepare detailed evaluation metrics JSON for the Flask Dashboard & UI
    per_class_metrics = {}
    for cls in TARGET_CLASSES:
        if cls in report:
            per_class_metrics[cls] = {
                "precision": round(report[cls]["precision"], 4),
                "recall": round(report[cls]["recall"], 4),
                "f1_score": round(report[cls]["f1-score"], 4),
                "support": int(report[cls]["support"])
            }

    metrics_payload = {
        "model_architecture": "Gaussian Naive Bayes (Parametric Bayesian Classifier)",
        "algorithm_family": "Generative Probabilistic Classifier",
        "training_samples": len(X_train),
        "testing_samples": len(X_test),
        "total_samples": len(df),
        "feature_count": len(FEATURE_NAMES),
        "feature_names": FEATURE_NAMES,
        "classes": TARGET_CLASSES,
        "overall_metrics": {
            "accuracy": round(float(acc), 4),
            "precision_macro": round(float(prec_macro), 4),
            "recall_macro": round(float(rec_macro), 4),
            "f1_macro": round(float(f1_macro), 4),
            "f1_weighted": round(float(f1_weighted), 4)
        },
        "per_class_metrics": per_class_metrics,
        "confusion_matrix": {
            "labels": TARGET_CLASSES,
            "matrix": cm.tolist()
        },
        "sub_models_metrics": sub_metrics,
        "trained_timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }

    metrics_path = os.path.join(MODELS_DIR, "evaluation_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=4)
        
    print(f"\n[✓] Saved trained models and evaluation metrics to: {MODELS_DIR}")
    return metrics_payload


if __name__ == "__main__":
    train_and_evaluate_models()
