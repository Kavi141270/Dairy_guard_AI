/**
 * form_validation.js - Input form helper, test presets loader, and dynamic range hints
 */

// Presets data for instant testing
const TEST_PRESETS = {
    normal_cow: {
        supplier_name: "Green Valley Organics",
        milk_type: "Cow",
        temperature: 3.5,
        ph: 6.66,
        acidity: 0.14,
        fat: 3.85,
        protein: 3.32,
        lactose: 4.75,
        density: 1.0305,
        conductivity: 4.60,
        somatic_cell_count: 120,
        bacterial_count: 45
    },
    normal_buffalo: {
        supplier_name: "Highland Murrah Breeders",
        milk_type: "Buffalo",
        temperature: 3.2,
        ph: 6.68,
        acidity: 0.15,
        fat: 7.20,
        protein: 3.90,
        lactose: 5.05,
        density: 1.0325,
        conductivity: 4.45,
        somatic_cell_count: 110,
        bacterial_count: 40
    },
    temperature_anomaly: {
        supplier_name: "Transit Logistics Depot #3",
        milk_type: "Cow",
        temperature: 14.8,
        ph: 6.63,
        acidity: 0.145,
        fat: 3.80,
        protein: 3.30,
        lactose: 4.65,
        density: 1.0302,
        conductivity: 4.70,
        somatic_cell_count: 140,
        bacterial_count: 120
    },
    spoilage_anomaly: {
        supplier_name: "Sunrise Collection Tanker B",
        milk_type: "Cow",
        temperature: 9.5,
        ph: 5.45,
        acidity: 0.260,
        fat: 3.70,
        protein: 3.25,
        lactose: 4.10,
        density: 1.0290,
        conductivity: 5.35,
        somatic_cell_count: 280,
        bacterial_count: 980
    },
    adulteration_anomaly: {
        supplier_name: "Alpha Dairy Supply Unit",
        milk_type: "Cow",
        temperature: 3.8,
        ph: 6.72,
        acidity: 0.110,
        fat: 2.30,
        protein: 2.35,
        lactose: 3.40,
        density: 1.0220,
        conductivity: 3.50,
        somatic_cell_count: 115,
        bacterial_count: 60
    },
    composition_anomaly: {
        supplier_name: "Riverview Milking Barn 7",
        milk_type: "Cow",
        temperature: 3.5,
        ph: 6.88,
        acidity: 0.135,
        fat: 3.30,
        protein: 3.10,
        lactose: 4.25,
        density: 1.0285,
        conductivity: 5.95,
        somatic_cell_count: 550,
        bacterial_count: 150
    }
};

const REFERENCE_HINTS = {
    Cow: {
        temp: "Normal: 2.0 – 4.0 °C (Max 6.0 °C)",
        ph: "Normal: 6.50 – 6.80 pH (Typical ~6.65)",
        acidity: "Normal: 0.12 – 0.16 % lactic acid",
        fat: "Breed Standard: 3.2 – 4.8 % (Min 3.2%)",
        protein: "Breed Standard: 3.0 – 3.7 % (Min 3.0%)",
        lactose: "Normal: 4.4 – 5.0 %",
        density: "Normal: 1.0280 – 1.0335 g/cm³",
        cond: "Normal: 4.0 – 5.3 mS/cm",
        scc: "Healthy Udder: < 200 x10³ cells/mL",
        bact: "Grade A Quality: < 100 x10³ CFU/mL"
    },
    Buffalo: {
        temp: "Normal: 2.0 – 4.0 °C (Max 6.0 °C)",
        ph: "Normal: 6.55 – 6.82 pH (Typical ~6.68)",
        acidity: "Normal: 0.13 – 0.17 % lactic acid",
        fat: "Breed Standard: 6.0 – 8.5 % (Min 6.0%)",
        protein: "Breed Standard: 3.5 – 4.4 % (Min 3.5%)",
        lactose: "Normal: 4.7 – 5.4 %",
        density: "Normal: 1.0300 – 1.0350 g/cm³",
        cond: "Normal: 3.8 – 5.1 mS/cm",
        scc: "Healthy Udder: < 200 x10³ cells/mL",
        bact: "Grade A Quality: < 100 x10³ CFU/mL"
    }
};

function generateSampleId() {
    const d = new Date();
    const dateStr = d.getFullYear() +
        String(d.getMonth() + 1).padStart(2, '0') +
        String(d.getDate()).padStart(2, '0');
    const rand = Math.floor(100 + Math.random() * 900);
    return `DG-${dateStr}-${rand}`;
}

function updateReferenceHints(milkType) {
    const hints = REFERENCE_HINTS[milkType] || REFERENCE_HINTS.Cow;
    
    const setHint = (id, text) => {
        const el = document.getElementById(id);
        if (el) el.textContent = text;
    };

    setHint('hint-temp', hints.temp);
    setHint('hint-ph', hints.ph);
    setHint('hint-acidity', hints.acidity);
    setHint('hint-fat', hints.fat);
    setHint('hint-protein', hints.protein);
    setHint('hint-lactose', hints.lactose);
    setHint('hint-density', hints.density);
    setHint('hint-cond', hints.cond);
    setHint('hint-scc', hints.scc);
    setHint('hint-bact', hints.bact);
}

function loadPreset(presetKey) {
    const data = TEST_PRESETS[presetKey];
    if (!data) return;

    // Populate fields
    document.getElementById('sample_id').value = generateSampleId();
    document.getElementById('supplier_name').value = data.supplier_name;
    document.getElementById('milk_type').value = data.milk_type;
    document.getElementById('temperature').value = data.temperature;
    document.getElementById('ph').value = data.ph;
    document.getElementById('acidity').value = data.acidity;
    document.getElementById('fat').value = data.fat;
    document.getElementById('protein').value = data.protein;

    if (document.getElementById('lactose')) document.getElementById('lactose').value = data.lactose;
    if (document.getElementById('density')) document.getElementById('density').value = data.density;
    if (document.getElementById('conductivity')) document.getElementById('conductivity').value = data.conductivity;
    if (document.getElementById('somatic_cell_count')) document.getElementById('somatic_cell_count').value = data.somatic_cell_count;
    if (document.getElementById('bacterial_count')) document.getElementById('bacterial_count').value = data.bacterial_count;

    // Set current date & time
    const now = new Date();
    const localDateTime = now.toISOString().slice(0, 16);
    const dateInput = document.getElementById('collection_date');
    if (dateInput) dateInput.value = localDateTime;

    // Update hints based on milk type
    updateReferenceHints(data.milk_type);

    // Show temporary toast or feedback
    const toastElem = document.getElementById('presetToast');
    if (toastElem) {
        const toast = new bootstrap.Toast(toastElem);
        toast.show();
    }
}

document.addEventListener('DOMContentLoaded', function () {
    const milkTypeSelect = document.getElementById('milk_type');
    if (milkTypeSelect) {
        updateReferenceHints(milkTypeSelect.value);
        milkTypeSelect.addEventListener('change', function () {
            updateReferenceHints(this.value);
        });
    }

    const sampleIdInput = document.getElementById('sample_id');
    if (sampleIdInput && !sampleIdInput.value) {
        sampleIdInput.value = generateSampleId();
    }

    const dateInput = document.getElementById('collection_date');
    if (dateInput && !dateInput.value) {
        const now = new Date();
        dateInput.value = now.toISOString().slice(0, 16);
    }
});
