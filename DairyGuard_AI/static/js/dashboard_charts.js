/**
 * dashboard_charts.js - Chart.js rendering for DairyGuard AI Home Dashboard
 */

function initDashboardCharts(chartData) {
    if (!chartData) return;

    // 1. Normal vs Abnormal Doughnut Chart
    const statusCtx = document.getElementById('statusChart');
    if (statusCtx) {
        new Chart(statusCtx, {
            type: 'doughnut',
            data: {
                labels: chartData.normal_vs_abnormal.labels,
                datasets: [{
                    data: chartData.normal_vs_abnormal.data,
                    backgroundColor: ['#10b981', '#ef4444'],
                    hoverBackgroundColor: ['#059669', '#dc2626'],
                    borderWidth: 2,
                    borderColor: '#ffffff'
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: {
                        position: 'bottom',
                        labels: {
                            font: { size: 12, family: 'Inter', weight: 600 },
                            padding: 16
                        }
                    },
                    tooltip: {
                        callbacks: {
                            label: function (context) {
                                const total = context.dataset.data.reduce((a, b) => a + b, 0);
                                const val = context.raw;
                                const pct = total > 0 ? ((val / total) * 100).toFixed(1) : 0;
                                return ` ${context.label}: ${val} samples (${pct}%)`;
                            }
                        }
                    }
                },
                cutout: '68%'
            }
        });
    }

    // 2. Anomaly Breakdown Bar Chart
    const anomalyCtx = document.getElementById('anomalyChart');
    if (anomalyCtx) {
        new Chart(anomalyCtx, {
            type: 'bar',
            data: {
                labels: chartData.anomaly_breakdown.labels,
                datasets: [{
                    label: 'Detected Anomaly Count',
                    data: chartData.anomaly_breakdown.data,
                    backgroundColor: [
                        'rgba(245, 158, 11, 0.85)',
                        'rgba(59, 130, 246, 0.85)',
                        'rgba(236, 72, 153, 0.85)',
                        'rgba(139, 92, 246, 0.85)'
                    ],
                    borderColor: [
                        '#d97706',
                        '#2563eb',
                        '#db2777',
                        '#7c3aed'
                    ],
                    borderWidth: 1.5,
                    borderRadius: 6
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: {
                    y: {
                        beginAtZero: true,
                        ticks: { stepSize: 1, precision: 0 },
                        grid: { color: '#f1f5f9' }
                    },
                    x: {
                        grid: { display: false }
                    }
                },
                plugins: {
                    legend: { display: false },
                    tooltip: {
                        callbacks: {
                            label: function (context) {
                                return ` Identified Anomalies: ${context.raw}`;
                            }
                        }
                    }
                }
            }
        });
    }
}
