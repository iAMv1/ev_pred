// JavaScript for EV & Car Price Prediction Web Interface

const API_BASE_URL = 'http://localhost:8000';

// Tab switching
function showTab(tabName) {
    // Hide all tabs
    document.querySelectorAll('.tab-content').forEach(tab => {
        tab.classList.remove('active');
    });

    // Remove active class from all buttons
    document.querySelectorAll('.tab-button').forEach(btn => {
        btn.classList.remove('active');
    });

    // Show selected tab
    document.getElementById(`${tabName}-tab`).classList.add('active');

    // Activate button
    event.target.classList.add('active');
}

// Format currency
function formatCurrency(amount) {
    return new Intl.NumberFormat('en-IN', {
        style: 'currency',
        currency: 'INR',
        maximumFractionDigits: 0
    }).format(amount);
}

// Format number
function formatNumber(num) {
    return new Intl.NumberFormat('en-IN').format(num);
}

// Regular car prediction
document.getElementById('car-form').addEventListener('submit', async (e) => {
    e.preventDefault();

    const formData = new FormData(e.target);
    const data = {
        name: formData.get('name'),
        company: formData.get('company'),
        year: parseInt(formData.get('year')),
        kms_driven: parseInt(formData.get('kms_driven')),
        fuel_type: formData.get('fuel_type')
    };

    try {
        const response = await fetch(`${API_BASE_URL}/predict`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(data)
        });

        if (!response.ok) {
            throw new Error('Prediction failed');
        }

        const result = await response.json();
        displayCarResult(result, data);

    } catch (error) {
        displayError('car-result', error.message);
    }
});

// EV prediction
document.getElementById('ev-form').addEventListener('submit', async (e) => {
    e.preventDefault();

    const formData = new FormData(e.target);
    const data = {
        name: formData.get('name'),
        company: formData.get('company'),
        year: parseInt(formData.get('year')),
        kms_driven: parseInt(formData.get('kms_driven')),
        fuel_type: 'Electric',
        battery_capacity_kwh: parseFloat(formData.get('battery_capacity_kwh')) || 60,
        fast_charging_percentage: parseFloat(formData.get('fast_charging_percentage')) || 30,
        climate: formData.get('climate') || 'moderate'
    };

    try {
        const response = await fetch(`${API_BASE_URL}/predict/ev`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify(data)
        });

        if (!response.ok) {
            throw new Error('EV prediction failed');
        }

        const result = await response.json();
        displayEVResult(result, data);

    } catch (error) {
        displayError('ev-result', error.message);
    }
});

// Display regular car result
function displayCarResult(result, inputData) {
    const resultDiv = document.getElementById('car-result');

    let badges = '';
    if (result.is_ev) {
        badges += '<span class="badge badge-ev">⚡ Electric Vehicle</span>';
    }
    if (result.is_premium_brand) {
        badges += '<span class="badge badge-premium">⭐ Premium Brand</span>';
    }

    const html = `
        <div class="result-title">
            ${inputData.company} ${inputData.name}
            <div style="margin-top: 10px;">${badges}</div>
        </div>

        <div class="price-display">
            ${formatCurrency(result.predicted_price)}
        </div>

        <div class="result-details">
            <div class="detail-item">
                <div class="detail-label">Car Age</div>
                <div class="detail-value">${result.car_age} years</div>
            </div>

            <div class="detail-item">
                <div class="detail-label">Kilometers</div>
                <div class="detail-value">${formatNumber(inputData.kms_driven)} km</div>
            </div>

            <div class="detail-item">
                <div class="detail-label">Fuel Type</div>
                <div class="detail-value">${inputData.fuel_type}</div>
            </div>

            <div class="detail-item">
                <div class="detail-label">Model Used</div>
                <div class="detail-value">${result.model_used.toUpperCase()}</div>
            </div>
        </div>
    `;

    resultDiv.innerHTML = html;
    resultDiv.style.display = 'block';
}

// Display EV result
function displayEVResult(result, inputData) {
    const resultDiv = document.getElementById('ev-result');

    const batteryHealth = result.battery_health.battery_health_pct;
    const reductionPct = (result.price_reduction / result.predicted_price * 100).toFixed(1);

    let badges = '<span class="badge badge-ev">⚡ Electric Vehicle</span>';
    if (result.is_premium_brand) {
        badges += '<span class="badge badge-premium">⭐ Premium Brand</span>';
    }

    const html = `
        <div class="result-title">
            ${inputData.company} ${inputData.name}
            <div style="margin-top: 10px;">${badges}</div>
        </div>

        <div class="price-display">
            ${formatCurrency(result.adjusted_price)}
        </div>

        <div style="text-align: center; color: #6b7280; margin: -10px 0 20px 0;">
            Base Price: ${formatCurrency(result.predicted_price)}
            <br>
            <span style="color: #ef4444;">-${formatCurrency(result.price_reduction)} (${reductionPct}% reduction due to battery degradation)</span>
        </div>

        <div class="battery-health">
            <h3>🔋 Battery Health Analysis</h3>

            <div class="health-bar">
                <div class="health-fill" style="width: ${batteryHealth}%;">
                    ${batteryHealth.toFixed(1)}%
                </div>
            </div>

            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-top: 15px;">
                <div>
                    <strong>Remaining Capacity:</strong><br>
                    ${result.battery_health.remaining_capacity_kwh.toFixed(1)} kWh
                </div>
                <div>
                    <strong>Battery Value:</strong><br>
                    ${formatCurrency(result.battery_health.battery_value)}
                </div>
                <div>
                    <strong>Replacement Cost:</strong><br>
                    ${formatCurrency(result.battery_health.replacement_cost)}
                </div>
                <div>
                    <strong>Degradation Rate:</strong><br>
                    ${(result.battery_health.degradation_rate * 100).toFixed(2)}% total
                </div>
            </div>
        </div>

        <div class="result-details">
            <div class="detail-item">
                <div class="detail-label">Car Age</div>
                <div class="detail-value">${result.car_age} years</div>
            </div>

            <div class="detail-item">
                <div class="detail-label">Kilometers</div>
                <div class="detail-value">${formatNumber(inputData.kms_driven)} km</div>
            </div>

            <div class="detail-item">
                <div class="detail-label">Fast Charging</div>
                <div class="detail-value">${inputData.fast_charging_percentage}%</div>
            </div>

            <div class="detail-item">
                <div class="detail-label">Climate Zone</div>
                <div class="detail-value">${inputData.climate}</div>
            </div>
        </div>
    `;

    resultDiv.innerHTML = html;
    resultDiv.style.display = 'block';
}

// Batch prediction
async function processBatch() {
    const fileInput = document.getElementById('csv-file');
    const resultDiv = document.getElementById('batch-result');

    if (!fileInput.files.length) {
        displayError('batch-result', 'Please select a CSV file');
        return;
    }

    const file = fileInput.files[0];
    const text = await file.text();

    // Simple CSV parsing
    const lines = text.split('\n').filter(line => line.trim());
    const headers = lines[0].split(',').map(h => h.trim());

    const cars = [];
    for (let i = 1; i < lines.length; i++) {
        const values = lines[i].split(',').map(v => v.trim());

        if (values.length >= 5) {
            cars.push({
                name: values[0],
                company: values[1],
                year: parseInt(values[2]),
                kms_driven: parseInt(values[3]),
                fuel_type: values[4]
            });
        }
    }

    if (cars.length === 0) {
        displayError('batch-result', 'No valid data found in CSV');
        return;
    }

    try {
        const response = await fetch(`${API_BASE_URL}/predict/batch`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ cars })
        });

        if (!response.ok) {
            throw new Error('Batch prediction failed');
        }

        const result = await response.json();
        displayBatchResult(result, cars);

    } catch (error) {
        displayError('batch-result', error.message);
    }
}

// Display batch result
function displayBatchResult(result, inputData) {
    const resultDiv = document.getElementById('batch-result');

    let tableRows = '';
    result.predictions.forEach((pred, index) => {
        const car = inputData[index];
        tableRows += `
            <tr>
                <td>${car.company} ${car.name}</td>
                <td>${car.year}</td>
                <td>${formatNumber(car.kms_driven)}</td>
                <td>${car.fuel_type}</td>
                <td><strong>${formatCurrency(pred.predicted_price)}</strong></td>
            </tr>
        `;
    });

    const html = `
        <div class="result-title">Batch Prediction Results</div>

        <div class="result-details" style="margin-bottom: 20px;">
            <div class="detail-item">
                <div class="detail-label">Total Cars</div>
                <div class="detail-value">${result.total_count}</div>
            </div>

            <div class="detail-item">
                <div class="detail-label">Average Price</div>
                <div class="detail-value">${formatCurrency(result.average_price)}</div>
            </div>
        </div>

        <table class="batch-table">
            <thead>
                <tr>
                    <th>Car</th>
                    <th>Year</th>
                    <th>Kilometers</th>
                    <th>Fuel</th>
                    <th>Predicted Price</th>
                </tr>
            </thead>
            <tbody>
                ${tableRows}
            </tbody>
        </table>
    `;

    resultDiv.innerHTML = html;
    resultDiv.style.display = 'block';
}

// Display error
function displayError(elementId, message) {
    const resultDiv = document.getElementById(elementId);
    resultDiv.innerHTML = `
        <div class="error-message">
            <strong>Error:</strong> ${message}
            <br><br>
            Please check your input and try again. Make sure the API server is running at ${API_BASE_URL}
        </div>
    `;
    resultDiv.style.display = 'block';
}

// Check API health on page load
window.addEventListener('DOMContentLoaded', async () => {
    try {
        const response = await fetch(`${API_BASE_URL}/health`);
        if (response.ok) {
            console.log('API is healthy and ready');
        }
    } catch (error) {
        console.warn('Could not connect to API:', error.message);
    }
});
