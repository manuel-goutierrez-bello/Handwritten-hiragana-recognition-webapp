// Set up a white canvas with rounded black strokes.
const canvas = document.getElementById('canvas');
const ctx = canvas.getContext('2d');
const form = document.getElementById('drawing-form');
const recognize = document.getElementById('recognize');
const statusText = document.getElementById('status');
const results = document.getElementById('results');
let activePointer = null;
let hasInk = false;
let revision = 0;

function clearCanvas() {
    ctx.fillStyle = 'white';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    ctx.strokeStyle = 'black';
    ctx.fillStyle = 'black';
    ctx.lineWidth = 23;
    ctx.lineCap = 'round';
    ctx.lineJoin = 'round';
    hasInk = false;
    activePointer = null;
    revision++;
    results.replaceChildren();
    statusText.textContent = 'Your results will appear here.';
}
clearCanvas();

// Convert browser coordinates to canvas pixel coordinates
function position(event) {
    const rect = canvas.getBoundingClientRect();
    return [(event.clientX - rect.left) * canvas.width / rect.width,
            (event.clientY - rect.top) * canvas.height / rect.height];
}
canvas.addEventListener('pointerdown', event => {
    if (activePointer !== null || event.button !== 0) return;
    activePointer = event.pointerId;
    canvas.setPointerCapture(event.pointerId);
    const [x, y] = position(event);
    ctx.beginPath();
    ctx.arc(x, y, ctx.lineWidth / 2, 0, Math.PI * 2);
    ctx.fill();
    ctx.beginPath();
    ctx.moveTo(x, y);
    hasInk = true;
    revision++;
    results.replaceChildren();
    statusText.textContent = 'Ready to recognize.';
});
canvas.addEventListener('pointermove', event => {
    if (activePointer !== event.pointerId) return;
    const [x, y] = position(event);
    ctx.lineTo(x, y);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(x, y);
    revision++;
});
for (const name of ['pointerup', 'pointercancel', 'lostpointercapture']) {
    canvas.addEventListener(name, event => {
        if (activePointer === event.pointerId) activePointer = null;
    });
}
document.getElementById('clear').addEventListener('click', clearCanvas);

// Keep very small nonzero scores visible instead of rounding them to zero.
function formatScore(value) {
    if (value > 0 && value < 0.01) return value.toExponential(2) + '%';
    if (value < 100 && value >= 99.995) return '<100%';
    return value.toFixed(2) + '%';
}

// Render the ranked candidates without injecting HTML from the server
function showPredictions(predictions) {
    results.replaceChildren();
    predictions.forEach((prediction, index) => {
        const row = document.createElement('li');
        const rank = document.createElement('span');
        rank.textContent = `${index + 1}.`;
        const glyph = document.createElement('span');
        glyph.className = 'glyph';
        glyph.lang = 'ja';
        glyph.textContent = prediction.hiragana;
        const score = document.createElement('div');
        score.className = 'score';
        score.textContent = formatScore(prediction.probability);
        const bar = document.createElement('progress');
        bar.max = 100;
        bar.value = prediction.probability;
        bar.setAttribute('aria-label', `Confidence for ${prediction.hiragana}`);
        score.append(bar);
        row.append(rank, glyph, score);
        results.append(row);
    });
}

// Upload a PNG asynchronously and discard results if the drawing changes
form.addEventListener('submit', async event => {
    event.preventDefault();
    if (!hasInk) { statusText.textContent = 'Please draw a hiragana first.'; return; }
    const submittedRevision = revision;
    recognize.disabled = true;
    statusText.textContent = 'Recognizing…';
    try {
        const blob = await new Promise(resolve => canvas.toBlob(resolve, 'image/png'));
        if (!blob) throw new Error('Could not export the drawing.');
        const data = new FormData(form);
        data.append('image', blob, 'drawing.png');
        const response = await fetch(form.action, {method: 'POST', body: data});
        const payload = await response.json();
        if (!response.ok) throw new Error(payload.error || 'Request failed.');
        if (revision !== submittedRevision) return;
        showPredictions(payload.predictions);
        statusText.textContent = 'Ranked by model confidence.';
    } catch (error) {
        if (revision === submittedRevision) statusText.textContent = error.message;
    } finally { recognize.disabled = false; }
});
