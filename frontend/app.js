/**
 * EmotionSense â€” Client-Side Controller
 * Handles webcam stream, WebSocket frame transmission, lerp/EMA probability smoothing,
 * face bounding box canvas rendering, and dynamic telemetry UI updates.
 */

document.addEventListener('DOMContentLoaded', () => {
    // --- DOM Element References ---
    const video = document.getElementById('webcamVideo');
    const overlayCanvas = document.getElementById('overlayCanvas');
    const hiddenCanvas = document.getElementById('hiddenCaptureCanvas');
    const overlayCtx = overlayCanvas.getContext('2d');
    const hiddenCtx = hiddenCanvas.getContext('2d', { willReadFrequently: true });

    const toggleBtn = document.getElementById('toggleMonitoringBtn');
    const toggleBtnText = document.getElementById('toggleBtnText');
    const smoothingSelect = document.getElementById('smoothingSelect');
    const viewportOverlay = document.getElementById('viewportOverlay');
    const overlayTitle = document.getElementById('overlayTitle');
    const overlayDesc = document.getElementById('overlayDesc');
    const faceStatusBanner = document.getElementById('faceStatusBanner');
    const faceStatusMsg = document.getElementById('faceStatusMsg');

    const systemStatusDot = document.getElementById('systemStatusDot');
    const systemStatusText = document.getElementById('systemStatusText');
    const clockTicker = document.getElementById('clockTicker');
    const fpsBadge = document.getElementById('fpsBadge');

    const dominantEmotionEl = document.getElementById('dominantEmotion');
    const dominantPercentageEl = document.getElementById('dominantPercentage');
    const confidenceScoreEl = document.getElementById('confidenceScore');
    const dominantStatusEl = document.getElementById('dominantStatus');

    const metersListEl = document.getElementById('metersList');
    const telInferenceEl = document.getElementById('telInference');
    const telFpsEl = document.getElementById('telFps');
    const telFramesEl = document.getElementById('telFrames');
    const telProtocolEl = document.getElementById('telProtocol');

    const statAccuracyEl = document.getElementById('statAccuracy');

    // --- State Variables ---
    let mediaStream = null;
    let isMonitoring = false;
    let ws = null;
    let frameIntervalId = null;
    let alphaSmoothing = parseFloat(smoothingSelect.value);

    let frameCount = 0;
    let currentFps = 0.0;
    let lastPredictTime = performance.now();
    const DEFAULT_EMOTIONS = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise'];
    let EMOTIONS_LIST = [...DEFAULT_EMOTIONS];
    let DISPLAY_NAMES = Object.fromEntries(EMOTIONS_LIST.map(e => [e, e.toUpperCase()]));

    // Smoothed probability map for jitter reduction
    let smoothedEmotions = Object.fromEntries(EMOTIONS_LIST.map(e => [e, 0.0]));

    // --- Initialize Clock, Meters UI & Model Info ---
    updateClock();
    setInterval(updateClock, 1000);
    initializeMetersUI();
    initializeAppMetadata();

    // Event Listener for Smoothing Select
    smoothingSelect.addEventListener('change', (e) => {
        alphaSmoothing = parseFloat(e.target.value);
    });

    // Event Listener for Start/Stop Button
    toggleBtn.addEventListener('click', () => {
        if (!isMonitoring) {
            startMonitoringSession();
        } else {
            stopMonitoringSession();
        }
    });

    function updateClock() {
        const now = new Date();
        clockTicker.textContent = now.toISOString().substring(11, 19) + ' UTC';
    }

    /**
     * Fetches model metadata and uses backend classes as the single UI label order.
     */
    async function initializeAppMetadata() {
        try {
            const res = await fetch('/model/info');
            if (!res.ok) throw new Error(`Metadata request failed: ${res.status}`);

            const data = await res.json();
            if (Array.isArray(data.classes) && data.classes.length > 0) {
                EMOTIONS_LIST = data.classes;
                DISPLAY_NAMES = Object.fromEntries(EMOTIONS_LIST.map(e => [e, e.toUpperCase()]));
                smoothedEmotions = Object.fromEntries(EMOTIONS_LIST.map(e => [e, 0.0]));
                initializeMetersUI();
            }

            if (data.val_accuracy !== undefined && data.val_accuracy !== null) {
                const pct = (data.val_accuracy * 100).toFixed(1);
                statAccuracyEl.textContent = `${pct}%`;
                console.log(`[EmotionSense] Loaded model validation accuracy: ${pct}%`);
            }
        } catch (err) {
            console.error('[EmotionSense] Could not load model metadata:', err);
            statAccuracyEl.textContent = 'SOTA Model';
        }
    }

    /**
     * Initializes the static meter rows in the DOM
     */
    function initializeMetersUI() {
        metersListEl.innerHTML = '';
        EMOTIONS_LIST.forEach(emotion => {
            const row = document.createElement('div');
            row.className = 'meter-row';
            row.id = `meter-row-${emotion}`;
            row.innerHTML = `
                <div class="meter-info">
                    <span class="meter-label" id="label-${emotion}">${DISPLAY_NAMES[emotion]}</span>
                    <span class="meter-pct mono" id="pct-${emotion}">0.0%</span>
                </div>
                <div class="meter-track">
                    <div class="meter-fill" id="fill-${emotion}" style="width: 0%;"></div>
                </div>
            `;
            metersListEl.appendChild(row);
        });
    }

    /**
     * Starts webcam stream & initializes WebSocket / REST fallback
     */
    async function startMonitoringSession() {
        try {
            systemStatusText.textContent = 'INITIALIZING CAMERA...';
            viewportOverlay.style.opacity = '1';

            mediaStream = await navigator.mediaDevices.getUserMedia({
                video: {
                    width: { ideal: 640 },
                    height: { ideal: 480 },
                    facingMode: 'user'
                },
                audio: false
            });

            video.srcObject = mediaStream;
            await video.play();

            // Match canvas overlay dimensions to video feed
            overlayCanvas.width = video.videoWidth || 640;
            overlayCanvas.height = video.videoHeight || 480;
            hiddenCanvas.width = 320; // Compressed frame for fast low-bandwidth stream
            hiddenCanvas.height = 240;

            viewportOverlay.style.opacity = '0';
            setTimeout(() => viewportOverlay.style.display = 'none', 300);

            isMonitoring = true;
            toggleBtn.classList.add('active');
            toggleBtnText.textContent = 'STOP MONITORING';
            systemStatusDot.classList.add('live');
            systemStatusText.textContent = 'MONITORING LIVE';
            dominantStatusEl.textContent = 'ACTIVE';

            connectWebSocket();

            // Fallback frame interval (~10 FPS / 100ms)
            frameIntervalId = setInterval(captureAndSendFrame, 100);

        } catch (err) {
            console.error("[EmotionSense] Camera Access Error:", err);
            systemStatusText.textContent = 'CAMERA ERROR';
            overlayTitle.textContent = 'Camera Access Denied';
            overlayDesc.textContent = 'Please enable camera permissions in your browser address bar to use real-time monitoring.';
            viewportOverlay.style.display = 'flex';
            viewportOverlay.style.opacity = '1';
        }
    }

    /**
     * Stops webcam stream and resets UI state
     */
    function stopMonitoringSession() {
        isMonitoring = false;

        if (frameIntervalId) {
            clearInterval(frameIntervalId);
            frameIntervalId = null;
        }

        if (ws) {
            ws.close();
            ws = null;
        }

        if (mediaStream) {
            mediaStream.getTracks().forEach(track => track.stop());
            mediaStream = null;
        }

        video.srcObject = null;
        clearCanvasOverlay();

        viewportOverlay.style.display = 'flex';
        setTimeout(() => viewportOverlay.style.opacity = '1', 10);
        overlayTitle.textContent = 'Monitoring Suspended';
        overlayDesc.textContent = 'Click Start Monitoring to resume camera stream and facial emotion classification.';

        toggleBtn.classList.remove('active');
        toggleBtnText.textContent = 'START MONITORING';
        systemStatusDot.classList.remove('live');
        systemStatusText.textContent = 'SYSTEM STANDBY';
        dominantStatusEl.textContent = 'INACTIVE';
        fpsBadge.textContent = '0.0 FPS';
        faceStatusBanner.classList.add('hidden');

        // Reset probabilities
        EMOTIONS_LIST.forEach(e => smoothedEmotions[e] = 0.0);
        updateAnalyticsUI(null, null, 0.0, 0.0, false);
    }

    /**
     * Establishes WebSocket connection to backend endpoint /ws/predict
     */
    function connectWebSocket() {
        const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
        const wsUrl = `${protocol}//${window.location.host}/ws/predict`;

        ws = new WebSocket(wsUrl);

        ws.onopen = () => {
            console.log("[WebSocket] Connection established.");
            telProtocolEl.textContent = "WebSocket";
        };

        ws.onmessage = (event) => {
            try {
                const data = JSON.parse(event.data);
                handlePredictionResponse(data);
            } catch (e) {
                console.error("[WebSocket] Parse error:", e);
            }
        };

        ws.onerror = (err) => {
            console.warn("[WebSocket] Connection error. Switching to REST fallback:", err);
            telProtocolEl.textContent = "HTTP REST";
        };

        ws.onclose = () => {
            console.log("[WebSocket] Connection closed.");
        };
    }

    /**
     * Captures frame from video feed, downscales, and sends via WebSocket or HTTP POST
     */
    function captureAndSendFrame() {
        if (!isMonitoring || video.readyState < 2) return;

        hiddenCtx.drawImage(video, 0, 0, hiddenCanvas.width, hiddenCanvas.height);
        const base64Image = hiddenCanvas.toDataURL('image/jpeg', 0.7);

        frameCount++;

        if (ws && ws.readyState === WebSocket.OPEN) {
            ws.send(JSON.stringify({ image: base64Image }));
        } else {
            // HTTP REST Fallback
            fetch('/predict', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ image: base64Image })
            })
            .then(res => res.json())
            .then(data => handlePredictionResponse(data))
            .catch(err => console.warn("[REST] Predict error:", err));
        }
    }

    /**
     * Processes predictions, applies Exponential Moving Average (EMA) smoothing,
     * draws canvas bounding boxes, and updates UI meters.
     */
    function handlePredictionResponse(data) {
        const now = performance.now();
        currentFps = Math.round(1000 / Math.max(now - lastPredictTime, 1) * 10) / 10;
        lastPredictTime = now;

        fpsBadge.textContent = `${currentFps.toFixed(1)} FPS`;
        telFpsEl.textContent = `${currentFps.toFixed(1)} FPS`;
        telFramesEl.textContent = frameCount.toString();
        telInferenceEl.textContent = `${data.inference_ms ? data.inference_ms.toFixed(1) : '0.0'} ms`;

        if (!data.face_detected) {
            clearCanvasOverlay();
            faceStatusBanner.classList.remove('hidden');
            faceStatusMsg.textContent = 'SEARCHING FOR FACE...';

            // Decay probabilities smoothly towards zero
            EMOTIONS_LIST.forEach(e => {
                smoothedEmotions[e] *= (1.0 - alphaSmoothing);
            });

            updateAnalyticsUI(null, smoothedEmotions, 0.0, data.inference_ms, false);
            return;
        }

        faceStatusBanner.classList.add('hidden');

        // Draw 1px target bounding box on overlay canvas
        if (data.bounding_box) {
            drawFaceBoundingBox(data.bounding_box, data.dominant_emotion, data.confidence);
        }

        // Apply EMA Probability Smoothing
        const rawEmotions = data.emotions;
        EMOTIONS_LIST.forEach(e => {
            const rawVal = rawEmotions[e] || 0.0;
            if (alphaSmoothing >= 1.0) {
                smoothedEmotions[e] = rawVal;
            } else {
                smoothedEmotions[e] = (alphaSmoothing * rawVal) + ((1.0 - alphaSmoothing) * smoothedEmotions[e]);
            }
        });

        // Determine dominant emotion from smoothed vector
        let topEmotion = 'neutral';
        let maxVal = -1;
        EMOTIONS_LIST.forEach(e => {
            if (smoothedEmotions[e] > maxVal) {
                maxVal = smoothedEmotions[e];
                topEmotion = e;
            }
        });

        updateAnalyticsUI(topEmotion, smoothedEmotions, maxVal, data.inference_ms, true);
    }

    /**
     * Draws crisp 1px face bounding box with corner reticle brackets & floating tag
     */
    function drawFaceBoundingBox(bbox, dominantEmotion, confidence) {
        clearCanvasOverlay();

        const canvasWidth = overlayCanvas.width;
        const canvasHeight = overlayCanvas.height;

        // Scale bounding box coordinates from backend frame to canvas size
        const scaleX = canvasWidth / (bbox.frame_width || 320);
        const scaleY = canvasHeight / (bbox.frame_height || 240);

        const x = bbox.x * scaleX;
        const y = bbox.y * scaleY;
        const w = bbox.w * scaleX;
        const h = bbox.h * scaleY;

        // 1. Crisp 1px thin outer rectangle
        overlayCtx.strokeStyle = 'rgba(30, 41, 59, 0.85)';
        overlayCtx.lineWidth = 1;
        overlayCtx.strokeRect(x, y, w, h);

        // 2. Corner Bracket Accent Lines (Length 12px)
        const cornerLen = Math.min(16, w * 0.2);
        overlayCtx.strokeStyle = '#1E293B';
        overlayCtx.lineWidth = 2;

        // Top-Left
        overlayCtx.beginPath();
        overlayCtx.moveTo(x, y + cornerLen);
        overlayCtx.lineTo(x, y);
        overlayCtx.lineTo(x + cornerLen, y);
        overlayCtx.stroke();

        // Top-Right
        overlayCtx.beginPath();
        overlayCtx.moveTo(x + w - cornerLen, y);
        overlayCtx.lineTo(x + w, y);
        overlayCtx.lineTo(x + w, y + cornerLen);
        overlayCtx.stroke();

        // Bottom-Left
        overlayCtx.beginPath();
        overlayCtx.moveTo(x, y + h - cornerLen);
        overlayCtx.lineTo(x, y + h);
        overlayCtx.lineTo(x + cornerLen, y + h);
        overlayCtx.stroke();

        // Bottom-Right
        overlayCtx.beginPath();
        overlayCtx.moveTo(x + w - cornerLen, y + h);
        overlayCtx.lineTo(x + w, y + h);
        overlayCtx.lineTo(x + w, y + h - cornerLen);
        overlayCtx.stroke();

        // 3. Floating Tag Banner Above Face Bounding Box
        const confPct = Math.round((confidence || 0) * 100);
        const tagText = `FACE DETECTED [${(dominantEmotion || 'DETECTED').toUpperCase()} ${confPct}%]`;
        
        overlayCtx.font = '500 10px "IBM Plex Mono", monospace';
        const textMetrics = overlayCtx.measureText(tagText);
        const tagWidth = textMetrics.width + 12;
        const tagHeight = 18;
        const tagY = Math.max(0, y - tagHeight - 4);

        overlayCtx.fillStyle = 'rgba(15, 23, 42, 0.9)';
        overlayCtx.fillRect(x, tagY, tagWidth, tagHeight);

        overlayCtx.fillStyle = '#FFFFFF';
        overlayCtx.fillText(tagText, x + 6, tagY + 12);
    }

    function clearCanvasOverlay() {
        overlayCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
    }

    /**
     * Dynamically updates primary classification readout and re-orders probability meters
     */
    function updateAnalyticsUI(dominant, emotionsMap, topConfidence, inferenceMs, faceDetected) {
        const lowConfidenceHintEl = document.getElementById('lowConfidenceHint');

        if (!faceDetected || !dominant) {
            dominantEmotionEl.textContent = 'STANDBY';
            dominantPercentageEl.textContent = '0.0%';
            confidenceScoreEl.textContent = '0.0000';
            if (lowConfidenceHintEl) lowConfidenceHintEl.classList.add('hidden');
            return;
        }

        // Toggle Low-Confidence UI hint state when top confidence < 30%
        if (topConfidence < 0.30) {
            if (lowConfidenceHintEl) lowConfidenceHintEl.classList.remove('hidden');
        } else {
            if (lowConfidenceHintEl) lowConfidenceHintEl.classList.add('hidden');
        }

        // Update Dominant Readout
        dominantEmotionEl.textContent = DISPLAY_NAMES[dominant] || dominant.toUpperCase();
        dominantPercentageEl.textContent = `${(topConfidence * 100).toFixed(1)}%`;
        confidenceScoreEl.textContent = topConfidence.toFixed(4);

        // Sort emotions by probability descending for ranked list
        const sortedEmotions = [...EMOTIONS_LIST].sort((a, b) => (emotionsMap[b] || 0) - (emotionsMap[a] || 0));

        // Re-order and update meter bars in DOM
        sortedEmotions.forEach((emotion, rank) => {
            const row = document.getElementById(`meter-row-${emotion}`);
            const pctEl = document.getElementById(`pct-${emotion}`);
            const fillEl = document.getElementById(`fill-${emotion}`);
            const labelEl = document.getElementById(`label-${emotion}`);

            if (!row) return;

            // Move row position in parent list
            metersListEl.appendChild(row);

            const prob = emotionsMap[emotion] || 0.0;
            const pctStr = (prob * 100).toFixed(1) + '%';

            pctEl.textContent = pctStr;
            fillEl.style.width = `${Math.max(1, Math.min(100, prob * 100))}%`;

            // Apply tonal color scale based on rank
            fillEl.classList.remove('top-rank', 'low-rank');
            labelEl.classList.remove('top-rank');

            if (rank === 0 && prob > 0.15) {
                fillEl.classList.add('top-rank');
                labelEl.classList.add('top-rank');
            } else if (prob < 0.08) {
                fillEl.classList.add('low-rank');
            }
        });
    }
});


