
// DOM Elements
const video = document.getElementById('webcam');
const canvas = document.getElementById('output-canvas');
const ctx = canvas.getContext('2d');

const btnToggleCamera = document.getElementById('btn-toggle-camera');
const statusDot = document.getElementById('status-dot');
const statusText = document.getElementById('status-text');

const statFps = document.getElementById('stat-fps');
const statLatency = document.getElementById('stat-latency');
const statFaces = document.getElementById('stat-faces');

const cropPlaceholder = document.getElementById('crop-placeholder');
const canvasCrop = document.getElementById('canvas-crop');
const ctxCrop = canvasCrop.getContext('2d');

const barMaskOn = document.getElementById('bar-mask-on');
const barNoMask = document.getElementById('bar-no-mask');
const valMaskOn = document.getElementById('val-mask-on');
const valNoMask = document.getElementById('val-no-mask');

const overlayPlaceholder = document.getElementById('overlay-placeholder');

// Global variables for models and state
let faceModel = null;
let maskModel = null;
let isStreaming = false;
let animationFrameId = null;

// FPS & Latency stats tracking
let lastFrameTime = performance.now();
let frameCount = 0;
let fps = 0;

// Helper to draw a rounded rectangle
function drawRoundedRect(ctx, x, y, width, height, radius) {
    ctx.beginPath();
    ctx.moveTo(x + radius, y);
    ctx.lineTo(x + width - radius, y);
    ctx.quadraticCurveTo(x + width, y, x + width, y + radius);
    ctx.lineTo(x + width, y + height - radius);
    ctx.quadraticCurveTo(x + width, y + height, x + width - radius, y + height);
    ctx.lineTo(x + radius, y + height);
    ctx.quadraticCurveTo(x, y + height, x, y + height - radius);
    ctx.lineTo(x, y + radius);
    ctx.quadraticCurveTo(x, y, x + radius, y);
    ctx.closePath();
}

// Load both models sequentially on page startup
async function initModels() {
    try {
        updateStatus('loading', 'Loading Face Net (BlazeFace)...');
        faceModel = await blazeface.load();
        
        updateStatus('loading', 'Loading Mask Classifier...');
        // Load the converted tfjs model saved in the workspace as a Graph Model
        maskModel = await tf.loadGraphModel('model/tfjs_model/model.json');
        
        updateStatus('success', 'Ready to Scan');
        btnToggleCamera.disabled = false;
        console.log("Models loaded successfully. System online.");
    } catch (error) {
        console.error("Initialization error:", error);
        updateStatus('error', 'Failed to load models. Refresh page.');
        const debugLog = document.getElementById('debug-error-log');
        if (debugLog) {
            debugLog.textContent = `Init Error: ${error.message || error}`;
            debugLog.classList.remove('hidden');
        }
    }
}

function updateStatus(state, message) {
    statusText.textContent = message;
    statusDot.className = 'status-dot'; // reset
    
    if (state === 'loading') {
        statusDot.classList.add('status-loading');
    } else if (state === 'success') {
        statusDot.classList.add('status-active');
    } else if (state === 'error') {
        statusDot.classList.add('status-stopped');
    }
}

// Camera Toggle click handler
btnToggleCamera.addEventListener('click', async () => {
    if (isStreaming) {
        stopWebcam();
    } else {
        await startWebcam();
    }
});

// Access user's camera feed
async function startWebcam() {
    try {
        const stream = await navigator.mediaDevices.getUserMedia({
            video: {
                width: { ideal: 640 },
                height: { ideal: 480 },
                facingMode: 'user'
            },
            audio: false
        });
        
        video.srcObject = stream;
        isStreaming = true;
        
        // Update Buttons
        btnToggleCamera.innerHTML = '<span class="btn-icon">⏹️</span><span class="btn-text">Stop Detector</span>';
        btnToggleCamera.className = 'btn btn-danger';
        overlayPlaceholder.classList.add('hidden');
        
        const startStream = () => {
            video.play();
            canvas.width = video.videoWidth || 640;
            canvas.height = video.videoHeight || 480;
            lastFrameTime = performance.now();
            if (animationFrameId) {
                cancelAnimationFrame(animationFrameId);
            }
            detectionLoop();
            console.log("Camera started. Video resolution:", video.videoWidth, "x", video.videoHeight);
        };

        // Check if metadata is already loaded (avoids race condition)
        if (video.readyState >= 1 && video.videoWidth > 0) {
            startStream();
        } else {
            video.onloadedmetadata = startStream;
        }
    } catch (error) {
        console.error("Webcam access error:", error);
        alert("Could not access camera. Please check camera permissions.");
    }
}

// Stop camera stream
function stopWebcam() {
    isStreaming = false;
    if (animationFrameId) {
        cancelAnimationFrame(animationFrameId);
    }
    
    const stream = video.srcObject;
    if (stream) {
        stream.getTracks().forEach(track => track.stop());
    }
    video.srcObject = null;
    
    // Clear canvas
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    
    // Reset Buttons and overlays
    btnToggleCamera.innerHTML = '<span class="btn-icon">📹</span><span class="btn-text">Start Detector</span>';
    btnToggleCamera.className = 'btn btn-primary';
    overlayPlaceholder.classList.remove('hidden');
    
    // Reset Stats
    statFps.textContent = '0';
    statLatency.textContent = '0 ms';
    statFaces.textContent = '0';
    
    // Reset diagnostics
    cropPlaceholder.classList.remove('hidden');
    canvasCrop.classList.add('hidden');
    barMaskOn.style.width = '0%';
    barNoMask.style.width = '0%';
    valMaskOn.textContent = '0%';
    valNoMask.textContent = '0%';
    console.log("Camera stream stopped.");
}

// Real-time detection frame loop
async function detectionLoop() {
    if (!isStreaming) return;
    
    // Ensure canvas resolution matches video dimensions dynamically
    if (video.videoWidth > 0 && (canvas.width !== video.videoWidth || canvas.height !== video.videoHeight)) {
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
    }
    
    // 1. Perform face localization using BlazeFace on the video stream
    let faces = [];
    try {
        faces = await faceModel.estimateFaces(video, false);
    } catch (e) {
        console.error("Face detection error:", e);
        const debugLog = document.getElementById('debug-error-log');
        if (debugLog) {
            debugLog.textContent = `Detection Error: ${e.message || e}`;
            debugLog.classList.remove('hidden');
        }
    }
    
    statFaces.textContent = faces.length;
    
    // Collect predictions for all faces
    const facePredictions = [];
    
    if (faces.length > 0) {
        cropPlaceholder.classList.add('hidden');
        canvasCrop.classList.remove('hidden');
        
        for (let i = 0; i < faces.length; i++) {
            const face = faces[i];
            const startX = Math.max(0, face.topLeft[0]);
            const startY = Math.max(0, face.topLeft[1]);
            const endX = Math.min(canvas.width, face.bottomRight[0]);
            const endY = Math.min(canvas.height, face.bottomRight[1]);
            const faceWidth = endX - startX;
            const faceHeight = endY - startY;
            
            if (faceWidth <= 0 || faceHeight <= 0) continue;
            
            // Extract crop from the video element directly
            ctxCrop.clearRect(0, 0, canvasCrop.width, canvasCrop.height);
            ctxCrop.drawImage(video, startX, startY, faceWidth, faceHeight, 0, 0, canvasCrop.width, canvasCrop.height);
            
            // 2. Preprocess crop & perform mask classification
            const latencyStart = performance.now();
            
            let scores = [0.5, 0.5]; // Default scores
            try {
                const predictions = tf.tidy(() => {
                    let imgTensor = tf.browser.fromPixels(canvasCrop);
                    
                    // Preprocessing matching Python model training (resize to 224x224 and scale to [0, 1])
                    imgTensor = tf.image.resizeBilinear(imgTensor, [224, 224]);
                    imgTensor = imgTensor.toFloat().div(255.0);
                    
                    // Add batch dimension
                    const batchedTensor = imgTensor.expandDims(0);
                    
                    // Return prediction probabilities
                    return maskModel.predict(batchedTensor);
                });
                
                scores = await predictions.data();
                predictions.dispose(); // clean up output tensor
            } catch (e) {
                console.error("Classification error:", e);
                const debugLog = document.getElementById('debug-error-log');
                if (debugLog) {
                    debugLog.textContent = `Classification Error: ${e.message || e}`;
                    debugLog.classList.remove('hidden');
                }
                continue; // Skip this face on error
            }
            
            const latencyEnd = performance.now();
            const latency = Math.round(latencyEnd - latencyStart);
            statLatency.textContent = `${latency} ms`;
            
            facePredictions.push({
                face,
                startX,
                startY,
                faceWidth,
                faceHeight,
                scores
            });
        }
    }
        // 3. Draw video frame onto output canvas (mirrored internally so webcam looks natural)
    ctx.save();
    ctx.translate(canvas.width, 0);
    ctx.scale(-1, 1);
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    ctx.restore();
    
    // 4. Draw bounding boxes and landmarks SYNCHRONOUSLY to prevent canvas frame clearing
    if (facePredictions.length > 0) {
        let primaryFaceProcessed = false;
        
        facePredictions.forEach(({ face, startX, startY, faceWidth, faceHeight, scores }) => {
            // Output layout has 2 classes: Index 0: Mask On, Index 1: No Mask
            const maskOnScore = scores[0];
            const noMaskScore = scores[1];
            
            // Determine labels and color coding
            const labelIdx = maskOnScore > noMaskScore ? 0 : 1;
            const confidence = scores[labelIdx];
            const labelText = labelIdx === 0 ? "Mask On" : "No Mask";
            const color = labelIdx === 0 ? "#10b981" : "#f43f5e"; // emerald green vs coral red
            const colorGlow = labelIdx === 0 ? "rgba(16, 185, 129, 0.25)" : "rgba(244, 63, 94, 0.25)";
            
            // Since the canvas background is mirrored internally, we flip the horizontal coordinates for drawings
            const mirroredStartX = canvas.width - (startX + faceWidth);
            
            // Draw rounded bounding box
            ctx.save();
            ctx.strokeStyle = color;
            ctx.lineWidth = 3;
            // Add a subtle drop shadow/glow to the bounding box
            ctx.shadowColor = color;
            ctx.shadowBlur = 10;
            const radius = Math.min(10, faceWidth / 2, faceHeight / 2);
            drawRoundedRect(ctx, mirroredStartX, startY, faceWidth, faceHeight, radius);
            ctx.stroke();
            ctx.restore();
            
            // Draw label text background (pill badge shape)
            ctx.save();
            ctx.fillStyle = color;
            ctx.font = "600 12px 'Inter', sans-serif";
            const textString = `${labelText}: ${(confidence * 100).toFixed(0)}%`;
            const textWidth = ctx.measureText(textString).width;
            
            // Draw pill shape label background
            ctx.beginPath();
            drawRoundedRect(ctx, mirroredStartX, startY - 26, textWidth + 18, 20, 6);
            ctx.fill();
            
            // Draw label text (it reads left-to-right normally because it is NOT mirrored!)
            ctx.fillStyle = "#ffffff";
            ctx.fillText(textString, mirroredStartX + 9, startY - 12);
            ctx.restore();
            
            // Draw High-Tech Face Landmark Nodes & Connection Lines
            if (face.landmarks && face.landmarks.length === 6) {
                const connections = [
                    [0, 1], // eye to eye
                    [0, 2], // eye to nose
                    [1, 2], // eye to nose
                    [2, 3], // nose to mouth
                    [0, 4], // eye to ear
                    [1, 5], // eye to ear
                    [3, 4], // mouth to ear
                    [3, 5]  // mouth to ear
                ];
                
                // Draw connection wire lines
                ctx.save();
                connections.forEach(([a, b]) => {
                    const ptA = face.landmarks[a];
                    const ptB = face.landmarks[b];
                    if (ptA && ptB) {
                        ctx.beginPath();
                        ctx.moveTo(canvas.width - ptA[0], ptA[1]);
                        ctx.lineTo(canvas.width - ptB[0], ptB[1]);
                        ctx.strokeStyle = color + "50"; // ~30% opacity
                        ctx.lineWidth = 1.5;
                        ctx.stroke();
                    }
                });
                ctx.restore();
                
                // Draw glowing dots at key landmarks
                ctx.save();
                face.landmarks.forEach((landmark) => {
                    const lx = canvas.width - landmark[0];
                    const ly = landmark[1];
                    
                    // Outer glow circle
                    ctx.beginPath();
                    ctx.arc(lx, ly, 6, 0, 2 * Math.PI);
                    ctx.fillStyle = colorGlow;
                    ctx.fill();
                    
                    // Inner white core dot
                    ctx.beginPath();
                    ctx.arc(lx, ly, 2.5, 0, 2 * Math.PI);
                    ctx.fillStyle = "#ffffff";
                    ctx.fill();
                });
                ctx.restore();
            }
            
            // Update sidebar diagnostic panel charts with the first face details
            if (!primaryFaceProcessed) {
                barMaskOn.style.width = `${(maskOnScore * 100).toFixed(0)}%`;
                barNoMask.style.width = `${(noMaskScore * 100).toFixed(0)}%`;
                valMaskOn.textContent = `${(maskOnScore * 100).toFixed(0)}%`;
                valNoMask.textContent = `${(noMaskScore * 100).toFixed(0)}%`;
                primaryFaceProcessed = true;
            }
        });
    } else {
        // Reset diagnostics when no faces are in the frame
        cropPlaceholder.classList.remove('hidden');
        canvasCrop.classList.add('hidden');
        barMaskOn.style.width = '0%';
        barNoMask.style.width = '0%';
        valMaskOn.textContent = '0%';
        valNoMask.textContent = '0%';
    }
    
    // Update FPS count
    frameCount++;
    const currentTime = performance.now();
    if (currentTime - lastFrameTime >= 1000) {
        fps = Math.round((frameCount * 1000) / (currentTime - lastFrameTime));
        statFps.textContent = fps;
        frameCount = 0;
        lastFrameTime = currentTime;
    }
    
    // Call the loop recursively on next screen refresh frame
    animationFrameId = requestAnimationFrame(detectionLoop);
}

// Initialise application on page load
initModels();
