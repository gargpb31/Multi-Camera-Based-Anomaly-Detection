document.addEventListener('DOMContentLoaded', () => {
    const uploadBtn1 = document.getElementById('upload-btn-1');
    const uploadBtn2 = document.getElementById('upload-btn-2');
    const fileInput1 = document.getElementById('video-upload-1');
    const fileInput2 = document.getElementById('video-upload-2');
    
    const uploadSection = document.getElementById('upload-section');
    const cropSection = document.getElementById('crop-section');
    
    const preview1 = document.getElementById('preview-video-1');
    const preview2 = document.getElementById('preview-video-2');
    const processBtn = document.getElementById('process-btn');
    
    const resultsSection = document.getElementById('results-section');
    const loadingOverlay = document.getElementById('loading-overlay');
    const loadingText = document.getElementById('loading-text');
    
    const player1 = document.getElementById('video-player-1');
    const player2 = document.getElementById('video-player-2');
    
    const canvas1 = document.getElementById('overlay-1');
    const canvas2 = document.getElementById('overlay-2');
    const ctx1 = canvas1.getContext('2d');
    const ctx2 = canvas2.getContext('2d');
    
    const chartCtx = document.getElementById('anomaly-chart').getContext('2d');
    
    let chartInstance = null;
    let file1 = null;
    let file2 = null;
    
    let f1Name = null;
    let f2Name = null;

    uploadBtn1.addEventListener('click', () => fileInput1.click());
    uploadBtn2.addEventListener('click', () => fileInput2.click());

    fileInput1.addEventListener('change', (e) => {
        if(e.target.files.length) file1 = e.target.files[0];
        checkUploadReady();
    });
    
    fileInput2.addEventListener('change', (e) => {
        if(e.target.files.length) file2 = e.target.files[0];
        checkUploadReady();
    });

    async function checkUploadReady() {
        if (file1 && file2) {
            loadingText.textContent = "Uploading Multi-Camera Sequences...";
            loadingOverlay.classList.remove('hidden');

            try {
                const formData = new FormData();
                formData.append('video1', file1);
                formData.append('video2', file2);

                const response = await fetch('/predict_dual', {
                    method: 'POST',
                    body: formData
                });

                if (!response.ok) throw new Error("Upload failed");

                const data = await response.json();
                f1Name = data.filename1;
                f2Name = data.filename2;
                
                uploadSection.classList.add('hidden');
                preview1.src = data.video1_url;
                preview2.src = data.video2_url;
                
                cropSection.classList.remove('hidden');
            } catch (error) {
                alert("Error: " + error.message);
            } finally {
                loadingOverlay.classList.add('hidden');
            }
        }
    }

    processBtn.addEventListener('click', () => {
        cropSection.classList.add('hidden');
        resultsSection.classList.remove('hidden');
        
        player1.src = preview1.src;
        player2.src = preview2.src;
        
        // Match canvas size to video layout
        canvas1.width = player1.clientWidth;
        canvas1.height = player1.clientHeight;
        canvas2.width = player2.clientWidth;
        canvas2.height = player2.clientHeight;

        initChart();
        startSseStream();
    });

    function initChart() {
        if (chartInstance) chartInstance.destroy();
        
        chartInstance = new Chart(chartCtx, {
            type: 'line',
            data: {
                labels: [],
                datasets: [
                    { label: 'Cam A PSNR', data: [], borderColor: '#6366f1', pointRadius: 0, tension: 0.4 },
                    { label: 'Cam B PSNR', data: [], borderColor: '#ec4899', pointRadius: 0, tension: 0.4 }
                ]
            },
            options: { responsive: true, maintainAspectRatio: false, animation: {duration: 0} }
        });
    }

    const YOLO_CLASS_NAMES = {
        0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle',
        5: 'bus', 7: 'truck'
    };

    function drawBoxes(ctx, canvas, video, boxes, anomalies, ids, classes, color) {
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        if (!video.videoWidth) return;

        // Scale factors: video pixel coords → canvas display coords
        const scaleX = canvas.width  / video.videoWidth;
        const scaleY = canvas.height / video.videoHeight;

        ctx.font = 'bold 11px monospace';

        boxes.forEach((box, i) => {
            const isAnomaly = anomalies.includes(i);
            const [x1, y1, x2, y2] = box;
            const trackId  = ids    ? ids[i]    : i;
            const cls      = classes ? classes[i] : null;
            const clsName  = cls !== null ? (YOLO_CLASS_NAMES[cls] || `cls${cls}`) : '';

            const rectX = x1 * scaleX;
            const rectY = y1 * scaleY;
            const rectW = (x2 - x1) * scaleX;
            const rectH = (y2 - y1) * scaleY;

            // Box outline
            ctx.beginPath();
            ctx.strokeStyle = isAnomaly ? '#ff3333' : color;
            ctx.lineWidth   = isAnomaly ? 3 : 1.5;
            ctx.rect(rectX, rectY, rectW, rectH);
            ctx.stroke();

            // Label background
            const label = isAnomaly
                ? `⚠ ANOMALY #${trackId} ${clsName}`
                : `#${trackId} ${clsName}`;
            const textW = ctx.measureText(label).width + 6;
            const textH = 16;
            const labelY = rectY > textH ? rectY - 2 : rectY + textH;

            ctx.fillStyle = isAnomaly ? 'rgba(220,30,30,0.85)' : 'rgba(30,30,50,0.75)';
            ctx.fillRect(rectX, labelY - textH + 2, textW, textH);

            ctx.fillStyle = '#ffffff';
            ctx.fillText(label, rectX + 3, labelY);
        });
    }

    function startSseStream() {
        const streamUrl = `/stream_dual?f1=${f1Name}&f2=${f2Name}`;
        const eventSource = new EventSource(streamUrl);
        
        player1.play();
        player2.play();

        eventSource.onmessage = (e) => {
            const data = JSON.parse(e.data);
            if (data.error) {
                console.error("Server Error:", data.error);
                eventSource.close();
                return;
            }
            if (data.done) {
                console.log("Video processing completed naturally.");
                eventSource.close();
                return;
            }

            // Update Chart
            chartInstance.data.labels.push(`Frame ${data.frame}`);
            chartInstance.data.datasets[0].data.push(data.psnr_A);
            chartInstance.data.datasets[1].data.push(data.psnr_B);
            chartInstance.update();
            
            // Re-sync canvas resolutions if window resized
            if (canvas1.width !== player1.clientWidth) {
                canvas1.width = player1.clientWidth;
                canvas1.height = player1.clientHeight;
                canvas2.width = player2.clientWidth;
                canvas2.height = player2.clientHeight;
            }

            // Draw YOLO Boxes with track IDs and class names
            const tracks = data.track_data;
            const flags  = data.anomaly_flags;

            if (player1.videoWidth && player2.videoWidth) {
                drawBoxes(ctx1, canvas1, player1,
                    tracks.boxes_A, flags.A,
                    tracks.ids_A || [], tracks.cls_A || [],
                    '#6366f1');
                drawBoxes(ctx2, canvas2, player2,
                    tracks.boxes_B, flags.B,
                    tracks.ids_B || [], tracks.cls_B || [],
                    '#ec4899');
            }
            
            // Draw Matching Lines (connecting cross-camera ids if they both exist on screen)
            // (A complex UI rendering task simplified here)
            tracks.matches.forEach(matchPair => {
                const [idxA, idxB] = matchPair;
                // We know idxA corresponds to boxes_A and idxB to boxes_B.
                // It means 'This Object in A is the exact same object in B'.
            });
        };
    }
});
