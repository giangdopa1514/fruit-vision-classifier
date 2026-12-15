(() => {
    const state = {
        activeTab: document.body.dataset.initialTab || "classify",
        currentFile: null,
        currentPreviewUrl: null,
        lastPrediction: null,
        activeModelView: "ensemble",
        webcamStream: null,
        webcamTimer: null,
        webcamBusy: false,
    };

    const classIndexMap = new Map();

    // Elements
    const navTabs = document.querySelectorAll(".nav-tab");
    const panels = {
        classify: document.getElementById("panel-classify"),
        gradcam: document.getElementById("panel-gradcam"),
        webcam: document.getElementById("panel-webcam"),
        classes: document.getElementById("panel-classes"),
    };

    const healthPill = document.getElementById("health-pill");
    const healthText = document.getElementById("health-text");

    // Classify elements
    const dropzone = document.getElementById("classify-dropzone");
    const fileInput = document.getElementById("classify-file-input");
    const placeholder = document.getElementById("classify-placeholder");
    const previewImg = document.getElementById("classify-preview");
    const topkSelect = document.getElementById("topk-select");
    const runClassifyBtn = document.getElementById("run-classify-btn");
    const classifyEmpty = document.getElementById("classify-empty");
    const classifyLoading = document.getElementById("classify-loading");
    const classifyError = document.getElementById("classify-error");
    const classifyResults = document.getElementById("classify-results");
    const classifyLatency = document.getElementById("classify-latency");
    const verdictLabel = document.getElementById("verdict-label");
    const verdictCategory = document.getElementById("verdict-category");
    const verdictDims = document.getElementById("verdict-dimensions");
    const verdictConf = document.getElementById("verdict-confidence");
    const barsContainer = document.getElementById("bars-container");
    const modelTabs = document.querySelectorAll(".model-tab");
    const sendToGradcamBtn = document.getElementById("send-to-gradcam-btn");

    // Grad-CAM elements
    const gradcamFileInput = document.getElementById("gradcam-file-input");
    const gradcamFilename = document.getElementById("gradcam-filename");
    const gradcamModelSelect = document.getElementById("gradcam-model-select");
    const gradcamAlpha = document.getElementById("gradcam-alpha");
    const gradcamAlphaVal = document.getElementById("gradcam-alpha-val");
    const runGradcamBtn = document.getElementById("run-gradcam-btn");
    const gradcamEmpty = document.getElementById("gradcam-empty");
    const gradcamLoading = document.getElementById("gradcam-loading");
    const gradcamError = document.getElementById("gradcam-error");
    const gradcamResults = document.getElementById("gradcam-results");
    const gradcamLatency = document.getElementById("gradcam-latency");
    const gradcamOrigImg = document.getElementById("gradcam-orig-img");
    const gradcamHeatImg = document.getElementById("gradcam-heat-img");
    const gradcamTargetLabel = document.getElementById("gradcam-target-label");
    const gradcamTargetConf = document.getElementById("gradcam-target-conf");
    const gradcamTopChips = document.getElementById("gradcam-top-chips");

    // Webcam elements
    const webcamVideo = document.getElementById("webcam-video");
    const webcamCanvas = document.getElementById("webcam-canvas");
    const webcamPlaceholder = document.getElementById("webcam-placeholder");
    const webcamToggleBtn = document.getElementById("webcam-toggle-btn");
    const webcamSnapBtn = document.getElementById("webcam-snap-btn");
    const webcamInterval = document.getElementById("webcam-interval");
    const webcamStatusBadge = document.getElementById("webcam-status-badge");
    const webcamError = document.getElementById("webcam-error");
    const webcamLatency = document.getElementById("webcam-latency");
    const webcamResultsEmpty = document.getElementById("webcam-results-empty");
    const webcamResults = document.getElementById("webcam-results");
    const webcamTopLabel = document.getElementById("webcam-top-label");
    const webcamTopCat = document.getElementById("webcam-top-cat");
    const webcamTopConf = document.getElementById("webcam-top-conf");
    const webcamBars = document.getElementById("webcam-bars");

    // Classes filter elements
    const classSearch = document.getElementById("class-search");
    const filterPills = document.querySelectorAll(".filter-pill");
    const classCards = document.querySelectorAll(".class-card");

    function switchTab(tabName) {
        if (!panels[tabName]) return;
        if (state.activeTab === "webcam" && tabName !== "webcam") {
            stopWebcam();
        }
        state.activeTab = tabName;
        navTabs.forEach((btn) => {
            btn.classList.toggle("active", btn.dataset.tab === tabName);
        });
        Object.entries(panels).forEach(([name, el]) => {
            el.classList.toggle("hidden", name !== tabName);
        });
    }

    navTabs.forEach((btn) => {
        btn.addEventListener("click", () => switchTab(btn.dataset.tab));
    });

    async function loadHealthAndClasses() {
        try {
            const [hRes, cRes] = await Promise.all([
                fetch("/api/health"),
                fetch("/api/classes"),
            ]);
            if (hRes.ok) {
                const health = await hRes.json();
                healthPill.classList.toggle("offline", !health.models_loaded);
                healthText.textContent = health.models_loaded
                    ? `${health.available_models.length} Models Ready`
                    : "Loading...";
            }
            if (cRes.ok) {
                const data = await cRes.json();
                data.classes.forEach((item, idx) => {
                    classIndexMap.set(item.raw_label, idx);
                });
            }
        } catch {
            healthPill.classList.add("offline");
            healthText.textContent = "Offline";
        }
    }

    function setActiveImage(file) {
        state.currentFile = file;
        if (state.currentPreviewUrl) {
            URL.revokeObjectURL(state.currentPreviewUrl);
        }
        state.currentPreviewUrl = URL.createObjectURL(file);

        previewImg.src = state.currentPreviewUrl;
        previewImg.classList.remove("hidden");
        placeholder.classList.add("hidden");
        runClassifyBtn.disabled = false;

        gradcamFilename.textContent = file.name;
        runGradcamBtn.disabled = false;
    }

    function renderBars(container, items) {
        container.innerHTML = "";
        items.forEach((item) => {
            const pct = Math.max(0, Math.min(100, item.confidence * 100));
            const row = document.createElement("div");
            row.className = "bar-row";
            row.innerHTML = `
                <div class="bar-label" title="${item.label}">${item.label}</div>
                <div class="bar-track">
                    <div class="bar-fill" style="width: ${pct.toFixed(1)}%;"></div>
                </div>
                <div class="bar-pct">${item.confidence_pct}</div>
            `;
            container.appendChild(row);
        });
    }

    function renderPredictionResults() {
        const data = state.lastPrediction;
        if (!data) return;

        verdictLabel.textContent = data.top_prediction.label;
        verdictCategory.textContent = data.top_prediction.category;
        verdictDims.textContent = `${data.image_dimensions[0]}×${data.image_dimensions[1]} px`;
        verdictConf.textContent = data.top_prediction.confidence_pct;

        classifyLatency.textContent = `${data.inference_ms} ms`;
        classifyLatency.classList.remove("hidden");

        const items = data.models[state.activeModelView] || [];
        renderBars(barsContainer, items);
    }

    async function runClassification() {
        if (!state.currentFile) return;

        classifyEmpty.classList.add("hidden");
        classifyError.classList.add("hidden");
        classifyResults.classList.add("hidden");
        classifyLoading.classList.remove("hidden");

        const formData = new FormData();
        formData.append("file", state.currentFile);

        try {
            const topK = topkSelect.value || "5";
            const res = await fetch(`/api/predict?top_k=${encodeURIComponent(topK)}`, {
                method: "POST",
                body: formData,
            });
            const payload = await res.json();
            if (!res.ok) {
                throw new Error(payload.detail || "Classification failed.");
            }
            state.lastPrediction = payload;
            renderPredictionResults();
            classifyResults.classList.remove("hidden");
        } catch (err) {
            classifyError.textContent = err.message;
            classifyError.classList.remove("hidden");
        } finally {
            classifyLoading.classList.add("hidden");
        }
    }

    // Upload interactions
    dropzone.addEventListener("click", () => fileInput.click());
    dropzone.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") {
            e.preventDefault();
            fileInput.click();
        }
    });
    dropzone.addEventListener("dragover", (e) => {
        e.preventDefault();
        dropzone.classList.add("drag-over");
    });
    dropzone.addEventListener("dragleave", () => {
        dropzone.classList.remove("drag-over");
    });
    dropzone.addEventListener("drop", (e) => {
        e.preventDefault();
        dropzone.classList.remove("drag-over");
        const file = e.dataTransfer.files[0];
        if (file) {
            setActiveImage(file);
            runClassification();
        }
    });
    fileInput.addEventListener("change", () => {
        const file = fileInput.files[0];
        if (file) {
            setActiveImage(file);
            runClassification();
        }
    });
    runClassifyBtn.addEventListener("click", runClassification);

    modelTabs.forEach((tab) => {
        tab.addEventListener("click", () => {
            modelTabs.forEach((t) => t.classList.remove("active"));
            tab.classList.add("active");
            state.activeModelView = tab.dataset.modelView;
            renderPredictionResults();
        });
    });

    // Sample gallery clicks
    document.querySelectorAll(".sample-chip").forEach((chip) => {
        chip.addEventListener("click", async () => {
            const url = chip.dataset.sampleUrl;
            const filename = chip.dataset.sampleName;
            try {
                const res = await fetch(url);
                const blob = await res.blob();
                const file = new File([blob], filename, { type: blob.type || "image/png" });
                setActiveImage(file);
                await runClassification();
            } catch {
                classifyError.textContent = "Failed to load sample image.";
                classifyError.classList.remove("hidden");
            }
        });
    });

    // Cross-tab to Grad-CAM
    sendToGradcamBtn.addEventListener("click", () => {
        switchTab("gradcam");
        if (state.currentFile) {
            runGradCam();
        }
    });

    // Grad-CAM interactions
    gradcamAlpha.addEventListener("input", () => {
        gradcamAlphaVal.textContent = `${gradcamAlpha.value}%`;
    });

    gradcamFileInput.addEventListener("change", () => {
        const file = gradcamFileInput.files[0];
        if (file) {
            setActiveImage(file);
            runGradCam();
        }
    });

    runGradcamBtn.addEventListener("click", () => runGradCam());
    gradcamModelSelect.addEventListener("change", () => {
        if (state.currentFile && !gradcamResults.classList.contains("hidden")) {
            runGradCam();
        }
    });

    async function runGradCam(classIndex = null) {
        if (!state.currentFile) return;

        gradcamEmpty.classList.add("hidden");
        gradcamError.classList.add("hidden");
        gradcamResults.classList.add("hidden");
        gradcamLoading.classList.remove("hidden");

        const formData = new FormData();
        formData.append("file", state.currentFile);
        formData.append("model_name", gradcamModelSelect.value);
        formData.append("alpha", (Number(gradcamAlpha.value) / 100).toFixed(2));
        if (classIndex !== null) {
            formData.append("class_index", String(classIndex));
        }

        try {
            const res = await fetch("/api/gradcam", {
                method: "POST",
                body: formData,
            });
            const payload = await res.json();
            if (!res.ok) {
                throw new Error(payload.detail || "Grad-CAM generation failed.");
            }

            gradcamOrigImg.src = payload.original_image;
            gradcamHeatImg.src = payload.heatmap_overlay;
            gradcamTargetLabel.textContent = payload.target_class.label;
            gradcamTargetConf.textContent = payload.target_class.confidence_pct;
            gradcamLatency.textContent = `${payload.inference_ms} ms`;
            gradcamLatency.classList.remove("hidden");

            gradcamTopChips.innerHTML = "";
            payload.top_predictions.forEach((pred) => {
                const chip = document.createElement("button");
                chip.type = "button";
                chip.className = "class-target-chip";
                if (pred.raw_label === payload.target_class.raw_label) {
                    chip.classList.add("active");
                }
                chip.textContent = `${pred.label} (${pred.confidence_pct})`;
                chip.addEventListener("click", () => {
                    const idx = classIndexMap.get(pred.raw_label);
                    if (idx !== undefined) {
                        runGradCam(idx);
                    }
                });
                gradcamTopChips.appendChild(chip);
            });

            gradcamResults.classList.remove("hidden");
        } catch (err) {
            gradcamError.textContent = err.message;
            gradcamError.classList.remove("hidden");
        } finally {
            gradcamLoading.classList.add("hidden");
        }
    }

    // Browser Webcam
    async function startWebcam() {
        webcamError.classList.add("hidden");
        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
            webcamError.textContent = "Browser webcam API is unavailable in this context.";
            webcamError.classList.remove("hidden");
            return;
        }
        try {
            const stream = await navigator.mediaDevices.getUserMedia({
                video: { facingMode: "environment", width: { ideal: 640 }, height: { ideal: 480 } },
                audio: false,
            });
            state.webcamStream = stream;
            webcamVideo.srcObject = stream;
            webcamVideo.classList.remove("hidden");
            webcamPlaceholder.classList.add("hidden");
            webcamToggleBtn.textContent = "Stop Camera";
            webcamSnapBtn.disabled = false;
            webcamStatusBadge.textContent = "Streaming";
            webcamStatusBadge.className = "badge badge-green";

            scheduleWebcamLoop();
        } catch (err) {
            webcamError.textContent = `Could not access camera: ${err.message}`;
            webcamError.classList.remove("hidden");
        }
    }

    function stopWebcam() {
        if (state.webcamTimer) {
            clearInterval(state.webcamTimer);
            state.webcamTimer = null;
        }
        if (state.webcamStream) {
            state.webcamStream.getTracks().forEach((track) => track.stop());
            state.webcamStream = null;
        }
        webcamVideo.srcObject = null;
        webcamVideo.classList.add("hidden");
        webcamPlaceholder.classList.remove("hidden");
        webcamToggleBtn.textContent = "Start Camera";
        webcamSnapBtn.disabled = true;
        webcamStatusBadge.textContent = "Camera Off";
        webcamStatusBadge.className = "badge badge-neutral";
    }

    function scheduleWebcamLoop() {
        if (state.webcamTimer) clearInterval(state.webcamTimer);
        const ms = Number(webcamInterval.value) || 1000;
        state.webcamTimer = setInterval(captureAndPredictFrame, ms);
    }

    async function captureAndPredictFrame() {
        if (!state.webcamStream || state.webcamBusy || webcamVideo.readyState < 2) return;
        state.webcamBusy = true;

        try {
            webcamCanvas.width = webcamVideo.videoWidth || 640;
            webcamCanvas.height = webcamVideo.videoHeight || 480;
            const ctx = webcamCanvas.getContext("2d");
            ctx.drawImage(webcamVideo, 0, 0, webcamCanvas.width, webcamCanvas.height);

            const blob = await new Promise((resolve) =>
                webcamCanvas.toBlob(resolve, "image/jpeg", 0.85)
            );
            if (!blob) return;

            const formData = new FormData();
            formData.append("file", blob, "webcam_frame.jpg");

            const res = await fetch("/api/predict?top_k=3", {
                method: "POST",
                body: formData,
            });
            if (!res.ok) return;
            const data = await res.json();

            webcamResultsEmpty.classList.add("hidden");
            webcamResults.classList.remove("hidden");
            webcamTopLabel.textContent = data.top_prediction.label;
            webcamTopCat.textContent = data.top_prediction.category;
            webcamTopConf.textContent = data.top_prediction.confidence_pct;
            webcamLatency.textContent = `${data.inference_ms} ms`;
            webcamLatency.classList.remove("hidden");
            renderBars(webcamBars, data.models.ensemble);
        } finally {
            state.webcamBusy = false;
        }
    }

    webcamToggleBtn.addEventListener("click", () => {
        if (state.webcamStream) {
            stopWebcam();
        } else {
            startWebcam();
        }
    });
    webcamSnapBtn.addEventListener("click", captureAndPredictFrame);
    webcamInterval.addEventListener("change", () => {
        if (state.webcamStream) scheduleWebcamLoop();
    });

    // Class search & filter
    let activeCatFilter = "All";
    function filterClasses() {
        const query = (classSearch.value || "").trim().toLowerCase();
        classCards.forEach((card) => {
            const nameMatch = card.dataset.name.includes(query);
            const catMatch =
                activeCatFilter === "All" || card.dataset.cat.includes(activeCatFilter);
            card.classList.toggle("hidden", !(nameMatch && catMatch));
        });
    }

    classSearch.addEventListener("input", filterClasses);
    filterPills.forEach((pill) => {
        pill.addEventListener("click", () => {
            filterPills.forEach((p) => p.classList.remove("active"));
            pill.classList.add("active");
            activeCatFilter = pill.dataset.cat;
            filterClasses();
        });
    });

    // Boot
    switchTab(state.activeTab);
    loadHealthAndClasses();
})();
