/**
 * ShieldAI Full-Stack Frontend Interactivity
 * - Sticky navbar scroll state, accessible dropdown menus, and mobile drawer
 * - Password visibility toggles & confirmation dialogs
 * - Interactive Dashboard Canvas Charts (Verdict Donut & Modality Bar)
 * - 3-Mode Scanner (Text Only, Image Only, Multimodal) with drag-and-drop,
 *   file validation, CSRF-protected AJAX submission, and live risk breakdown
 */

document.addEventListener("DOMContentLoaded", () => {
    const csrfMeta = document.querySelector('meta[name="csrf-token"]');
    const csrfToken = csrfMeta ? csrfMeta.getAttribute("content") : "";
    const toastContainer = document.getElementById("toast-container");

    function showToast(message, type = "success") {
        if (!toastContainer) return;
        const toast = document.createElement("div");
        toast.className = `toast toast-${type}`;
        toast.setAttribute("role", "status");

        const msgSpan = document.createElement("span");
        msgSpan.textContent = message;

        const closeBtn = document.createElement("button");
        closeBtn.type = "button";
        closeBtn.className = "toast-close";
        closeBtn.setAttribute("aria-label", "Dismiss notification");
        closeBtn.textContent = "×";
        closeBtn.addEventListener("click", () => toast.remove());

        toast.append(msgSpan, closeBtn);
        toastContainer.appendChild(toast);

        setTimeout(() => {
            if (toast.isConnected) toast.remove();
        }, 5000);
    }

    // ------------------------------------------------------------------
    // Sticky Navbar Scroll State, Dropdowns & Mobile Drawer
    // ------------------------------------------------------------------
    const topNavbar = document.getElementById("top-navbar");
    if (topNavbar) {
        const updateNavbarScroll = () => {
            topNavbar.classList.toggle("scrolled", window.scrollY > 10);
        };
        updateNavbarScroll();
        window.addEventListener("scroll", updateNavbarScroll, { passive: true });
    }

    const dropdowns = Array.from(document.querySelectorAll("[data-dropdown]"));
    function closeAllDropdowns(except = null) {
        dropdowns.forEach((drop) => {
            if (drop === except) return;
            drop.classList.remove("open");
            const trigger = drop.querySelector("[data-dropdown-toggle]");
            if (trigger) trigger.setAttribute("aria-expanded", "false");
        });
    }

    dropdowns.forEach((drop) => {
        const trigger = drop.querySelector("[data-dropdown-toggle]");
        if (!trigger) return;
        trigger.addEventListener("click", (event) => {
            event.stopPropagation();
            const willOpen = !drop.classList.contains("open");
            closeAllDropdowns(willOpen ? drop : null);
            drop.classList.toggle("open", willOpen);
            trigger.setAttribute("aria-expanded", String(willOpen));
        });
    });

    const sidebarToggle = document.getElementById("sidebar-toggle");
    const appSidebar = document.getElementById("app-sidebar");
    const sidebarBackdrop = document.getElementById("sidebar-backdrop");

    function closeSidebar() {
        if (!appSidebar) return;
        appSidebar.classList.remove("open");
        if (sidebarBackdrop) sidebarBackdrop.classList.add("hidden");
        if (sidebarToggle) sidebarToggle.setAttribute("aria-expanded", "false");
    }

    if (sidebarToggle && appSidebar) {
        sidebarToggle.addEventListener("click", () => {
            const isOpen = appSidebar.classList.toggle("open");
            if (sidebarBackdrop) sidebarBackdrop.classList.toggle("hidden", !isOpen);
            sidebarToggle.setAttribute("aria-expanded", String(isOpen));
        });
        if (sidebarBackdrop) sidebarBackdrop.addEventListener("click", closeSidebar);
    }

    const mobileToggle = document.getElementById("mobile-nav-toggle");
    const mobileDrawer = document.getElementById("mobile-drawer");

    function closeMobileDrawer() {
        if (!mobileDrawer || !mobileToggle) return;
        mobileDrawer.classList.remove("open");
        mobileToggle.setAttribute("aria-expanded", "false");
    }

    if (mobileToggle && mobileDrawer) {
        mobileToggle.addEventListener("click", () => {
            const isOpen = mobileDrawer.classList.toggle("open");
            mobileToggle.setAttribute("aria-expanded", String(isOpen));
        });

        mobileDrawer.querySelectorAll("a").forEach((link) => {
            link.addEventListener("click", closeMobileDrawer);
        });
    }

    document.addEventListener("click", (event) => {
        const target = event.target;
        if (target instanceof Node && !dropdowns.some((d) => d.contains(target))) {
            closeAllDropdowns();
        }
    });

    // ------------------------------------------------------------------
    // Custom Confirmation Modal (Replaces Native window.confirm)
    // ------------------------------------------------------------------
    const shieldModal = document.getElementById("shield-modal");
    const modalMessageEl = document.getElementById("shield-modal-message");
    const modalCancelBtn = document.getElementById("shield-modal-cancel");
    const modalConfirmBtn = document.getElementById("shield-modal-confirm");
    let pendingConfirmForm = null;

    function closeConfirmModal() {
        if (!shieldModal) return;
        shieldModal.classList.add("hidden");
        pendingConfirmForm = null;
    }

    if (shieldModal && modalCancelBtn && modalConfirmBtn && modalMessageEl) {
        modalCancelBtn.addEventListener("click", closeConfirmModal);
        shieldModal.addEventListener("click", (event) => {
            if (event.target === shieldModal) closeConfirmModal();
        });
        modalConfirmBtn.addEventListener("click", () => {
            const formToSubmit = pendingConfirmForm;
            closeConfirmModal();
            if (formToSubmit) formToSubmit.submit();
        });
    }

    document.addEventListener("keydown", (event) => {
        if (event.key === "Escape") {
            closeAllDropdowns();
            closeMobileDrawer();
            closeSidebar();
            closeConfirmModal();
        }
    });

    // ------------------------------------------------------------------
    // Floating Neon Particle Field & Subtle 3D Shield Tilt
    // ------------------------------------------------------------------
    const prefersReducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const particleCanvas = document.getElementById("cyber-particles");
    if (particleCanvas instanceof HTMLCanvasElement && !prefersReducedMotion) {
        const pCtx = particleCanvas.getContext("2d");
        if (pCtx) {
            const palette = ["#00F5FF", "#A855F7", "#EC4899", "#3B82F6", "#FF3D9A"];
            let width = 0;
            let height = 0;
            const particleCount = window.innerWidth < 768 ? 16 : 28;

            const resizeParticles = () => {
                width = window.innerWidth;
                height = window.innerHeight;
                particleCanvas.width = width;
                particleCanvas.height = height;
            };
            resizeParticles();
            window.addEventListener("resize", resizeParticles, { passive: true });

            const particles = Array.from({ length: particleCount }, () => ({
                x: Math.random() * width,
                y: Math.random() * height,
                vx: (Math.random() - 0.5) * 0.42,
                vy: (Math.random() - 0.5) * 0.42,
                r: Math.random() * 2 + 1.2,
                color: palette[Math.floor(Math.random() * palette.length)],
            }));

            let animId = 0;
            const renderParticles = () => {
                if (document.hidden) {
                    animId = window.requestAnimationFrame(renderParticles);
                    return;
                }
                pCtx.clearRect(0, 0, width, height);
                for (let i = 0; i < particles.length; i++) {
                    const p = particles[i];
                    p.x += p.vx;
                    p.y += p.vy;
                    if (p.x < 0 || p.x > width) p.vx *= -1;
                    if (p.y < 0 || p.y > height) p.vy *= -1;

                    pCtx.beginPath();
                    pCtx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
                    pCtx.fillStyle = p.color;
                    pCtx.globalAlpha = 0.6;
                    pCtx.fill();

                    for (let j = i + 1; j < particles.length; j++) {
                        const q = particles[j];
                        const dist = Math.hypot(p.x - q.x, p.y - q.y);
                        if (dist < 130) {
                            pCtx.beginPath();
                            pCtx.moveTo(p.x, p.y);
                            pCtx.lineTo(q.x, q.y);
                            pCtx.strokeStyle = p.color;
                            pCtx.globalAlpha = (1 - dist / 130) * 0.14;
                            pCtx.lineWidth = 1;
                            pCtx.stroke();
                        }
                    }
                }
                pCtx.globalAlpha = 1;
                animId = window.requestAnimationFrame(renderParticles);
            };
            animId = window.requestAnimationFrame(renderParticles);
        }
    }

    if (!prefersReducedMotion) {
        document.querySelectorAll("[data-tilt]").forEach((card) => {
            if (!(card instanceof HTMLElement)) return;
            card.addEventListener("mousemove", (event) => {
                const rect = card.getBoundingClientRect();
                const rx = ((event.clientY - rect.top) / rect.height - 0.5) * -7;
                const ry = ((event.clientX - rect.left) / rect.width - 0.5) * 8;
                card.style.animation = "none";
                card.style.transform = `perspective(1000px) rotateX(${rx.toFixed(2)}deg) rotateY(${ry.toFixed(2)}deg)`;
            });
            card.addEventListener("mouseleave", () => {
                card.style.transform = "";
                card.style.animation = "";
            });
        });
    }

    // ------------------------------------------------------------------
    // Scroll Reveal Animations (Respects prefers-reduced-motion)
    // ------------------------------------------------------------------
    const revealEls = Array.from(document.querySelectorAll(".reveal"));
    if (revealEls.length > 0) {
        if (prefersReducedMotion || !("IntersectionObserver" in window)) {
            revealEls.forEach((el) => el.classList.add("is-visible"));
        } else {
            const observer = new IntersectionObserver(
                (entries) => {
                    entries.forEach((entry) => {
                        if (entry.isIntersecting) {
                            entry.target.classList.add("is-visible");
                            observer.unobserve(entry.target);
                        }
                    });
                },
                { threshold: 0.12, rootMargin: "0px 0px -30px 0px" }
            );
            revealEls.forEach((el) => observer.observe(el));
        }
    }

    // ------------------------------------------------------------------
    // Password Show/Hide Toggles
    // ------------------------------------------------------------------
    document.querySelectorAll(".toggle-password").forEach((btn) => {
        if (!(btn instanceof HTMLElement)) return;
        btn.addEventListener("click", () => {
            const targetId = btn.dataset.target;
            const target = targetId ? document.getElementById(targetId) : null;
            if (!(target instanceof HTMLInputElement)) return;
            const reveal = target.type === "password";
            target.type = reveal ? "text" : "password";
            btn.textContent = reveal ? "Hide" : "Show";
        });
    });

    // ------------------------------------------------------------------
    // Hydrate Progress Bars, Filter Selects & Confirm Dialogs
    // ------------------------------------------------------------------
    document.querySelectorAll(".progress-fill[data-width]").forEach((bar) => {
        if (!(bar instanceof HTMLElement)) return;
        const width = Number(bar.dataset.width);
        if (!Number.isNaN(width)) {
            bar.style.width = `${Math.max(0, Math.min(100, width))}%`;
        }
    });

    document.querySelectorAll("select[data-selected]").forEach((select) => {
        if (select instanceof HTMLSelectElement && select.dataset.selected) {
            select.value = select.dataset.selected;
        }
    });

    document.querySelectorAll("form.js-confirm-form").forEach((confirmForm) => {
        confirmForm.addEventListener("submit", (event) => {
            if (!(confirmForm instanceof HTMLFormElement)) return;
            const msg = confirmForm.getAttribute("data-confirm") || "Are you sure you want to continue?";
            if (shieldModal && modalMessageEl && modalConfirmBtn) {
                event.preventDefault();
                pendingConfirmForm = confirmForm;
                modalMessageEl.textContent = msg;
                shieldModal.classList.remove("hidden");
                modalConfirmBtn.focus();
            } else if (!window.confirm(msg)) {
                event.preventDefault();
            }
        });
    });

    // ------------------------------------------------------------------
    // Interactive Dashboard Charts (Real Database Data)
    // ------------------------------------------------------------------
    const chartSection = document.getElementById("dashboard-charts");
    if (chartSection) {
        const stats = {
            total_scans: Number(chartSection.dataset.total || 0),
            spam_detections: Number(chartSection.dataset.spam || 0),
            safe_detections: Number(chartSection.dataset.safe || 0),
            text_scans: Number(chartSection.dataset.text || 0),
            image_scans: Number(chartSection.dataset.image || 0),
            multimodal_scans: Number(chartSection.dataset.multimodal || 0),
        };
        initVerdictDonutChart(stats);
        initModalityBarChart(stats);
    }

    function initVerdictDonutChart(stats) {
        const canvas = document.getElementById("verdictChart");
        const tooltip = document.getElementById("verdictChartTooltip");
        if (!(canvas instanceof HTMLCanvasElement)) return;
        const ctx = canvas.getContext("2d");
        if (!ctx) return;
        const w = canvas.width;
        const h = canvas.height;
        const cx = w / 2;
        const cy = h / 2;
        const outerR = 82;
        const innerR = 54;

        const total = stats.total_scans || 0;
        const spamGrad = ctx.createLinearGradient(0, 0, w, h);
        spamGrad.addColorStop(0, "#FF3D9A");
        spamGrad.addColorStop(0.55, "#EC4899");
        spamGrad.addColorStop(1, "#F43F5E");

        const safeGrad = ctx.createLinearGradient(0, 0, w, h);
        safeGrad.addColorStop(0, "#10B981");
        safeGrad.addColorStop(1, "#00F5FF");

        const segments = total > 0
            ? [
                { label: "Spam", value: stats.spam_detections, fill: spamGrad },
                { label: "Not Spam", value: stats.safe_detections, fill: safeGrad },
            ]
            : [{ label: "No Scans Yet", value: 1, fill: "#281C54" }];

        const sum = segments.reduce((acc, s) => acc + s.value, 0);
        let arcs = [];

        const drawFrame = (progress) => {
            let start = -Math.PI / 2;
            arcs = [];
            ctx.clearRect(0, 0, w, h);
            segments.forEach((seg) => {
                const sweep = (seg.value / sum) * Math.PI * 2 * progress;
                const end = start + sweep;
                ctx.beginPath();
                ctx.arc(cx, cy, outerR, start, end);
                ctx.arc(cx, cy, innerR, end, start, true);
                ctx.closePath();
                ctx.fillStyle = seg.fill;
                ctx.fill();
                arcs.push({ ...seg, start, end });
                start = end;
            });

            ctx.fillStyle = "#F8FAFC";
            ctx.textAlign = "center";
            ctx.font = "bold 24px Inter, Segoe UI, sans-serif";
            ctx.fillText(String(total), cx, cy + 4);
            ctx.fillStyle = "#B4B9D6";
            ctx.font = "12px Inter, Segoe UI, sans-serif";
            ctx.fillText("Total Scans", cx, cy + 22);
        };

        if (prefersReducedMotion) {
            drawFrame(1);
        } else {
            const animStart = performance.now();
            const step = (now) => {
                const t = Math.min(1, (now - animStart) / 650);
                const eased = 1 - Math.pow(1 - t, 3);
                drawFrame(eased);
                if (t < 1) window.requestAnimationFrame(step);
            };
            window.requestAnimationFrame(step);
        }

        if (tooltip && total > 0) {
            canvas.addEventListener("mousemove", (event) => {
                const rect = canvas.getBoundingClientRect();
                const x = ((event.clientX - rect.left) / rect.width) * w;
                const y = ((event.clientY - rect.top) / rect.height) * h;
                const dx = x - cx;
                const dy = y - cy;
                const dist = Math.hypot(dx, dy);

                if (dist >= innerR && dist <= outerR) {
                    let angle = Math.atan2(dy, dx);
                    if (angle < -Math.PI / 2) angle += Math.PI * 2;
                    const hit = arcs.find((a) => angle >= a.start && angle <= a.end);
                    if (hit) {
                        const pct = ((hit.value / total) * 100).toFixed(1);
                        tooltip.textContent = `${hit.label}: ${hit.value} (${pct}%)`;
                        tooltip.style.left = `${event.clientX - rect.left + 12}px`;
                        tooltip.style.top = `${event.clientY - rect.top - 10}px`;
                        tooltip.classList.remove("hidden");
                        return;
                    }
                }
                tooltip.classList.add("hidden");
            });
            canvas.addEventListener("mouseleave", () => tooltip.classList.add("hidden"));
        }
    }

    function initModalityBarChart(stats) {
        const canvas = document.getElementById("modalityChart");
        const tooltip = document.getElementById("modalityChartTooltip");
        if (!(canvas instanceof HTMLCanvasElement)) return;
        const ctx = canvas.getContext("2d");
        if (!ctx) return;
        const w = canvas.width;
        const h = canvas.height;

        const bars = [
            { label: "Text Only", value: stats.text_scans || 0, cTop: "#00F5FF", cBottom: "#3B82F6" },
            { label: "Image Only", value: stats.image_scans || 0, cTop: "#C084FC", cBottom: "#7C3AED" },
            { label: "Multimodal", value: stats.multimodal_scans || 0, cTop: "#FF3D9A", cBottom: "#A855F7" },
        ];
        const maxVal = Math.max(...bars.map((b) => b.value), 1);
        const padLeft = 36;
        const padBottom = 38;
        const padTop = 22;
        const chartH = h - padBottom - padTop;
        const barWidth = 58;
        const gap = (w - padLeft - 20 - bars.length * barWidth) / (bars.length + 1);
        let rects = [];

        const drawBars = (progress) => {
            rects = [];
            ctx.clearRect(0, 0, w, h);

            ctx.strokeStyle = "rgba(168, 85, 247, 0.2)";
            ctx.lineWidth = 1;
            for (let i = 0; i <= 4; i++) {
                const y = padTop + (chartH / 4) * i;
                ctx.beginPath();
                ctx.moveTo(padLeft, y);
                ctx.lineTo(w - 16, y);
                ctx.stroke();
            }

            bars.forEach((bar, idx) => {
                const x = padLeft + gap * (idx + 1) + barWidth * idx;
                const fullH = bar.value > 0 ? Math.max((bar.value / maxVal) * chartH, 6) : 3;
                const barH = fullH * progress;
                const y = padTop + chartH - barH;

                const grad = ctx.createLinearGradient(x, y, x, padTop + chartH);
                grad.addColorStop(0, bar.cTop);
                grad.addColorStop(1, bar.cBottom);

                ctx.fillStyle = bar.value > 0 ? grad : "#281C54";
                ctx.beginPath();
                ctx.roundRect(x, y, barWidth, barH, [7, 7, 0, 0]);
                ctx.fill();

                ctx.fillStyle = "#F8FAFC";
                ctx.font = "bold 12px Inter, Segoe UI, sans-serif";
                ctx.textAlign = "center";
                ctx.fillText(String(bar.value), x + barWidth / 2, y - 6);

                ctx.fillStyle = "#B4B9D6";
                ctx.font = "12px Inter, Segoe UI, sans-serif";
                ctx.fillText(bar.label, x + barWidth / 2, h - 14);

                rects.push({ ...bar, x, y, w: barWidth, h: barH });
            });
        };

        if (prefersReducedMotion) {
            drawBars(1);
        } else {
            const animStart = performance.now();
            const step = (now) => {
                const t = Math.min(1, (now - animStart) / 650);
                const eased = 1 - Math.pow(1 - t, 3);
                drawBars(eased);
                if (t < 1) window.requestAnimationFrame(step);
            };
            window.requestAnimationFrame(step);
        }

        if (tooltip) {
            canvas.addEventListener("mousemove", (event) => {
                const rect = canvas.getBoundingClientRect();
                const x = ((event.clientX - rect.left) / rect.width) * w;
                const y = ((event.clientY - rect.top) / rect.height) * h;
                const hit = rects.find((b) => x >= b.x && x <= b.x + b.w && y >= padTop && y <= padTop + chartH);
                if (hit) {
                    tooltip.textContent = `${hit.label}: ${hit.value} scan(s)`;
                    tooltip.style.left = `${event.clientX - rect.left + 12}px`;
                    tooltip.style.top = `${event.clientY - rect.top - 10}px`;
                    tooltip.classList.remove("hidden");
                } else {
                    tooltip.classList.add("hidden");
                }
            });
            canvas.addEventListener("mouseleave", () => tooltip.classList.add("hidden"));
        }
    }

    // ------------------------------------------------------------------
    // Spam Scanner Workspace (/scanner)
    // ------------------------------------------------------------------
    const form = document.getElementById("scan-form");
    if (!form) return;

    const sidebarModeLinks = Array.from(document.querySelectorAll("#app-sidebar a[data-scanner-mode]"));
    const tabButtons = Array.from(document.querySelectorAll(".tab-btn"));
    const scanModeInput = document.getElementById("scan_mode");
    const modeHint = document.getElementById("mode-hint");
    const inputGrid = document.getElementById("input-grid");
    const textPanel = document.getElementById("text-panel");
    const imagePanel = document.getElementById("image-panel");

    const textArea = document.getElementById("text_message");
    const charCount = document.getElementById("char-count");
    const sampleSpamBtn = document.getElementById("sample-spam-btn");
    const sampleSafeBtn = document.getElementById("sample-safe-btn");
    const clearTextBtn = document.getElementById("clear-text-btn");

    const dropzone = document.getElementById("dropzone");
    const fileInput = document.getElementById("image_file");
    const placeholder = document.getElementById("dropzone-placeholder");
    const previewBox = document.getElementById("image-preview-box");
    const previewImg = document.getElementById("image-preview");
    const fileNameLabel = document.getElementById("file-name");
    const clearImageBtn = document.getElementById("clear-image-btn");

    const clientError = document.getElementById("client-error");
    const submitBtn = document.getElementById("submit-btn");
    const btnSpinner = document.getElementById("btn-spinner");
    const scanLoader = document.getElementById("scan-loader");
    const liveResultSection = document.getElementById("live-result-section");

    const MAX_FILE_BYTES = 5 * 1024 * 1024;
    const ALLOWED_EXTENSIONS = new Set(["png", "jpg", "jpeg", "webp", "gif", "bmp"]);
    const ALLOWED_MIME_TYPES = new Set([
        "image/png",
        "image/jpeg",
        "image/webp",
        "image/gif",
        "image/bmp",
        "image/x-ms-bmp",
    ]);

    if (
        !(scanModeInput instanceof HTMLInputElement) ||
        !(textArea instanceof HTMLTextAreaElement) ||
        !(fileInput instanceof HTMLInputElement) ||
        !(previewImg instanceof HTMLImageElement) ||
        !(submitBtn instanceof HTMLButtonElement) ||
        !modeHint ||
        !inputGrid ||
        !textPanel ||
        !imagePanel ||
        !charCount ||
        !sampleSpamBtn ||
        !sampleSafeBtn ||
        !clearTextBtn ||
        !dropzone ||
        !placeholder ||
        !previewBox ||
        !fileNameLabel ||
        !clearImageBtn ||
        !clientError ||
        !btnSpinner ||
        !scanLoader ||
        !liveResultSection
    ) {
        return;
    }

    let activeMode = "both";

    function escapeHtml(value) {
        return String(value ?? "")
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;")
            .replace(/'/g, "&#39;");
    }

    function showError(message) {
        clientError.textContent = message;
        clientError.classList.remove("hidden");
        showToast(message, "error");
    }

    function clearError() {
        clientError.textContent = "";
        clientError.classList.add("hidden");
    }

    function updateCharCount() {
        charCount.textContent = `${textArea.value.length} / 10000`;
    }

    function setLoading(isLoading) {
        submitBtn.disabled = isLoading;
        btnSpinner.classList.toggle("hidden", !isLoading);
        scanLoader.classList.toggle("hidden", !isLoading);
        const btnLabel = submitBtn.querySelector(".btn-label");
        if (btnLabel) {
            btnLabel.textContent = isLoading ? "Scanning..." : "Run Threat Scan";
        }
    }

    function syncSidebarMode(mode) {
        sidebarModeLinks.forEach((link) => {
            if (!(link instanceof HTMLAnchorElement)) return;
            const isMatch = link.dataset.scannerMode === mode;
            link.classList.toggle("active", isMatch);
            if (isMatch) {
                link.setAttribute("aria-current", "page");
            } else {
                link.removeAttribute("aria-current");
            }
        });
    }

    function setMode(mode, { updateUrl = true } = {}) {
        const normalized = ["text", "image", "both"].includes(mode) ? mode : "both";
        activeMode = normalized;
        scanModeInput.value = normalized;
        clearError();

        tabButtons.forEach((btn) => {
            const isSelected = btn.dataset.mode === normalized;
            btn.classList.toggle("active", isSelected);
            btn.setAttribute("aria-selected", String(isSelected));
        });

        syncSidebarMode(normalized);

        if (updateUrl && window.history && typeof window.history.replaceState === "function") {
            const nextUrl = new URL(window.location.href);
            nextUrl.pathname = "/scanner";
            nextUrl.searchParams.set("mode", normalized);
            window.history.replaceState({ scanMode: normalized }, "", nextUrl.toString());
        }

        if (normalized === "text") {
            textPanel.classList.remove("hidden");
            imagePanel.classList.add("hidden");
            inputGrid.classList.add("single-column");
            modeHint.textContent = "Text Only mode: analyzes message text";
        } else if (normalized === "image") {
            textPanel.classList.add("hidden");
            imagePanel.classList.remove("hidden");
            inputGrid.classList.add("single-column");
            modeHint.textContent = "Image Only mode: inspects visual image cues";
        } else {
            textPanel.classList.remove("hidden");
            imagePanel.classList.remove("hidden");
            inputGrid.classList.remove("single-column");
            modeHint.textContent = "Multimodal mode: requires both text and an image";
        }
    }

    function clearSelectedImage() {
        fileInput.value = "";
        previewImg.src = "data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///ywAAAAAAQABAAACAUwAOw==";
        fileNameLabel.textContent = "";
        previewBox.classList.add("hidden");
        placeholder.classList.remove("hidden");
    }

    function validateImageFile(file) {
        if (!file) return "No image file selected.";
        const ext = file.name.includes(".") ? file.name.split(".").pop().toLowerCase() : "";
        if (!ALLOWED_EXTENSIONS.has(ext)) {
            return "Unsupported file extension. Please upload PNG, JPG, JPEG, WEBP, GIF, or BMP.";
        }
        if (file.type && !ALLOWED_MIME_TYPES.has(file.type.toLowerCase())) {
            return "Invalid image MIME type. Please upload a valid image file.";
        }
        if (file.size === 0) return "The selected image file is empty.";
        if (file.size > MAX_FILE_BYTES) {
            return "Image exceeds the 5 MB limit. Please choose a smaller image.";
        }
        return null;
    }

    function handleImageSelection(file) {
        clearError();
        if (!file) {
            clearSelectedImage();
            return;
        }
        const validationError = validateImageFile(file);
        if (validationError) {
            clearSelectedImage();
            showError(validationError);
            return;
        }
        const reader = new FileReader();
        reader.onload = (event) => {
            previewImg.src = String(event.target?.result || "");
            const sizeKb = (file.size / 1024).toFixed(1);
            fileNameLabel.textContent = `${file.name} (${sizeKb} KB)`;
            placeholder.classList.add("hidden");
            previewBox.classList.remove("hidden");
        };
        reader.readAsDataURL(file);
    }

    function renderLiveResults(payload) {
        const { overall, results, image_preview: imagePreview, scan_record: record } = payload;
        const tone = overall.risk_tone || (overall.is_spam ? "danger" : "safe");
        const verdictClass = tone === "danger" ? "verdict-spam" : (tone === "warning" ? "verdict-warning" : "verdict-safe");
        const tonePillClass = tone === "danger" ? "tone-danger" : (tone === "warning" ? "tone-warning" : "tone-safe");
        const riskLevelLabel = overall.risk_level || (overall.is_spam ? "High Risk" : "Low Risk");

        const cardsHtml = results
            .map((item) => {
                const isSpam = Boolean(item.is_spam);
                const isSuspicious = Boolean(item.is_suspicious);
                const statusClass = isSpam ? "status-spam" : (isSuspicious ? "status-suspicious" : "status-safe");
                const fillClass = isSpam ? "fill-spam" : (isSuspicious ? "fill-warning" : "fill-safe");
                const statusLabel = item.classification || item.label;
                const score =
                    item.prediction_confidence !== null && item.prediction_confidence !== undefined
                        ? item.prediction_confidence
                        : (item.confidence !== null && item.confidence !== undefined
                            ? item.confidence
                            : item.heuristic_score);

                const nonSpamProb =
                    item.non_spam_probability !== null && item.non_spam_probability !== undefined
                        ? item.non_spam_probability
                        : item.ham_probability;
                const hasProbBars =
                    item.spam_probability !== null &&
                    item.spam_probability !== undefined &&
                    nonSpamProb !== null &&
                    nonSpamProb !== undefined;

                const probBarsHtml = hasProbBars
                    ? `
                        <div class="prob-bars">
                            <div class="dist-row">
                                <div class="dist-labels">
                                    <span>Spam Probability</span>
                                    <strong>${escapeHtml(item.spam_probability)}%</strong>
                                </div>
                                <div class="progress-track">
                                    <div class="progress-fill fill-spam" style="width: ${Number(item.spam_probability)}%;"></div>
                                </div>
                            </div>
                            <div class="dist-row">
                                <div class="dist-labels">
                                    <span>Non-Spam Probability</span>
                                    <strong>${escapeHtml(nonSpamProb)}%</strong>
                                </div>
                                <div class="progress-track">
                                    <div class="progress-fill fill-safe" style="width: ${Number(nonSpamProb)}%;"></div>
                                </div>
                            </div>
                        </div>`
                    : "";

                let extraHtml = "";
                if (item.modality === "Text") {
                    extraHtml = `
                        ${probBarsHtml}
                        <div class="submitted-box">
                            <h4>Submitted Message</h4>
                            <p class="submitted-text">${escapeHtml(item.input_preview || textArea.value.trim())}</p>
                        </div>
                    `;
                } else if (item.modality === "Image") {
                    const imgHtml = imagePreview
                        ? `<div class="result-image-wrap"><img src="${imagePreview}" alt="Analyzed upload preview"></div>`
                        : "";
                    const noteHtml = item.confidence_note
                        ? `<div class="model-disclaimer"><strong>Confidence Estimate:</strong> ${escapeHtml(item.confidence_note)}</div>`
                        : "";
                    const ocrHtml = item.extracted_text
                        ? `
                        <div class="submitted-box">
                            <h4>Extracted Text (OCR)</h4>
                            <p class="submitted-text">${escapeHtml(item.extracted_text)}</p>
                        </div>`
                        : "";
                    const qrList = Array.isArray(item.qr_payloads) ? item.qr_payloads : [];
                    const urlList = Array.isArray(item.detected_urls) ? item.detected_urls : [];
                    const qrUrlItems = [
                        ...qrList.map((q) => `<p class="signal-item">QR Payload: ${escapeHtml(q)}</p>`),
                        ...urlList.map((u) => `<p class="signal-item">Detected URL: ${escapeHtml(u)}</p>`),
                    ].join("");
                    const qrUrlHtml = qrUrlItems
                        ? `
                        <div class="submitted-box">
                            <h4>QR &amp; URL Inspection</h4>
                            <div class="signals-list">${qrUrlItems}</div>
                        </div>`
                        : "";
                    extraHtml = `
                        ${probBarsHtml}
                        ${noteHtml}
                        <div class="image-result-meta">
                            <span><strong>File:</strong> ${escapeHtml(item.filename)}</span>
                            <span><strong>Dimensions:</strong> ${escapeHtml(item.dimensions)}</span>
                            <span><strong>Format:</strong> ${escapeHtml(item.format)}</span>
                        </div>
                        ${ocrHtml}
                        ${qrUrlHtml}
                        ${imgHtml}
                    `;
                }

                const signalsHtml = (item.signals || [])
                    .map((sig) => `<li>${escapeHtml(sig)}</li>`)
                    .join("");

                return `
                    <article class="result-card">
                        <div class="result-card-header">
                            <div>
                                <span class="modality-pill">${escapeHtml(item.modality)}</span>
                                <h3>${escapeHtml(item.method)}</h3>
                            </div>
                            <span class="status-pill ${statusClass}">${escapeHtml(statusLabel)}</span>
                        </div>
                        <div class="meter-block">
                            <div class="meter-header">
                                <span>${escapeHtml(item.confidence_label)}</span>
                                <strong>${escapeHtml(score)}%</strong>
                            </div>
                            <div class="progress-track">
                                <div class="progress-fill ${fillClass}" style="width: ${Number(score)}%;"></div>
                            </div>
                        </div>
                        ${extraHtml}
                        <div class="signals-box">
                            <h4>Detection Reasons</h4>
                            <ul>${signalsHtml}</ul>
                        </div>
                        <div class="model-disclaimer">
                            <strong>Model Transparency:</strong> ${escapeHtml(item.model_note)}
                        </div>
                    </article>
                `;
            })
            .join("");

        const scoreBoxHtml =
            overall.primary_score !== null && overall.primary_score !== undefined
                ? `
                <div class="verdict-score-box">
                    <span class="score-label">${escapeHtml(overall.primary_score_label)}</span>
                    <strong class="score-value">${escapeHtml(overall.primary_score)}%</strong>
                </div>`
                : "";

        const overallConfText =
            overall.prediction_confidence !== null && overall.prediction_confidence !== undefined
                ? `${escapeHtml(overall.prediction_confidence)}%`
                : "Unavailable (Heuristic Only)";

        const overallNonSpam =
            overall.non_spam_probability !== null && overall.non_spam_probability !== undefined
                ? overall.non_spam_probability
                : overall.ham_probability;

        const overallProbText =
            overall.spam_probability !== null && overall.spam_probability !== undefined && overallNonSpam !== null && overallNonSpam !== undefined
                ? `${escapeHtml(overall.spam_probability)}% / ${escapeHtml(overallNonSpam)}%`
                : `Heuristic Risk: ${escapeHtml(overall.heuristic_score ?? overall.primary_score)}%`;

        const overallNoteHtml = overall.confidence_note
            ? `<div class="model-disclaimer"><strong>Probability &amp; Confidence Notice:</strong> ${escapeHtml(overall.confidence_note)}</div>`
            : "";

        liveResultSection.innerHTML = `
            <div class="section-header">
                <div>
                    <span class="section-eyebrow">Saved to History (#${escapeHtml(record.id)})</span>
                    <h2>AI Analysis Result</h2>
                </div>
                <a href="/history/${escapeHtml(record.id)}" class="btn-secondary btn-sm">Open Full Report</a>
            </div>
            <div class="verdict-banner ${verdictClass}">
                <div class="verdict-top">
                    <div>
                        <div class="verdict-badges">
                            <span class="mode-badge">${escapeHtml(overall.mode_label)}</span>
                            <span class="mode-badge">${escapeHtml(overall.label)}</span>
                            <span class="risk-pill ${tonePillClass}">${escapeHtml(riskLevelLabel)}</span>
                        </div>
                        <h2>${escapeHtml(overall.classification || overall.label)}</h2>
                        <p class="verdict-summary">${escapeHtml(overall.summary)}</p>
                    </div>
                    ${scoreBoxHtml}
                </div>
                ${overallNoteHtml}
            </div>
            <div class="result-meta-strip">
                <div class="result-meta-item">
                    <span>Verdict &amp; Risk</span>
                    <strong>${escapeHtml(overall.label)} &middot; ${escapeHtml(riskLevelLabel)}</strong>
                </div>
                <div class="result-meta-item">
                    <span>Prediction Confidence</span>
                    <strong>${overallConfText}</strong>
                </div>
                <div class="result-meta-item">
                    <span>Spam / Non-Spam Prob.</span>
                    <strong>${overallProbText}</strong>
                </div>
                <div class="result-meta-item">
                    <span>Input Type &amp; Time</span>
                    <strong>${escapeHtml(record.modality)} &middot; ${escapeHtml(record.created_at)}</strong>
                </div>
            </div>
            <div class="results-grid">${cardsHtml}</div>
        `;
        liveResultSection.classList.remove("hidden");
        liveResultSection.scrollIntoView({ behavior: "smooth", block: "start" });
    }

    tabButtons.forEach((btn, idx) => {
        if (!(btn instanceof HTMLElement)) return;
        btn.addEventListener("click", () => setMode(btn.dataset.mode || "both"));
        btn.addEventListener("keydown", (event) => {
            if (event.key === "ArrowRight" || event.key === "ArrowLeft") {
                event.preventDefault();
                const dir = event.key === "ArrowRight" ? 1 : -1;
                const next = tabButtons[(idx + dir + tabButtons.length) % tabButtons.length];
                if (next instanceof HTMLElement) {
                    next.focus();
                    setMode(next.dataset.mode || "both");
                }
            }
        });
    });

    textArea.addEventListener("input", () => {
        updateCharCount();
        clearError();
    });

    sampleSpamBtn.addEventListener("click", () => {
        textArea.value =
            "URGENT! Your bank account has been suspended. Verify your password and OTP immediately at http://secure-login-check.com to claim your $500 bonus!";
        updateCharCount();
        clearError();
        showToast("Loaded sample spam text.", "success");
    });

    sampleSafeBtn.addEventListener("click", () => {
        textArea.value =
            "Hi! Just checking if we are still meeting at 4 PM for our Python project review in the library.";
        updateCharCount();
        clearError();
        showToast("Loaded sample safe text.", "success");
    });

    clearTextBtn.addEventListener("click", () => {
        textArea.value = "";
        updateCharCount();
        clearError();
    });

    dropzone.addEventListener("click", (event) => {
        if (event.target === clearImageBtn) return;
        fileInput.click();
    });

    placeholder.addEventListener("keydown", (event) => {
        if (event.key === "Enter" || event.key === " ") {
            event.preventDefault();
            fileInput.click();
        }
    });

    fileInput.addEventListener("change", () => handleImageSelection(fileInput.files?.[0]));

    ["dragenter", "dragover"].forEach((eventName) => {
        dropzone.addEventListener(eventName, (event) => {
            event.preventDefault();
            dropzone.classList.add("drag-over");
        });
    });

    ["dragleave", "drop"].forEach((eventName) => {
        dropzone.addEventListener(eventName, (event) => {
            event.preventDefault();
            dropzone.classList.remove("drag-over");
        });
    });

    dropzone.addEventListener("drop", (event) => {
        const droppedFile = event.dataTransfer?.files?.[0];
        if (!droppedFile) return;
        const transfer = new DataTransfer();
        transfer.items.add(droppedFile);
        fileInput.files = transfer.files;
        handleImageSelection(droppedFile);
    });

    clearImageBtn.addEventListener("click", (event) => {
        event.stopPropagation();
        clearSelectedImage();
        clearError();
    });

    form.addEventListener("submit", async (event) => {
        event.preventDefault();
        clearError();

        const trimmedText = textArea.value.trim();
        const selectedFile = fileInput.files && fileInput.files[0];

        if (activeMode === "text" && !trimmedText) {
            showError("Please enter a text message for Text Only detection.");
            return;
        }
        if (activeMode === "image" && !selectedFile) {
            showError("Please upload an image for Image Only detection.");
            return;
        }
        if (activeMode === "both" && (!trimmedText || !selectedFile)) {
            showError("Multimodal mode requires both a text message and an uploaded image.");
            return;
        }

        if (selectedFile && activeMode !== "text") {
            const imgErr = validateImageFile(selectedFile);
            if (imgErr) {
                showError(imgErr);
                return;
            }
        }

        const formData = new FormData();
        formData.append("scan_mode", activeMode);
        if (activeMode !== "image") {
            formData.append("text_message", trimmedText);
        }
        if (activeMode !== "text" && selectedFile) {
            formData.append("image_file", selectedFile);
        }

        setLoading(true);
        try {
            const response = await fetch("/api/analyze", {
                method: "POST",
                headers: { "X-CSRFToken": csrfToken || "" },
                body: formData,
            });
            const data = await response.json();

            if (!response.ok) {
                showError(data.error || "Scan failed. Please check your input and try again.");
                return;
            }

            renderLiveResults(data);
            showToast(
                `Scan saved — Verdict: ${data.overall.label}`,
                data.overall.is_spam ? "error" : "success"
            );
        } catch (_err) {
            showError("Unable to reach the ShieldAI server. Make sure Flask is running.");
        } finally {
            setLoading(false);
        }
    });

    sidebarModeLinks.forEach((link) => {
        if (!(link instanceof HTMLAnchorElement)) return;
        link.addEventListener("click", (event) => {
            if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
            event.preventDefault();
            setMode(link.dataset.scannerMode || "both", { updateUrl: true });
            closeSidebar();
        });
    });

    const params = new URLSearchParams(window.location.search);
    const initialMode = params.get("mode") || scanModeInput.value || "both";
    updateCharCount();
    setMode(initialMode, { updateUrl: true });
});
