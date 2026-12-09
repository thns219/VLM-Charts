// ==============================================================================
// APP.JS — Giao diện Demo VLM-Charts (Split-Panel Workspace + Font Awesome)
// ==============================================================================

let currentImage = "/api/image?path=charxiv_all_images/validation/chart_00004.png";
let currentImageName = "Biểu đồ Covid (CharXiv)";
let selectedMode = "adaptive";
let modalActiveImage = null;

let activeEngine = "cloud"; // "cloud" | "hf_qwen"
let hwTelemetry = null;
let hfTokenConfigured = false;
let qwenConfigured = false;
let qwenVia = "OpenRouter";

const MODE_CONFIG = {
  adaptive: {
    name: "Adaptive (Tự thích ứng)",
    badge: "ADAPTIVE",
    desc: "Tự động cân bằng tốc độ và độ sâu phân tích theo câu hỏi.",
    slake: "52.59%",
    charxiv: "39.60%"
  },
  no_cot: {
    name: "No-CoT (Trực tiếp)",
    badge: "NO-COT",
    desc: "Trả lời trực tiếp ngắn gọn, tối ưu tốc độ phản hồi.",
    slake: "50.24%",
    charxiv: "38.80%"
  },
  cot: {
    name: "Standard CoT (Từng bước)",
    badge: "COT",
    desc: "Suy luận từng bước (Chain-of-Thought) cho câu hỏi phức tạp.",
    slake: "45.90%",
    charxiv: "36.20%"
  }
};

// DOM Elements — Header & Controls
const modeNav = document.getElementById("modeNav");
const modeCodeBadge = document.getElementById("modeCodeBadge");
const reasoningDesc = document.getElementById("reasoningDesc");
const btnNewChat = document.getElementById("btnNewChat");

// DOM Elements — Left Visual Panel
const visualCurrentName = document.getElementById("visualCurrentName");
const btnZoomPreview = document.getElementById("btnZoomPreview");
const btnChangeImage = document.getElementById("btnChangeImage");
const btnEmptyUpload = document.getElementById("btnEmptyUpload");
const visualFrame = document.getElementById("visualFrame");
const previewStageImg = document.getElementById("previewStageImg");
const visualEmptyState = document.getElementById("visualEmptyState");
const samplePills = document.getElementById("samplePills");
const attachStatusLabel = document.getElementById("attachStatusLabel");

// DOM Elements — Right Chat & Input
const chatMain = document.getElementById("chatMain");
const welcomeContainer = document.getElementById("welcomeContainer");
const suggestionGrid = document.getElementById("suggestionGrid");
const messagesList = document.getElementById("messagesList");

const attachmentPreviewBar = document.getElementById("attachmentPreviewBar");
const attachChip = document.getElementById("attachChip");
const attachThumb = document.getElementById("attachThumb");
const attachName = document.getElementById("attachName");
const btnRemoveAttach = document.getElementById("btnRemoveAttach");

const fileInput = document.getElementById("fileInput");
const btnAttach = document.getElementById("btnAttach");
const promptInput = document.getElementById("promptInput");
const btnSend = document.getElementById("btnSend");

// Engine & Hardware Telemetry Elements
const btnEngineCloud = document.getElementById("btnEngineCloud");
const btnEngineLocal = document.getElementById("btnEngineLocal");
const hwChip = document.getElementById("hwChip");
const hwDot = document.getElementById("hwDot");
const hwText = document.getElementById("hwText");
const footerNote = document.getElementById("footerNote");

// Lightbox Modal Elements
const imageModal = document.getElementById("imageModal");
const imageModalImg = document.getElementById("imageModalImg");
const imageModalTitle = document.getElementById("imageModalTitle");
const btnModalClose = document.getElementById("btnModalClose");
const btnModalOpenTab = document.getElementById("btnModalOpenTab");
const btnModalUseImage = document.getElementById("btnModalUseImage");

// Engine Diagnostic Modal Elements
const hwModal = document.getElementById("hwModal");
const btnHwModalClose = document.getElementById("btnHwModalClose");
const btnDiagUseCloud = document.getElementById("btnDiagUseCloud");
const btnDiagForceLocal = document.getElementById("btnDiagForceLocal");

document.addEventListener("DOMContentLoaded", () => {
  setupEventListeners();
  updateAttachmentUI();
  updateModeUI();
  checkEngineStatus();
});

function resolveImageSrc(imgRef) {
  if (!imgRef) return "";
  if (imgRef.startsWith("data:image") || imgRef.startsWith("/api/image") || imgRef.startsWith("http")) {
    return imgRef;
  }
  return `/api/image?path=${encodeURIComponent(imgRef)}`;
}

function setupEventListeners() {
  // 1. Chuyển đổi chế độ suy luận
  if (modeNav) {
    modeNav.addEventListener("click", (e) => {
      const pill = e.target.closest(".mode-pill");
      if (!pill) return;
      modeNav.querySelectorAll(".mode-pill").forEach(p => p.classList.remove("active"));
      pill.classList.add("active");
      selectedMode = pill.dataset.mode || "adaptive";
      updateModeUI();
      updateEngineSwitchUI();
    });
  }

  // 2. Chuyển đổi Engine: Cloud VLM vs Qwen2.5-VL (Cloud)
  if (btnEngineCloud) {
    btnEngineCloud.addEventListener("click", () => setEngine("cloud"));
  }
  if (btnEngineLocal) {
    btnEngineLocal.addEventListener("click", () => openHwModal());
  }
  if (hwChip) {
    hwChip.addEventListener("click", openHwModal);
  }
  if (btnHwModalClose) {
    btnHwModalClose.addEventListener("click", closeHwModal);
  }
  if (btnDiagUseCloud) {
    btnDiagUseCloud.addEventListener("click", () => {
      setEngine("cloud");
      closeHwModal();
    });
  }
  if (btnDiagForceLocal) {
    btnDiagForceLocal.addEventListener("click", () => {
      setEngine("hf_qwen");
      closeHwModal();
    });
  }
  if (hwModal) {
    hwModal.addEventListener("click", (e) => {
      if (e.target === hwModal) closeHwModal();
    });
  }

  // 3. Đoạn chat mới
  if (btnNewChat) {
    btnNewChat.addEventListener("click", resetToNewChat);
  }

  // 4. Đính kèm / Thay ảnh từ máy tính
  const triggerUpload = () => fileInput && fileInput.click();
  if (btnAttach) btnAttach.addEventListener("click", triggerUpload);
  if (btnChangeImage) btnChangeImage.addEventListener("click", triggerUpload);
  if (btnEmptyUpload) btnEmptyUpload.addEventListener("click", triggerUpload);

  if (fileInput) {
    fileInput.addEventListener("change", (e) => {
      if (e.target.files && e.target.files[0]) {
        handleUploadedFile(e.target.files[0]);
      }
      fileInput.value = "";
    });
  }

  // 5. Bỏ chọn ảnh đính kèm
  if (btnRemoveAttach) {
    btnRemoveAttach.addEventListener("click", (e) => {
      e.stopPropagation();
      currentImage = null;
      currentImageName = "";
      updateAttachmentUI();
    });
  }

  // 6. Phóng to ảnh từ chip hoặc khung xem trước bên trái
  const openCurrentPreview = () => {
    if (!currentImage) return;
    openImageModal(resolveImageSrc(currentImage), currentImageName || "Hình ảnh đính kèm");
  };

  if (attachChip) {
    attachChip.addEventListener("click", (e) => {
      if (e.target.closest("#btnRemoveAttach")) return;
      openCurrentPreview();
    });
  }
  if (visualFrame) visualFrame.addEventListener("click", openCurrentPreview);
  if (btnZoomPreview) btnZoomPreview.addEventListener("click", openCurrentPreview);

  // 7. Chuyển nhanh ảnh mẫu ở thanh dưới bên trái
  if (samplePills) {
    samplePills.addEventListener("click", (e) => {
      const pill = e.target.closest(".sample-pill");
      if (!pill) return;
      const img = pill.dataset.img;
      const name = pill.dataset.name || pill.textContent.trim();
      currentImage = resolveImageSrc(img);
      currentImageName = name;
      updateAttachmentUI();
    });
  }

  // 8. Chọn thẻ câu hỏi mẫu (Quick-fill)
  if (suggestionGrid) {
    suggestionGrid.addEventListener("click", (e) => {
      const card = e.target.closest(".suggestion-card");
      if (!card) return;

      const img = card.dataset.img;
      const q = card.dataset.q || "";
      const name = card.dataset.name || "Ảnh mẫu";

      if (img) {
        currentImage = resolveImageSrc(img);
        currentImageName = name;
        updateAttachmentUI();
      }

      if (promptInput) {
        promptInput.value = q;
        autoResizeTextarea();
        promptInput.focus();
      }
    });
  }

  // 9. Gửi câu hỏi
  if (btnSend) {
    btnSend.addEventListener("click", submitChat);
  }
  if (promptInput) {
    promptInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        submitChat();
      }
    });
    promptInput.addEventListener("input", autoResizeTextarea);
  }

  // 10. Modal Phóng To Ảnh (Lightbox)
  if (btnModalClose) btnModalClose.addEventListener("click", closeImageModal);
  if (imageModal) {
    imageModal.addEventListener("click", (e) => {
      if (e.target === imageModal) closeImageModal();
    });
  }

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      closeImageModal();
      closeHwModal();
    }
  });

  if (btnModalOpenTab) {
    btnModalOpenTab.addEventListener("click", () => {
      if (!modalActiveImage || !modalActiveImage.src) return;
      const src = modalActiveImage.src;
      if (src.startsWith("data:image")) {
        const win = window.open();
        if (win) {
          win.document.write(`<img src="${src}" style="max-width:100%;height:auto;display:block;margin:auto;" />`);
          win.document.title = modalActiveImage.title || "Hình ảnh chi tiết";
        }
      } else {
        window.open(src, "_blank");
      }
    });
  }

  if (btnModalUseImage) {
    btnModalUseImage.addEventListener("click", () => {
      if (!modalActiveImage || !modalActiveImage.src) return;
      currentImage = modalActiveImage.src;
      currentImageName = modalActiveImage.title || "Hình ảnh đã chọn";
      updateAttachmentUI();
      closeImageModal();
      if (promptInput) promptInput.focus();
    });
  }
}

function updateModeUI() {
  const cfg = MODE_CONFIG[selectedMode] || MODE_CONFIG.adaptive;
  if (modeCodeBadge) modeCodeBadge.textContent = cfg.badge;
  if (reasoningDesc) reasoningDesc.textContent = cfg.desc;
}

// ==============================================================================
// Modal Xem Ảnh (Lightbox)
// ==============================================================================
function openImageModal(imgSrc, title = "Xem hình ảnh chi tiết") {
  if (!imgSrc || !imageModal || !imageModalImg) return;
  modalActiveImage = { src: imgSrc, title: title };
  imageModalImg.src = imgSrc;
  if (imageModalTitle) imageModalTitle.textContent = title;
  imageModal.style.display = "flex";
}

function closeImageModal() {
  if (imageModal) imageModal.style.display = "none";
}

// ==============================================================================
// Quản lý Dual-Engine & Trạng thái API
// ==============================================================================
function openHwModal() {
  if (hwModal) hwModal.style.display = "flex";
}

function closeHwModal() {
  if (hwModal) hwModal.style.display = "none";
}

async function checkEngineStatus() {
  try {
    const res = await fetch("/api/engine_status");
    if (!res.ok) return;
    const data = await res.json();
    hwTelemetry = data.hardware;
    activeEngine = data.active_engine || "cloud";
    hfTokenConfigured = data.hf_token_configured === true;
    qwenConfigured = data.qwen_configured === true;
    qwenVia = data.qwen_via || "OpenRouter";
    updateEngineSwitchUI();
    updateHardwareChipUI();
  } catch (e) {
    console.error("Lỗi kiểm tra trạng thái engine:", e);
    if (hwText) hwText.textContent = "N/A";
  }
}

function updateHardwareChipUI() {
  if (!hwChip || !hwDot || !hwText) return;

  if (qwenConfigured) {
    hwDot.className = "hw-dot dot-ready";
    hwText.textContent = "Qwen Online";
    hwChip.title = `Mô hình Qwen2.5-VL sẵn sàng (${qwenVia})`;
  } else {
    hwDot.className = "hw-dot dot-warning";
    hwText.textContent = "Qwen Chờ Key";
    hwChip.title = "Chưa cấu hình API Key cho Qwen · Chỉ Cloud VLM khả dụng";
  }

  const diagHfStatus = document.getElementById("diagHfStatus");
  if (diagHfStatus) {
    diagHfStatus.textContent = qwenConfigured ? `Đã sẵn sàng (${qwenVia})` : "Chưa cấu hình";
    diagHfStatus.style.color = qwenConfigured ? "#15803d" : "#b91c1c";
  }
  const hwModalWarning = document.getElementById("hwModalWarning");
  if (hwModalWarning) {
    hwModalWarning.style.display = qwenConfigured ? "none" : "block";
  }
}

function updateEngineSwitchUI() {
  const cfg = MODE_CONFIG[selectedMode] || MODE_CONFIG.adaptive;
  if (btnEngineCloud && btnEngineLocal) {
    if (activeEngine === "hf_qwen") {
      btnEngineLocal.classList.add("active");
      btnEngineCloud.classList.remove("active");
      if (footerNote) {
        footerNote.innerHTML = `
          <span class="footer-left">Mô hình: <strong>Qwen2.5-VL (${qwenVia})</strong></span>
          <span class="footer-right">Mốc chuẩn: SLAKE <strong>${cfg.slake}</strong> &middot; CharXiv <strong>${cfg.charxiv}</strong></span>
        `;
      }
    } else {
      btnEngineCloud.classList.add("active");
      btnEngineLocal.classList.remove("active");
      if (footerNote) {
        footerNote.innerHTML = `
          <span class="footer-left">Mô hình: <strong>Cloud VLM (Gemini API)</strong></span>
          <span class="footer-right">Mốc chuẩn: SLAKE <strong>${cfg.slake}</strong> &middot; CharXiv <strong>${cfg.charxiv}</strong></span>
        `;
      }
    }
  }
}

async function setEngine(engine) {
  const engineKey = (engine === "hf_qwen" || engine === "local_qwen") ? "hf_qwen" : "cloud";
  try {
    const res = await fetch("/api/set_engine", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ engine: engineKey })
    });
    const data = await res.json();
    if (data.active_engine) {
      activeEngine = data.active_engine;
      if (activeEngine === "hf_qwen" && !qwenConfigured) {
        showToast("Cần đặt OPENROUTER_API_KEY hoặc HF_TOKEN để dùng Qwen VL.");
      }
      updateEngineSwitchUI();
    }
  } catch (err) {
    console.error("Lỗi chuyển engine:", err);
  }
}

function showToast(msg) {
  let toast = document.getElementById("hfToast");
  if (!toast) {
    toast = document.createElement("div");
    toast.id = "hfToast";
    toast.style.cssText = "position:fixed;bottom:90px;left:50%;transform:translateX(-50%);background:#fffbeb;border:1px solid #f59e0b;border-left:4px solid #f59e0b;color:#92400e;padding:10px 18px;border-radius:8px;font-size:0.82rem;font-weight:500;z-index:9998;max-width:480px;text-align:center;box-shadow:0 4px 12px rgba(0,0,0,0.1);";
    document.body.appendChild(toast);
  }
  toast.textContent = msg;
  toast.style.display = "block";
  setTimeout(() => { toast.style.display = "none"; }, 6000);
}

function autoResizeTextarea() {
  if (!promptInput) return;
  promptInput.style.height = "auto";
  promptInput.style.height = Math.min(promptInput.scrollHeight, 130) + "px";
}

function updateAttachmentUI() {
  const hasImage = Boolean(currentImage);
  const src = hasImage ? resolveImageSrc(currentImage) : "";

  // Update Left Visual Panel
  if (visualCurrentName) {
    visualCurrentName.textContent = hasImage ? (currentImageName || "Hình ảnh đính kèm") : "Chưa chọn ảnh";
  }
  if (previewStageImg && visualFrame && visualEmptyState) {
    if (hasImage) {
      previewStageImg.src = src;
      visualFrame.style.display = "flex";
      visualEmptyState.style.display = "none";
    } else {
      previewStageImg.src = "";
      visualFrame.style.display = "none";
      visualEmptyState.style.display = "flex";
    }
  }
  if (attachStatusLabel) {
    attachStatusLabel.textContent = hasImage ? "Đang đính kèm" : "Chưa đính kèm";
  }

  // Highlight matching sample pill
  if (samplePills) {
    samplePills.querySelectorAll(".sample-pill").forEach(pill => {
      const pillSrc = resolveImageSrc(pill.dataset.img);
      if (hasImage && (src === pillSrc || currentImage === pill.dataset.img)) {
        pill.classList.add("active");
      } else {
        pill.classList.remove("active");
      }
    });
  }

  // Update Bottom Input Attachment Bar
  if (!hasImage) {
    if (attachmentPreviewBar) attachmentPreviewBar.style.display = "none";
    return;
  }
  if (attachmentPreviewBar) attachmentPreviewBar.style.display = "flex";
  if (attachName) attachName.textContent = currentImageName || "Hình ảnh đính kèm";
  if (attachThumb) attachThumb.src = src;
}

// Xử lý nạp ảnh từ máy tính (Tối ưu canvas)
function handleUploadedFile(file) {
  if (!file || !file.type.startsWith("image/")) {
    alert("Vui lòng chọn một tệp hình ảnh hợp lệ (PNG, JPG, WEBP, v.v.).");
    return;
  }

  if (attachmentPreviewBar) attachmentPreviewBar.style.display = "flex";
  if (attachName) attachName.textContent = `Đang xử lý: ${file.name}...`;

  const reader = new FileReader();
  reader.onload = (e) => {
    const rawDataUrl = e.target.result;
    const img = new Image();
    img.onload = () => {
      const maxDim = 1600;
      let w = img.width;
      let h = img.height;
      if (w > maxDim || h > maxDim) {
        if (w > h) {
          h = Math.round((h * maxDim) / w);
          w = maxDim;
        } else {
          w = Math.round((w * maxDim) / h);
          h = maxDim;
        }
      }
      const canvas = document.createElement("canvas");
      canvas.width = w;
      canvas.height = h;
      const ctx = canvas.getContext("2d");
      ctx.drawImage(img, 0, 0, w, h);
      currentImage = canvas.toDataURL("image/jpeg", 0.92);
      currentImageName = file.name;
      updateAttachmentUI();
    };
    img.onerror = () => {
      currentImage = rawDataUrl;
      currentImageName = file.name;
      updateAttachmentUI();
    };
    img.src = rawDataUrl;
  };
  reader.readAsDataURL(file);
}

function resetToNewChat() {
  if (messagesList) messagesList.innerHTML = "";
  if (welcomeContainer) welcomeContainer.style.display = "block";
  currentImage = "/api/image?path=charxiv_all_images/validation/chart_00004.png";
  currentImageName = "Biểu đồ Covid (CharXiv)";
  updateAttachmentUI();
  if (promptInput) {
    promptInput.value = "";
    promptInput.style.height = "auto";
    promptInput.focus();
  }
}

function formatResponseToHtml(rawText) {
  if (!rawText) return "---";

  let text = rawText
    .replace(/\\\(/g, "").replace(/\\\)/g, "")
    .replace(/\$\$/g, "").replace(/\$/g, "")
    .replace(/\\cdot/g, "×")
    .replace(/\\times/g, "×")
    .replace(/\\%/g, "%")
    .replace(/\\le/g, "≤")
    .replace(/\\ge/g, "≥")
    .replace(/\\approx/g, "≈");

  const lines = text.split("\n");
  const htmlParts = [];

  for (let line of lines) {
    let trimmed = line.trim();
    if (!trimmed) {
      htmlParts.push('<div class="ans-space"></div>');
      continue;
    }

    let safe = trimmed
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");

    safe = safe.replace(/\*\*(.*?)\*\*/g, "<strong>$1</strong>");
    safe = safe.replace(/`([^`]+)`/g, "<code>$1</code>");

    if (trimmed.startsWith("* ") || trimmed.startsWith("- ")) {
      const content = safe.replace(/^(\*|-)\s+/, "");
      htmlParts.push(`<div class="ans-bullet"><span class="bullet-dot">•</span><span>${content}</span></div>`);
      continue;
    }

    const numMatch = safe.match(/^(\d+\.)\s+(.*)$/);
    if (numMatch) {
      htmlParts.push(`<div class="ans-bullet"><span class="bullet-num">${numMatch[1]}</span><span>${numMatch[2]}</span></div>`);
      continue;
    }

    htmlParts.push(`<p class="ans-para">${safe}</p>`);
  }

  return htmlParts.join("");
}

function appendUserTurn(questionText, imageSrc, imageName = "Hình ảnh đính kèm") {
  if (welcomeContainer) welcomeContainer.style.display = "none";

  const turn = document.createElement("div");
  turn.className = "message-turn user-turn";

  const temp = document.createElement("div");
  temp.innerText = questionText;
  const safeText = temp.innerHTML;

  let imgTag = "";
  if (imageSrc) {
    imgTag = `
      <div class="user-img-box" title="Nhấn để xem lại ảnh phóng to">
        <img src="${imageSrc}" class="user-img-preview" alt="Ảnh đính kèm" />
        <span class="img-zoom-tag"><i class="fa-solid fa-magnifying-glass-plus"></i> Phóng to ảnh</span>
      </div>
    `;
  }

  turn.innerHTML = `
    <div class="user-bubble">
      ${imgTag}
      <div class="user-text">${safeText}</div>
    </div>
  `;

  const imgBox = turn.querySelector(".user-img-box");
  if (imgBox) {
    imgBox.addEventListener("click", () => openImageModal(imageSrc, imageName));
  }

  messagesList.appendChild(turn);
  scrollToBottom();
}

function appendLoadingTurn(modeName) {
  const loading = document.createElement("div");
  loading.className = "message-turn bot-turn";
  loading.id = "activeLoadingTurn";

  const loadingText = activeEngine === "hf_qwen"
    ? "Qwen2.5-VL đang phân tích hình ảnh và suy luận..."
    : "Mô hình đang phân tích điểm ảnh và suy luận qua Cloud VLM API...";

  loading.innerHTML = `
    <div class="bot-header-meta">
      <div class="bot-meta-left">
        <span class="meta-mode-badge">${modeName}</span>
      </div>
    </div>
    <div class="loading-bubble">
      <div class="loading-spinner"></div>
      <span>${loadingText}</span>
    </div>
  `;

  messagesList.appendChild(loading);
  scrollToBottom();
}

function appendBotTurn(data, modeCfg) {
  const loading = document.getElementById("activeLoadingTurn");
  if (loading) loading.remove();

  const turn = document.createElement("div");
  turn.className = "message-turn bot-turn";

  const modeName = data.mode_name || modeCfg.name;
  const slake = data.slake_acc || modeCfg.slake;
  const charxiv = data.charxiv_acc || modeCfg.charxiv;
  const latency = data.latency || "---";
  const formattedAnswer = formatResponseToHtml(data.pred || "---");
  const thoughtText = data.thought || "Mô hình đưa ra kết quả trực tiếp dựa trên nhận diện thị giác thời gian thực.";
  const modelTag = data.model || (activeEngine === "hf_qwen" ? "Qwen2.5-VL (Cloud)" : "Cloud VLM");

  turn.innerHTML = `
    <div class="bot-header-meta">
      <div class="bot-meta-left">
        <span class="meta-mode-badge">${modeName}</span>
        <span class="meta-model-badge">${modelTag}</span>
      </div>
      <span class="meta-latency"><i class="fa-regular fa-clock"></i> ${latency}</span>
    </div>
    <div class="bot-bubble">
      <div class="answer-content">
        ${formattedAnswer}
      </div>
      <details class="exp-details">
        <summary class="exp-summary"><i class="fa-solid fa-circle-info"></i> Giải thích chi tiết &amp; Mốc chuẩn</summary>
        <div class="exp-details-body">
          <div class="exp-bench-row">
            Mốc thực nghiệm Qwen offline: SLAKE <strong>${slake}</strong> · CharXiv <strong>${charxiv}</strong>
          </div>
          <div>${thoughtText}</div>
        </div>
      </details>
    </div>
  `;

  messagesList.appendChild(turn);
  scrollToBottom();
}

function appendBotError(errorMsg) {
  const loading = document.getElementById("activeLoadingTurn");
  if (loading) loading.remove();

  const turn = document.createElement("div");
  turn.className = "message-turn bot-turn";

  turn.innerHTML = `
    <div class="bot-header-meta">
      <span class="meta-mode-badge" style="color:#b91c1c; border-color:#fecaca; background:#fef2f2;">
        <i class="fa-solid fa-circle-exclamation"></i> Lỗi xử lý
      </span>
    </div>
    <div class="error-bubble">
      ${errorMsg}
    </div>
  `;

  messagesList.appendChild(turn);
  scrollToBottom();
}

function scrollToBottom() {
  if (chatMain) {
    chatMain.scrollTop = chatMain.scrollHeight;
  }
}

async function submitChat() {
  let text = promptInput.value.trim();

  if (!currentImage) {
    alert("Vui lòng đính kèm một hình ảnh để mô hình VLM có thể quan sát và trả lời.");
    return;
  }

  if (!text) {
    text = "Hãy quan sát và phân tích chi tiết nội dung của hình ảnh này.";
  }

  const modeCfg = MODE_CONFIG[selectedMode] || MODE_CONFIG.adaptive;
  const imgSrc = resolveImageSrc(currentImage);
  const imgName = currentImageName || "Hình ảnh đính kèm";

  appendUserTurn(text, imgSrc, imgName);
  appendLoadingTurn(modeCfg.name);

  promptInput.value = "";
  promptInput.style.height = "auto";
  btnSend.disabled = true;

  try {
    const res = await fetch("/api/vqa", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question: text,
        image: currentImage,
        mode: selectedMode,
        engine: activeEngine
      })
    });

    if (!res.ok) {
      let errDetail = `Lỗi phản hồi HTTP: ${res.status}`;
      try {
        const errJson = await res.json();
        if (errJson.error) errDetail = errJson.error;
      } catch (e) {}
      appendBotError(errDetail);
      return;
    }

    const data = await res.json();
    if (data.error) {
      appendBotError(data.error);
      return;
    }

    appendBotTurn(data, modeCfg);
  } catch (err) {
    console.error("Lỗi VQA:", err);
    appendBotError(`Chi tiết lỗi: ${err.message || "Không thể kết nối đến máy chủ suy luận."}`);
  } finally {
    btnSend.disabled = false;
  }
}
