# Báo cáo Đánh giá Thực nghiệm — VLM-Charts

- **Mô hình cốt lõi:** `Qwen2.5-VL-7B-Instruct` (4-bit NF4, Greedy Decoding: `do_sample=False`, `temperature=0.0`)
- **CharXiv ($N = 500$):** Tinh chỉnh SFT/LoRA kết hợp Adaptive Dynamic Routing
- **SLAKE ($N = 1.061$):** Zero-Shot Adaptive Prompt Routing (không dùng LoRA)
- **Kiểm chứng tái lập:** Chạy `python analysis/verify_results.py` và `python analysis/supplementary_checks.py`

---

## 1. Tổng hợp Hiệu năng VQA

| Bộ dữ liệu | Phương pháp | Accuracy | 95% CI (Bootstrap) | $\Delta$ vs Direct (95% CI) | 5-Fold ($\text{Mean} \pm \text{Std}$) | McNemar $\chi^2$ ($p$) |
|---|---|---:|:---:|:---:|:---:|:---:|
| **SLAKE** ($N=1.061$) | Standard CoT (Zero-Shot) | 45.90% | [42.88%, 48.92%] | — | $45.90\% \pm 1.67\%$ | — |
| | Direct (Zero-Shot) | 50.24% | [47.50%, 53.25%] | — | $50.24\% \pm 2.31\%$ | — |
| | **Adaptive Prompting** | **52.59%** | **[49.58%, 55.51%]** | **$+2.36\%$ $[+0.85\%, +3.86\%]$** | $\mathbf{52.59\% \pm 2.14\%}$ | **8.35 ($p=0.0039$)** |
| **CharXiv** ($N=500$) | Standard CoT (Zero-Shot) | 36.20% | [32.00%, 40.60%] | — | $36.20\% \pm 4.79\%$ | — |
| | Adaptive LoRA CoT | 37.40% | [33.20%, 41.60%] | — | — | — |
| | Direct Zero-Shot | 38.80% | [34.60%, 43.20%] | — | $38.80\% \pm 3.49\%$ | — |
| | **Adaptive Dynamic Routing** | **39.60%** | **[35.60%, 44.20%]** | $+0.80\%$ $[-2.00\%, +3.60\%]$ | $\mathbf{39.60\% \pm 2.24\%}$ | 0.18 ($p=0.6714$) |
| | *Oracle (Direct + Adaptive LoRA)* | *49.20%* | *[44.80%, 53.60%]* | $+10.40\%$ $[+6.80\%, +14.20\%]$ | — | — |

> **Lưu ý:** Độ lệch chuẩn 5-Fold phản ánh độ phân tán giữa các phân tập con (*partition variability*), không phải dao động giữa các lần chạy (bằng 0 do giải mã tất định).

---

## 2. Phân tích Chi tiết theo Tập dữ liệu

### 2.1. SLAKE Medical VQA ($N = 1.061$)

| Phân nhóm | Số mẫu | No-CoT | Standard CoT | **Adaptive Prompting** |
|---|---:|---:|---:|---:|
| **CLOSED (Yes/No)** | 416 | 69.47% | 61.78% | **71.15%** |
| **OPEN** | 645 | 37.83% | 35.66% | **40.62%** |
| **Toàn tập** | **1.061** | **50.24%** | **45.90%** | **52.59%** |

- **Bộ phân loại định tuyến (không dùng metadata):**
  - Phân loại 2 lớp (`answer_type`): Regex đạt **94.82%** ($N=1.061$), TF-IDF + Logistic Regression đạt **99.53%** ($N=213$).
  - Phân loại 4 lớp (`adaptive_route`): TF-IDF + Logistic Regression đạt **97.65%** (Macro F1: **97.73%**, $N=213$).
- **Đánh giá Ngoài mẫu (Nested 5-Fold OOF, $N = 1.061$):** ML Router đạt **$52.50\% \pm 2.23\%$** ($\Delta = +2.26\% \pm 1.44\%$, dương trên cả 5 fold).

### 2.2. CharXiv Scientific Charts ($N = 500$)

| Nhóm câu hỏi (`sub_type`) | Số mẫu | Direct | Standard CoT | Adaptive LoRA CoT | **Adaptive Routed** | $\Delta$ vs Direct |
|---|---:|---:|---:|---:|---:|---:|
| **Number-in-General** | 126 | 26.98% | 28.57% | **30.16%** | **30.16%** | **+3.17%** |
| **Number-in-Chart** | 115 | 45.22% | 35.65% | 45.22% | **45.22%** | 0.00% |
| **Text-in-General** | 46 | 47.83% | 39.13% | 39.13% | **47.83%** | 0.00% |
| **Text-in-Chart** | 213 | 40.38% | 40.38% | 37.09% | **40.38%** | 0.00% |
| **Toàn tập** | **500** | **38.80%** | **36.20%** | **37.40%** | **39.60%** | **+0.80%** |

- **Trần Oracle:**
  - Direct + Adaptive LoRA CoT: **49.20%** (246/500 — cả hai đúng: 135, chỉ Direct: 59, chỉ LoRA: 52).
  - Direct + Standard CoT: **51.60%** (258/500 — cả hai đúng: 117, chỉ Direct: 77, chỉ CoT: 64).
  - Khoảng cách **9.60%** (49.20% vs 39.60%) cho thấy giới hạn của quy tắc Heuristic tĩnh theo `Number`/`Text` và tiềm năng của bộ định tuyến theo độ khó (*Difficulty-Aware Router*).

---

## 3. Bộ Định tuyến Học máy (End-to-End không dùng Metadata)

### 3.1. Ablation Đặc trưng trên CharXiv Holdout ($N = 100$)

| Cấu hình Router | Đặc trưng | Accuracy | Macro F1 | Weighted F1 |
|---|---|---:|---:|---:|
| Vision-Only | Canny Edge Density, Laplacian Variance, Entropy, Aspect Ratio | 40.00% | 39.78% | 39.93% |
| Text-Only | TF-IDF N-grams (750 features, leak-free) | 86.00% | 85.86% | 85.91% |
| **Multimodal** | **Text + Visual Complexity (StandardScaler + LogReg)** | **86.00%** | **85.91%** | **85.96%** |

### 3.2. Hiệu năng VQA Đầu-cuối với Learned Router (CharXiv)

- **Holdout Test ($N = 100$):** Direct = `33.00%` | Heuristic (`sub_type`) = `35.00%` | **Learned Router = `35.00%`** (Wilson 95% CI: $[26.36\%, 44.75\%]$).
- **Nested 5-Fold OOF ($N = 500$):** Direct = `38.80%` | Heuristic = `39.60%` | **Learned Router = `39.40% ± 3.20%`** (197/500, chênh đúng 1 câu so với Heuristic dùng nhãn thật).

---

## 4. Giới hạn Ghi nhận

- Trên **CharXiv**, mức tăng toàn tập $+0.80\%$ chưa đạt ý nghĩa thống kê ($p = 0.6714$) do luật Heuristic tĩnh theo `sub_type` chưa phân tách được độ khó trực quan của từng biểu đồ.
- Trên **SLAKE**, tập $1.061$ mẫu trích từ tập kiểm thử chính thức nên đánh giá 5-fold chứng minh tính ổn định nội bộ (*internal stability*) của bộ định tuyến, chưa thay thế cho kiểm định trên tập dữ liệu y khoa độc lập bên ngoài.
- Khác biệt nhỏ giữa các phiên bản `scikit-learn` (1.7.x vs 1.9.x) trong tối ưu L-BFGS có thể gây lệch $\pm 1$ mẫu; [`verify_results.py`](verify_results.py) đã cấu hình sẵn ngưỡng dung sai tương ứng.
