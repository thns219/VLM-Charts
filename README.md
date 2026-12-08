# VLM-Charts

Hệ thống Hỏi Đáp Thị Giác (**Visual Question Answering**) sử dụng **Qwen2.5-VL-7B** kết hợp cơ chế **Adaptive Dynamic Routing**, kèm ứng dụng Web Demo chạy trên Cloud API (Gemini & Qwen VL).

## Yêu cầu

- Python 3.10+
- `pip`

## Cài đặt

```bash
git clone https://github.com/thns219/VLM-Charts.git
cd VLM-Charts

python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# Linux / macOS
# source .venv/bin/activate

pip install -r requirements.txt
```

## Khởi chạy nhanh

### 1. Chạy Web Demo

Cấu hình API key qua biến môi trường (hoặc tệp `.env` / `api_key.txt`):

```powershell
# Windows PowerShell
$env:GEMINI_API_KEY="your_gemini_api_key"
$env:OPENROUTER_API_KEY="your_openrouter_api_key"   # tùy chọn (cho Qwen VL)
python run_demo.py
```

```bash
# Linux / macOS
GEMINI_API_KEY="your_gemini_api_key" python run_demo.py
```

Mở trình duyệt tại `http://localhost:8501`. Xem chi tiết cấu hình tại [demo/README_SETUP.md](demo/README_SETUP.md).

### 2. Xác minh kết quả thực nghiệm

```bash
python analysis/verify_results.py
python analysis/supplementary_checks.py
```

## Cấu trúc dự án

```text
VLM-Charts/
├── analysis/       # Báo cáo thực nghiệm & script kiểm chứng tái lập
├── demo/           # Ứng dụng Web VQA Demo (Backend & Frontend)
├── eval/           # Script đánh giá, chuẩn hóa đáp án & vẽ biểu đồ
├── figures/        # Biểu đồ kết quả & sơ đồ kiến trúc
├── models/         # Script huấn luyện LoRA, baseline & CoT
├── rag/            # Pipeline Multimodal RAG & Hybrid Retrieval
├── results/        # Dữ liệu kết quả thực nghiệm (CSV/JSON)
├── run_demo.py     # Khởi chạy nhanh Web Demo
└── requirements.txt
```

## Tài liệu chi tiết

- Báo cáo đánh giá thực nghiệm: [analysis/ACADEMIC_EVALUATION_REPORT.md](analysis/ACADEMIC_EVALUATION_REPORT.md)
- Hướng dẫn cài đặt Demo: [demo/README_SETUP.md](demo/README_SETUP.md)
