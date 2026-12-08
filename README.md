# VLM-Charts

Hệ thống VQA sử dụng **Qwen2.5-VL-7B** kết hợp **Adaptive Dynamic Routing** và Web Demo (Gemini & Qwen VL Cloud API).

## Cài đặt

```bash
git clone https://github.com/thns219/VLM-Charts.git
cd VLM-Charts
python -m venv .venv
.\.venv\Scripts\Activate.ps1   # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Sử dụng

**Chạy Web Demo** (yêu cầu Python 3.10+):

```powershell
$env:GEMINI_API_KEY="your_api_key"
$env:OPENROUTER_API_KEY="your_openrouter_key"   # tùy chọn
python run_demo.py
```

**Kiểm chứng kết quả thực nghiệm:**

```bash
python analysis/verify_results.py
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

## Tài liệu

- [Báo cáo đánh giá thực nghiệm](analysis/ACADEMIC_EVALUATION_REPORT.md)
- [Hướng dẫn chi tiết Demo](demo/README_SETUP.md)
