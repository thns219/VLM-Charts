# Hướng dẫn Cài đặt & Khởi chạy Web Demo

Ứng dụng Web VQA Demo chạy hoàn toàn trên Cloud API (không yêu cầu GPU local), hỗ trợ 2 engine:

| Engine | Model | API Key |
|---|---|---|
| **Gemini (Cloud VLM)** | `gemini-2.5-flash` / `gemini-2.5-flash-lite` | `GEMINI_API_KEY` (bắt buộc) |
| **Qwen VL (Cloud API)** | `Qwen2.5-VL-72B` (OpenRouter) hoặc `Qwen2.5-VL-7B` (HF API) | `OPENROUTER_API_KEY` (ưu tiên) hoặc `HF_TOKEN` (tùy chọn) |

---

## 1. Cài đặt

Từ thư mục gốc của dự án:

```bash
pip install -r requirements.txt
```

Hoặc cài tối thiểu cho riêng Demo:

```bash
pip install pillow google-genai requests
```

---

## 2. Cấu hình API Key

Bạn có thể truyền key qua **biến môi trường** hoặc lưu vào tệp cục bộ (đã được `.gitignore` bỏ qua):

- Gemini: `GEMINI_API_KEY` hoặc `api_key.txt` / `.env`
- OpenRouter (ưu tiên cho Qwen): `OPENROUTER_API_KEY` hoặc `demo/openrouter_key.txt` / `.env`
- HuggingFace (fallback cho Qwen): `HF_TOKEN` hoặc `demo/hf_token.txt` / `.env`

---

## 3. Khởi chạy

### Windows (PowerShell)

```powershell
$env:GEMINI_API_KEY="your_gemini_api_key"
$env:OPENROUTER_API_KEY="your_openrouter_api_key"  # tùy chọn
python run_demo.py
```

### Linux / macOS

```bash
GEMINI_API_KEY="your_gemini_api_key" OPENROUTER_API_KEY="your_openrouter_api_key" python run_demo.py
```

Sau khi khởi chạy, truy cập `http://localhost:8501` (hoặc cổng hiển thị trong terminal).

---

## 4. Cấu trúc thư mục `demo/`

```text
demo/
├── server.py          # Backend HTTP server (Dual-Engine Cloud API)
├── README_SETUP.md    # Hướng dẫn cài đặt demo
├── static/            # Giao diện web (HTML, CSS, JS)
└── sample_images/     # Ảnh mẫu CharXiv & SLAKE
```
