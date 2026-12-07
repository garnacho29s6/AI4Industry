# AI4Industry v2.2 Preview

**Release:** v2.2-preview.1 — 07/12/2026  
**Mục đích:** bản triển khai độc lập tạm thời để kiểm tra latency end-to-end và offline deployment, giữ nguyên phương pháp G4 tốt nhất ở Phase 4. Nhánh nghiên cứu P5.2 tiếp tục riêng.

## 1. Baseline lịch sử và trạng thái

| Chỉ số | P4 Qwen3-VL G4 (252 dev, Tesla T4) |
|---|---:|
| Accuracy | 228/252 = 90,48% |
| Invalid rate | 1/252 = 0,40% |
| Latency P50 (preprocess + generation) | 1,256 s |
| Latency P95 (preprocess + generation) | 1,532 s |
| Peak PyTorch allocated VRAM | 3,262 GiB |

**Không phải số đo của Preview.** P4 sử dụng frozen retrieval. Preview chạy retrieval thật, giữ cả encoder và generator trong bộ nhớ. Vì vậy latency/VRAM thực tế và Accuracy cần benchmark lại.

## 2. Pipeline

- Nhận đúng một câu hỏi tại mỗi lần `predict()`; không batch nhiều câu.
- E5-small FP32 (revision cố định) + technical BM25 top 40 ở cả D1 và D3.
- Hybrid RRF 60/40, constant 20, top 20, tối đa một view trên mỗi parent.
- Chọn tối đa bốn D1 parents, D3 semantic evidence tối đa 650 token, context tổng tối đa 1.800 token (max token count từ hai tokenizer như P4).
- Chọn một ảnh D3 budget 512 visual tokens, kiểm tra SHA-256 và geometry, không resize thêm.
- Qwen3-VL-4B-Instruct NF4 double quant, FP16 compute, SDPA, greedy generation, `max_new_tokens=32`.
- Parser theo benchmark gốc: single choice `A`, multi-answer `A,C`, true/false `True` hoặc `False`.

Đây là bản baseline, chưa tích hợp adaptive token budget, dynamic vision, reasoning mới hoặc constrained decoding chưa được đánh giá.

## 3. Cấu trúc

```text
AI4Industry_v2_2_Preview/
├── main.py                   # CLI / stdin, từng câu một
├── prepare.py                # Tải model và build dense indexes một lần
├── preflight.py              # Kiểm tra dependency và CUDA
├── config.json               # Protocol cố định
├── requirements.txt
├── example_question.json
├── ai4industry/
│   ├── engine.py             # API AI4Industry
│   ├── encoder.py            # E5, average pooling + L2 normalization
│   ├── retrieval.py          # BM25, dense cache, RRF
│   ├── technical_tokenizer.py
│   ├── context.py            # P4 evidence assembly
│   ├── prompt.py             # P4 prompt
│   ├── scoring.py            # Parser / evaluator gốc
│   └── runtime.py
├── knowledge_base/          # K0 + D3 + 187 ảnh budget 512
├── benchmark/               # Live dev benchmark, historical aggregate, validation
└── tests/                   # CPU tests + replay verification
```

KB đóng gói 1.287 text views, 456 semantic views, 824 searchable text parents (836 parents lưu trữ), 187 semantic parents và 187 ảnh, trích từ release v2.1 RC đã áp dụng v2.2 P1 patch. Chỉ giữ các file inference cần thiết. Không chứa dev/holdout questions, đáp án, oracle context hoặc rankings theo question ID. Các file benchmark lịch sử chỉ chứa protocol và số liệu tổng hợp.

Model weights và dense matrices không có sẵn trong ZIP. `prepare.py` tạo hai thư mục `models/` và `indexes/`.

## 4. Cài đặt trên Linux NVIDIA GPU / Colab

Khuyến nghị dùng runtime mới hoặc virtualenv riêng. Không cài đè môi trường P2/P3 hoặc P5.2 đang chạy. Python 3.13 là phiên bản môi trường P4, chưa xác minh các phiên bản Python khác. PyTorch CUDA và torchvision tương thích cần được cài sẵn theo driver GPU. Colab GPU thường đã có sẵn; không tự đổi torch nếu CUDA hoạt động.

```bash
nvidia-smi
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python -m pip install --no-cache-dir -r requirements.txt
python preflight.py
python tests/test_cpu.py
```

`requirements.txt` cố định phiên bản thư viện generation ghi nhận từ P4 (bỏ dependency PDF không cần dùng) và NumPy từ P2. Nếu `ImportError` liên quan `BASE_VIDEO_PROCESSOR_DOCSTRING` hoặc `BACKENDS_MAPPING`, tạo môi trường sạch; không patch source Transformers. PyTorch và torchvision không bị khóa trong file vì cần đúng bản CUDA cho GPU đích; ghi nhận khi benchmark. Nếu pin không khả dụng ở môi trường mới, phải thiết lập protocol mới và đo lại.

## 5. Chuẩn bị model và indexes (chỉ một lần)

Có mạng khi chuẩn bị. Có thể đặt `HF_TOKEN` trong environment nếu cần; không nhúng secret vào code. Download theo revision đã lưu trong P4/P2, bao gồm generator weights, E5 weights và chỉ processor/tokenizer của Qwen3.5. Không tải Qwen3.5 weights và không load hai LLM.

```bash
python prepare.py --download --build-indexes
```

Có thể chuẩn bị dense index trên CPU nếu chưa có GPU:

```bash
python prepare.py --download --build-indexes --device cpu
```

Tùy chọn `--models-dir` và `--indexes-dir` để lưu vào thư mục chung/persistent. Dành đủ dung lượng cho weights gốc chưa quantize và cache; NF4 được load/quantize khi khởi động. Nếu chuẩn bị trên máy có mạng rồi chuyển sang máy thi offline, sao chép thư mục source, `models/`, `indexes/` và môi trường Python đã cài hoặc wheelhouse tương thích. Nên đặt weights và indexes trên SSD địa phương khi thi.

Các model được pin theo revision, lưu manifest và kiểm tra tên/kích thước file; KB và dense matrices được kiểm tra SHA-256. Chưa có kiểm định SHA-256 toàn bộ weights tại mỗi lần khởi động.

## 6. Chạy inference

```bash
python main.py --question example_question.json
```

Hoặc mở tiến trình lâu dài để không load model lại cho mỗi câu:

```bash
python main.py --stdin
```

Mỗi dòng stdin là một JSON object. stdout chỉ in đáp án chuẩn; log ra stderr. Nếu output không hợp lệ thì báo lỗi/exit 2, không tự đoán đáp án. `--trace` xuất JSON diagnostics thay vì đáp án đơn lẻ.

API Python:

```python
from ai4industry import AI4Industry

ai = AI4Industry()  # load đúng một lần
q = {
    "id": "example-001",  # tùy chọn, không dùng để retrieval
    "question": "RS-232 dùng cho mục đích gì?",
    "description": None,
    "options": {"A": "Truyền thông nối tiếp", "B": "Cấp nguồn AC", "C": "Đo nhiệt độ", "D": "Lưu ảnh"},
    "question_type": "single_choice"
}
print(ai.predict(q))
# Hoặc kết quả có metrics và evidence trace:
print(ai.predict_with_trace(q))
```

Chỉ dùng một trong hai hàm cho một request thực tế. `predict_with_trace()` không chạy thêm verifier; nếu raw output invalid, trả `answer=None` cùng `valid=False`. Không có fallback làm đẹp Accuracy. Không truyền `answer`, `source_page`, hay trường gold vào runtime; schema không chính thức của BTC sẽ cần adapter riêng.

Runtime tự đặt `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1` và `local_files_only=True`. Chưa kiểm định thực tế trên máy GPU ngắt mạng, nên cần smoke test offline sau chuẩn bị.

## 7. Benchmark end-to-end đủ 252 câu dev

Sử dụng file dev riêng đã có trong Drive, không dùng 118 holdout.

```bash
python benchmark/run_dev.py \
  --dev-zip /path/to/AI4Industry_BQ06_v2_RC_dev.zip \
  --out logs/preview_dev_01
```

Benchmark lưu từng câu vào `predictions.jsonl` và resume với cùng thư mục nếu protocol không đổi. Đọc gold riêng sau inference; không đưa gold vào prompt. Báo cáo Accuracy, invalid rate, latency P50/P95/P99 theo từng bước, input/output tokens và peak VRAM. Startup và warmup được đo riêng. ZIP kết quả: `logs/preview_dev_01.zip`. Đổi tên run khi thay GPU hoặc phiên bản thư viện/cấu hình.

## 8. Kiểm định phát hành

- CPU structural tests: 9/9 đạt.
- Kiểm tra SHA-256 và geometry của 187 ảnh.
- BM25 top-40 khớp 252/252 câu trên mỗi nhánh K0/D3 so với P3/P2.
- RRF top-20 khớp 252/252 trên mỗi nhánh khi tái sử dụng **dense ranking lịch sử**, không phải dense inference mới.
- ContextBuilder khớp hàm P4 gốc trên 252/252 khi cùng dùng mock tokenizer.
- Chấm lại G4 lịch sử: 228/252 đúng, 1 invalid.

Có thể kiểm tra context với tokenizer thật (và đọc logs lịch sử riêng):

```bash
python tests/replay_check.py \
  --dev /path/to/AI4Industry_BQ06_v2_RC_dev.zip \
  --p2 /path/to/v22_p2_full_model_comparison_01_results.zip \
  --p3 /path/to/v22_p3_chunking_01_results.zip \
  --p4 /path/to/v22_p4_generation_01_results.zip \
  --models-dir models
```

### Giới hạn / quyết định triển khai

1. Runtime E5 dùng `AutoModel` + masked mean pooling + L2 normalization theo E5 model card, thay cho SentenceTransformers ở P2/P3, để tránh xung đột Transformers 4.x với 5.x. Cùng model/revision và công thức pooling, nhưng thay đổi backend có thể làm lệch ranking. Cần benchmark live.
2. Tái sử dụng một query embedding cho D1 và D3; E5 và Qwen được giữ cùng lúc trong VRAM mặc định, có tùy chọn `--encoder-device cpu` để thử đánh đổi. Chưa có số đo VRAM end-to-end.
3. Dùng Qwen3.5 tokenizer chỉ để tái hiện quy tắc context budget P4, không phải LLM thứ hai trong inference.
4. Không tự động đưa thêm ảnh/compute hoặc adaptive reasoning khi baseline chưa ổn định. Giữ P4 G4 làm đối chứng; không đồng nghĩa Preview đạt sẵn 90,48%.
5. Chưa test với A30/L4/L40 hoặc GPU chính thức, chưa kiểm định offline toàn hệ thống, chưa xác minh định dạng submission và quy định tổng tham số của BTC.
6. Chưa chạy real tokenizer/processor và NF4 GPU inference trong môi trường tạo package vì không có CUDA và model weights. `preflight.py`, live benchmark và optional replay check sẽ kiểm tra ở máy người dùng.

Tham chiếu phương pháp E5: https://huggingface.co/intfloat/multilingual-e5-small
# AI4Industry
