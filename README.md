# Phân loại lỗi bề mặt tấm thép

Phân loại **7 loại lỗi bề mặt tấm thép** từ **đặc trưng hình học và độ sáng**, dùng các mô hình học máy cổ điển với chiến lược **One-vs-Rest (OvR)**.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Vehicle666/steel-plate-fault-classification/blob/main/notebooks/01_train_colab.ipynb)

## Thông tin đề tài

| Mục | Nội dung |
|---|---|
| Tên đề tài | Phân loại loại lỗi bề mặt tấm thép từ đặc trưng hình học và độ sáng |
| Mô hình | SVM, k-NN, Random Forest, Extra Trees, Gradient Boosting |
| Chiến lược đa lớp | One-vs-Rest (OvR) |
| Đánh giá | Accuracy, Balanced accuracy, Macro/Weighted F1, Ma trận nhầm lẫn |
| Dataset | [Steel Plates Faults – UCI ML Repository](https://archive.ics.uci.edu/dataset/198/steel+plates+faults) |
| Quy mô | 1.941 mẫu, 27 đặc trưng, 7 lớp lỗi |
| Mức độ | Trung bình |

### Lưu ý về dữ liệu

- Nhãn gốc ở dạng **one-hot 7 cột** → được chuyển về **một nhãn duy nhất** (`idxmax`).
- 7 lớp: `Pastry`, `Z_Scratch`, `K_Scatch`, `Stains`, `Dirtiness`, `Bumps`, `Other_Faults`.
- Lớp **`Other_Faults`** gom nhiều dạng lỗi khác nhau nên rất khó tách → cần phân tích riêng trong confusion matrix.

### Phân bố lớp (đã kiểm tra)

| Lớp | Số mẫu |
|---|---:|
| Other_Faults | 673 |
| Bumps | 402 |
| K_Scatch | 391 |
| Z_Scratch | 190 |
| Pastry | 158 |
| Stains | 72 |
| Dirtiness | 55 |
| **Tổng** | **1.941** |

Dữ liệu sạch: không có giá trị thiếu, mỗi dòng có đúng 1 nhãn one-hot = 1. Tập dữ liệu **mất cân bằng** (lớp lớn nhất gấp ~12 lần lớp nhỏ nhất) nên dùng thêm macro-F1 và balanced accuracy.

## Kết quả lần chạy hiện tại (random_state=42)

Ứng viên được xếp hạng bằng validation macro-F1. Chỉ Extra Trees được đánh giá trên test sau khi
chọn mô hình; các ô test còn lại cố ý để trống.

| Hạng | Mô hình | Train macro-F1 | Validation macro-F1 | Gap train-validation |
|---:|---|---:|---:|---:|
| 1 | **Extra Trees** | 0.9773 | **0.8018** | 0.1755 |
| 2 | SVM (RBF) | 0.8583 | 0.7826 | 0.0756 |
| 3 | Random Forest | 0.9871 | 0.7787 | 0.2085 |
| 4 | Gradient Boosting | 0.8703 | 0.7437 | 0.1266 |
| 5 | k-NN | 0.8026 | 0.7208 | 0.0817 |

**Extra Trees test:** accuracy 0.7635, balanced accuracy 0.7984, macro-F1 0.8021,
weighted-F1 0.7662. Gap của các mô hình cây cho thấy vẫn còn dấu hiệu overfit; kết quả
validation/test không phải bảo đảm cho dữ liệu tương lai.

![So sánh mô hình](reports/figures/metrics_comparison.png)

![Confusion matrix 5 mô hình](reports/figures/confusion_matrices_all.png)

Nhận xét nhanh: các mô hình cây (Gradient Boosting, Extra Trees, Random Forest) cho kết quả tốt nhất; `Other_Faults` là lớp bị nhầm nhiều nhất vì bản chất là lớp "gộp", trong khi `Dirtiness` (chỉ 55 mẫu) khó học do thiếu dữ liệu.

## Chạy trên Google Colab (tự push từng bước, không sợ mất runtime)

Bấm badge Colab ở trên, hoặc mở [`notebooks/01_train_colab.ipynb`](notebooks/01_train_colab.ipynb).

**Chuẩn bị 1 lần:** tạo **Fine-grained Personal Access Token** (Settings → Developer settings → Personal access tokens), chọn repo này, cấp quyền **Contents: Read and write**; thêm vào **Colab Secrets** (🔑) với tên `GH_TOKEN` và bật *Notebook access*.

Trước khi mở Colab, hãy push các thay đổi source/notebook hiện tại lên nhánh `main`; notebook clone code từ GitHub, không lấy thay đổi chưa push trong máy local.

Notebook sẽ:

1. Nạp token từ Colab Secrets (không ghi token vào repo).
2. `git clone` repo từ GitHub.
3. Cài `requirements.txt`.
4. Chạy `python -m src.train --push`: **sau mỗi mô hình** tự commit + push `reports/` và `checkpoints/`; model cuối cùng cũng được push.
5. Hiển thị kết quả validation, điểm test cuối cùng và confusion matrix. Không cần tải artifact về máy.

### Chống overfitting và đánh giá

- Chia dữ liệu phân tầng thành **70% train / 15% validation / 15% test**.
- Chỉ train trên train; scaler cũng chỉ fit trên train. Chọn mô hình bằng **validation macro-F1**.
- Chỉ đánh giá test **một lần**, sau khi đã chọn mô hình; model cuối được fit lại trên train + validation.
- Random Forest/Extra Trees giới hạn độ sâu, số mẫu lá và số đặc trưng mỗi lần chia; k-NN dùng 7 láng giềng đồng trọng số.
- Gradient Boosting giảm learning rate, giới hạn độ sâu, dùng subsampling và early stopping.
- Báo cáo macro-F1 train/validation và khoảng cách giữa chúng để nhận biết dấu hiệu overfit; đây là chẩn đoán, không bảo đảm loại bỏ hoàn toàn overfit.

### Chống mất tiến độ

- Khi bắt đầu một lượt train mới, checkpoint rỗng được push trước để resume không nhầm kết quả của lượt cũ. Mỗi ứng viên xong → 1 commit validation; sau đó có commit cuối chứa test report và `models/best_model.joblib`.
- Trạng thái train nằm ở `checkpoints/train_state.json` (config, metrics, dự đoán của từng mô hình đã xong) và **được push lên GitHub**.
- Runtime chết → mở runtime mới, chạy lại mục 1 của notebook rồi chạy:

```powershell
python -m src.train --resume --push
```

Các mô hình đã có trong checkpoint phù hợp sẽ được **bỏ qua**, chỉ train phần còn thiếu. Checkpoint phiên bản trước không tương thích với quy trình mới và sẽ tự động bỏ qua. Nếu đổi `--test-size`, `--validation-size`, `--random-state` hoặc nội dung dữ liệu, pipeline sẽ train lại từ đầu.

> Checkpoint lưu metrics và dự đoán validation để resume. Model cuối, báo cáo và checkpoint đều được commit/push lên GitHub; không cần tải artifact xuống.

## Chạy local

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python -m src.train                  # huấn luyện + đánh giá
python -m src.train --resume         # train tiếp từ checkpoint
python -m src.train --push           # tự commit & push sau mỗi mô hình
python -m src.train --no-save        # chạy thử đầy đủ nhưng không ghi artifact
python -m src.train --test-size 0.15 --validation-size 0.15 --random-state 7
```

### Demo model trên web

Sau khi train với cấu hình mặc định, chạy:

```powershell
streamlit run app.py
```

App có 2 tab:

- **Dự đoán dữ liệu mới:** bấm **Browse files**, mở thư mục [data/incoming/](data/incoming/) và chọn một file CSV mẫu (hoặc file dữ liệu thật lấy từ nơi khác). App đọc 27 đặc trưng, dự đoán loại lỗi, hiển thị độ tin cậy, xác suất theo lớp và cho tải kết quả về.
- **Đánh giá trên tập test:** xem accuracy, balanced accuracy, F1-macro, F1-weighted và confusion matrix của mô hình trên tập test.

File CSV cần có header và đủ 27 cột đặc trưng; cột nhãn thật `Nhan_thuc_te` là tuỳ chọn. File không header (27/28/34 cột) và file gốc UCI cũng được hỗ trợ. Nhãn thật chỉ dùng để đối chiếu, không được đưa vào model. Tập test chỉ dùng để đánh giá, không dùng để tinh chỉnh model. Demo này nhận dữ liệu dạng bảng, không nhận ảnh.

Để có URL miễn phí trên Streamlit Community Cloud:

1. Commit và push source, `requirements.txt`, `models/best_model.joblib` cùng dữ liệu cần thiết lên GitHub.
2. Đăng nhập Streamlit Community Cloud bằng GitHub và chọn **Create app**.
3. Chọn repository này, branch `main`, file `app.py`, rồi deploy.

Sau khi deploy, ứng dụng sẽ có URL dạng `https://<ten-app>.streamlit.app`. Mỗi lần cập nhật code/model, push thay đổi lên GitHub để app tự deploy lại.

Kết quả sinh ra:

| Đường dẫn | Nội dung |
|---|---|
| `reports/results.csv`, `results.md` | Điểm train/validation; test của mô hình được chọn |
| `reports/classification_report_*.txt` | Báo cáo validation và test cuối |
| `reports/figures/*.png` | Confusion matrix validation/test & biểu đồ so sánh |
| `checkpoints/train_state.json` | Trạng thái train để resume (có commit) |
| `models/best_model.joblib` | Pipeline (scaler + model) tốt nhất |

## Cấu trúc project

```
.
├── checkpoints/
│   └── train_state.json              # trạng thái train để --resume
├── data/
│   ├── raw/                          # dataset gốc UCI (có commit, < 1 MB)
│   ├── incoming/                     # file CSV mẫu để thử dự đoán dữ liệu mới
│   └── processed/                    # dữ liệu trung gian (không commit)
├── models/                           # model cuối đã huấn luyện (được push)
├── notebooks/
│   └── 01_train_colab.ipynb          # notebook chạy trên Colab
├── reports/
│   ├── figures/                      # confusion matrix, biểu đồ
│   ├── results.csv / results.md
│   └── classification_report_*.txt
├── src/
│   ├── config.py                     # đường dẫn, hằng số
│   ├── data.py                       # đọc dữ liệu, one-hot → nhãn, chia tập
│   ├── download_data.py              # tải dataset từ UCI
│   ├── git_sync.py                   # commit & push từng bước (Colab)
│   ├── models.py                     # 5 mô hình bọc OvR
│   └── train.py                      # huấn luyện, checkpoint, resume, push
├── requirements.txt
└── README.md
```

## Phương pháp

1. Đọc `Faults.NNA` (tab-separated, không header), gán tên cột từ `Faults27x7_var`.
2. Chuyển 7 cột one-hot → 1 nhãn (`Other_Faults`, `Bumps`, ...).
3. Chia **stratified 70/15/15** thành train, validation và test.
4. Chuẩn hoá `StandardScaler` trong `Pipeline` (fit trên train; fit train+validation cho mô hình cuối).
5. Mỗi mô hình bọc `OneVsRestClassifier` → 7 bộ phân loại nhị phân; Gradient Boosting dừng sớm.
6. Chọn mô hình theo validation macro-F1; test chỉ đánh giá mô hình đã chọn.

## Trạng thái

- [x] Khởi tạo môi trường & cấu trúc project
- [x] Tải và khảo sát dataset
- [x] Tiền xử lý (one-hot → nhãn, chuẩn hoá, chia train/validation/test)
- [x] Huấn luyện 5 mô hình với OvR
- [x] Đánh giá & confusion matrix
- [x] Notebook Colab lấy code từ GitHub
- [x] Checkpoint sau mỗi mô hình + tự push lên GitHub + resume
- [ ] Viết báo cáo chi tiết

## Trích dẫn

> Buscema, M. (2013). Steel Plates Faults [Dataset]. UCI Machine Learning Repository.
> https://doi.org/10.24432/C5J590
