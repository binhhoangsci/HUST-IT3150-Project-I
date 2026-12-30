# Dự đoán cặp gene Synthetic Lethality bằng học máy

Dự án xây dựng và đánh giá các mô hình học máy (Logistic Regression, XGBoost, MLP và Graph Convolutional Network — GCN) để phân loại cặp gene người có quan hệ **Synthetic Lethality (SL)** hay **NONSL**, dựa trên nhãn từ **SynLethDB 3.0**, đặc trưng phụ thuộc/biểu hiện gene từ **DepMap Public 26Q3**, và mạng liên kết chức năng từ **STRING v12.5**.

> **Lưu ý diễn giải:** Xác suất/điểm dự đoán của mô hình chỉ là tín hiệu xếp hạng ưu tiên (prioritization signal) dựa trên dữ liệu lịch sử, **không phải** bằng chứng thực nghiệm chứng minh quan hệ nhân quả hay khả năng ứng dụng lâm sàng trực tiếp.

---

## 1\. Cấu trúc mã nguồn

```
HUST-IT3150-Project-I/
├── 01_preprocess_labels.py                 # Chuẩn hóa cặp gene không thứ tự và nhãn SL/NONSL từ SynLethDB
├── 02_preprocess_depmap.py                 # Lọc ma trận CRISPR, Expression và Model metadata từ DepMap
├── 03_analyze_gene_universe.py             # Thống kê phân bố partner, GO/pathway enrichment, STRING centrality
├── 04_build_pair_dataset.py                # Tạo 8 đặc trưng DepMap đối xứng và chia train/val/test non-contextual
├── 05_add_string_pair_features.py          # Ghép 2 đặc trưng STRING vào tập non-contextual (giữ nguyên split)
├── 06_train_logistic_regression.py         # Baseline Logistic Regression (non-contextual, 10 features)
├── 07_compare_feature_sets.py              # Ablation so sánh bộ đặc trưng 10 → 5 trên validation
├── 08_train_xgboost.py                     # Baseline XGBoost (non-contextual, 10 features)
├── 09_tune_hyperparameters.py              # Tuning LR & XGBoost bằng 5-fold StratifiedKFold trên train
├── 10_evaluate_tuned_models.py             # Đánh giá mô hình non-contextual đã tuned trên test
├── 11_build_contextual_pair_dataset.py     # Xây dựng tập contextual (pair, ModelID) và chia StratifiedGroupKFold
├── 12_train_contextual_baselines.py        # Baseline mặc định LR & XGBoost (contextual, 10 features)
├── 13_tune_contextual_hyperparameters.py   # Tuning contextual bằng 5-fold StratifiedGroupKFold theo pair_id
├── 14_evaluate_tuned_contextual_models.py  # Đánh giá mô hình contextual đã tuned trên test
├── 15_run_five_feature_models.py           # Baseline & Tuned LR/XGBoost với 5 đặc trưng gọn (cả 2 nhánh)
├── 16_run_gnn_models.py                    # Huấn luyện GCN baseline trên đồ thị STRING (4 node features + pair STRING)
├── 17_tune_gnn_models.py                   # Tuning GCN 5-fold CV (non-contextual & contextual)
├── 18_source_filtered_benchmark.py         # Kiểm định độ nhạy với tập nhãn lọc nguồn thực nghiệm (screen whitelist)
├── 19_gene_cold_start_benchmark.py         # Đánh giá cold-start theo gene (CV2: 1 gene mới, CV3: 2 gene mới)
├── 20_context_cold_start_benchmark.py      # Đánh giá cold-context (giữ nguyên cell line khỏi train)
├── 21_mlp_pair_baseline.py                 # Mô hình đối chứng MLP không đồ thị trên 5 đặc trưng cặp
├── 22_error_analysis.py                    # Phân tích lỗi theo bin STRING score, nguồn nhãn và cell line
├── contextual_model_utils.py               # Hàm tiện ích đọc dữ liệu và tính chỉ số theo từng context
├── pair_utils.py                           # Hàm chuẩn hóa khóa cặp gene không thứ tự
├── Reports/
│   └── generate_sl_figures.py              # Script sinh 3 biểu đồ PNG cho báo cáo và slide
├── tests/                                  # Unit tests kiểm tra ánh xạ ID, chuẩn hóa cặp, cell line và GCN
├── requirements.txt                        # Thư viện Python cho pipeline bảng và biểu đồ
└── requirements-gnn.txt                    # Thư viện bổ sung PyTorch cho GCN và MLP
```

---

## 2\. Môi trường thực thi & Cài đặt

### Thông số môi trường gốc (dùng để tái lập khớp hoàn toàn)

- **Hệ điều hành:** Windows 11 64-bit  
- **Quản lý môi trường:** Miniconda  
- **Phiên bản Python:** `3.13.9` (khuyến nghị `Python 3.11+`; dùng `3.13.9` để khớp đúng wheel các thư viện được ghim)  
- **Phần cứng tính toán:** Chạy hoàn toàn trên **CPU** (PyTorch bản CPU không dùng CUDA; XGBoost cấu hình `tree_method="hist"` trên CPU)  
- **Shell:** Windows PowerShell, chạy mọi lệnh từ thư mục gốc của repository

### Các thư viện Python được ghim phiên bản

| Thư viện | Phiên bản | File khai báo | Vai trò |
| :---- | ----: | :---- | :---- |
| `joblib` | `1.5.2` | `requirements.txt` | Lưu và nạp mô hình |
| `matplotlib` | `3.11.2` | `requirements.txt` | Vẽ biểu đồ báo cáo |
| `numpy` | `2.4.0` | `requirements.txt` | Xử lý mảng và tính toán số học |
| `scikit-learn` | `1.9.1` | `requirements.txt` | Chia tập dữ liệu, Logistic Regression, metrics |
| `scipy` | `1.16.3` | `requirements.txt` | Kiểm định thống kê (Mann–Whitney, hoán vị) |
| `xgboost` | `3.4.1` | `requirements.txt` | Mô hình XGBoost |
| `torch` | `2.15.0` | `requirements-gnn.txt` | Mô hình GCN và MLP (CPU) |

### Lệnh cài đặt (PowerShell)

```
# 1. Tạo và kích hoạt môi trường Conda (khuyến nghị)
conda create -n sl-project python=3.13.9 -y
conda activate sl-project

# 2. Cài đặt thư viện cho các mô hình bảng (LR, XGBoost) và phân tích
python -m pip install -r requirements.txt

# 3. Cài đặt thêm PyTorch (CPU) nếu chạy GCN (16, 17) và MLP (21)
python -m pip install -r requirements-gnn.txt
```

---

## 3\. Dữ liệu đầu vào (Không đi kèm trong repository)

Do dung lượng dữ liệu gốc lớn, thư mục `Data/` không được đẩy lên GitHub. Để tái lập kết quả, hãy tải đúng phiên bản các bộ dữ liệu bên dưới và đặt theo đúng cấu trúc thư mục:

| Bộ dữ liệu | Phiên bản | Nguồn tải | Các file cần đặt trong `Data/` |
| :---- | :---- | :---- | :---- |
| **SynLethDB** | 3.0 | [synlethdb.com/download](https://www.synlethdb.com/download) | `Data/Human.SL.detailed.tsv` `Data/Human.non.SL.detailed.tsv` |
| **DepMap** | Public 26Q3 | [depmap.org/portal/download/all/](https://depmap.org/portal/download/all/) (chọn release *DepMap Public 26Q3*) | `Data/DepMap/CRISPRGeneEffect.csv` `Data/DepMap/OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv` `Data/DepMap/Model.csv` |
| **STRING** | v12.5 (*Homo sapiens*, taxon 9606\) | [string-db.org (Homo sapiens)](https://string-db.org/cgi/download?species_text=Homo+sapiens) | `Data/9606.protein.links.v12.5.txt.gz` `Data/9606.protein.aliases.v12.5.txt.gz` |

> **Lưu ý:** Giữ nguyên hai file STRING ở định dạng nén `.gz` (Python đọc trực tiếp bằng `gzip`, không cần giải nén). Dữ liệu trong lần chạy báo cáo được tải ngày **2026-11-04**.

Cấu trúc thư mục `Data/` trước khi chạy script:

```
Data/
├── Human.SL.detailed.tsv
├── Human.non.SL.detailed.tsv
├── 9606.protein.links.v12.5.txt.gz
├── 9606.protein.aliases.v12.5.txt.gz
└── DepMap/
    ├── CRISPRGeneEffect.csv
    ├── OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv
    └── Model.csv
```

---

## 4\. Hướng dẫn tái lập kết quả từng bước

Chạy toàn bộ các lệnh dưới đây từ thư mục gốc của repository bằng PowerShell.

### Bước 1: Tiền xử lý & tạo bộ dữ liệu

```
python .\01_preprocess_labels.py
python .\02_preprocess_depmap.py
python .\03_analyze_gene_universe.py --skip-enrichment
python .\04_build_pair_dataset.py
python .\05_add_string_pair_features.py
python .\11_build_contextual_pair_dataset.py
```

- Bỏ cờ `--skip-enrichment` ở bước `03` nếu có kết nối Internet và muốn chạy lại GO/pathway enrichment qua g:Profiler.  
- Đầu ra chính: `Data\model_dataset_final\` (non-contextual: 135.855 cặp) và `Data\contextual_model_dataset\` (contextual: 208.419 mẫu / 107.213 cặp / 22 DepMap models).

### Bước 2: Huấn luyện, Ablation & Tuning các mô hình bảng

```
# Non-contextual (10 features) & Ablation 10 -> 5 features
python .\06_train_logistic_regression.py
python .\07_compare_feature_sets.py
python .\08_train_xgboost.py
python .\09_tune_hyperparameters.py
python .\10_evaluate_tuned_models.py

# Contextual (10 features)
python .\12_train_contextual_baselines.py
python .\13_tune_contextual_hyperparameters.py
python .\14_evaluate_tuned_contextual_models.py

# Bộ mô hình chính rút gọn 5 features (cả non-contextual & contextual)
python .\15_run_five_feature_models.py
```

### Bước 3: Huấn luyện & Tuning Graph Neural Network (GCN)

```
python .\16_run_gnn_models.py
python .\17_tune_gnn_models.py
```

> **Lưu ý thời gian chạy CPU:** Trên cấu hình CPU hiện tại, `16_run_gnn_models.py` nhánh non-contextual chạy hết 600 epoch; nhánh contextual và `17_tune_gnn_models.py` tốn nhiều thời gian trên CPU (khuyến nghị chạy trên máy có GPU/CUDA nếu muốn hoàn tất toàn bộ tuning GNN).

### Bước 4: Các kiểm định mở rộng & Phân tích lỗi

```
python .\18_source_filtered_benchmark.py
python .\19_gene_cold_start_benchmark.py
python .\20_context_cold_start_benchmark.py
python .\21_mlp_pair_baseline.py
python .\22_error_analysis.py
```

### Bước 5: Chạy Unit Tests & Tái tạo hình vẽ báo cáo

```
python -m unittest discover -s tests -v
python .\Reports\generate_sl_figures.py
```

---

## 5\. Thiết lập tái lập & Cơ chế Train / Validation / Test

### Random Seeds

Dự án không dùng một seed toàn cục duy nhất mà cố định trực tiếp tại từng phép toán ngẫu nhiên:

- **`42`**: Chia tập train/validation/test (`04`, `11`), 5-fold CV & randomized search (`09`, `13`, `15`), khởi tạo mô hình LR/XGBoost/MLP/GCN (`06`, `08`, `12`, `16`, `17`, `21`).  
- **`20261109`**: Kiểm định hoán vị 9.999 lần cho phân tích độ trung tâm STRING (`03`).

### Phân biệt vai trò `validation.tsv` giữa Baseline và Tuned

- **Baseline (LR, XGBoost):** Fit trên `train.tsv` \$\\rightarrow\$ tìm ngưỡng (threshold) tối ưu F1 trên `validation.tsv` \$\\rightarrow\$ giữ nguyên ngưỡng để chấm `test.tsv`. (Riêng GCN baseline còn dùng `validation.tsv` để early stopping theo Average Precision sau warm-up 20 epoch, patience 25).  
- **Tuned (LR, XGBoost, GNN):** Chạy 5-fold CV **hoàn toàn trong `train.tsv`** (`StratifiedKFold` cho non-contextual; `StratifiedGroupKFold` nhóm theo `pair_id` cho contextual) để chọn đồng thời siêu tham số và 1 trong 19 ngưỡng cố định (`0.05` đến `0.95`, bước `0.05`). Sau đó refit trên toàn bộ `train.tsv` và áp dụng thẳng ngưỡng CV lên `test.tsv` (**không chọn lại ngưỡng trên `validation.tsv`**).

---

## 6\. Tóm tắt kết quả chính (Snapshot mới nhất)

### Nhánh Non-contextual (135.855 cặp; Test: 20.379 cặp gồm 4.663 SL / 15.716 NONSL)

| Mô hình | Bộ đặc trưng | Giai đoạn | Threshold | Accuracy | Precision | Recall | F1 Test | ROC-AUC | AP |
| :---- | :---- | :---- | ----: | ----: | ----: | ----: | ----: | ----: | ----: |
| Logistic Regression | 5 features | Baseline | 0,6066 | 0,7796 | 0,5140 | 0,6760 | 0,5840 | 0,8148 | 0,5683 |
| Logistic Regression | 5 features | Tuned | 0,3500 | 0,7978 | 0,5497 | 0,6442 | 0,5932 | 0,8179 | 0,5905 |
| XGBoost | 5 features | Baseline | 0,6343 | 0,8889 | 0,7551 | 0,7611 | 0,7581 | 0,9269 | 0,8372 |
| **XGBoost** | **5 features** | **Tuned** | **0,4000** | **0,9217** | **0,8471** | **0,8029** | **0,8244** | **0,9550** | **0,9049** |
| MLP (không đồ thị) | 5 features | Baseline | — | — | — | — | 0,6331 | 0,8579 | 0,6601 |
| GCN (STRING graph) | 4 node \+ 2 pair | Baseline (600 ep) | 0,6401 | — | — | — | 0,7843 | 0,9373 | 0,8610 |

### Nhánh Contextual (208.419 mẫu / 22 models; Test: 31.263 mẫu gồm 2.655 SL / 28.608 NONSL)

| Mô hình | Bộ đặc trưng | Giai đoạn | Threshold | Accuracy | Precision | Recall | F1 Test | ROC-AUC | AP |
| :---- | :---- | :---- | ----: | ----: | ----: | ----: | ----: | ----: | ----: |
| Logistic Regression | 5 features | Baseline | 0,1661 | 0,8755 | 0,3005 | 0,3510 | 0,3238 | 0,7059 | 0,2631 |
| Logistic Regression | 5 features | Tuned | 0,6500 | 0,8785 | 0,3075 | 0,3443 | 0,3249 | 0,7085 | 0,2611 |
| **XGBoost** | **5 features** | **Baseline** | **0,2914** | **0,9607** | **0,8306** | **0,6742** | **0,7443** | **0,9410** | **0,8018** |
| XGBoost | 5 features | Tuned | 0,2500 | 0,9531 | 0,7635 | 0,6482 | 0,7012 | 0,9333 | 0,7702 |

### Đánh giá mở rộng (Độ nhạy & Tổng quát hóa)

- **Lọc nguồn thực nghiệm (`18`, test subset 18.266 cặp):** XGBoost đạt F1 `0,7877` / ROC-AUC `0,9434` / AP `0,8550` (LR: F1 `0,4967` / AP `0,4314`).  
- **Gene cold-start (`19`, threshold 0,5):** CV2 (1 gene mới) XGBoost F1 `0,6365` / AP `0,7209`; CV3 (2 gene mới) XGBoost F1 `0,5727` / AP `0,6000` (LR: F1 `0,5918` / AP `0,5568`).  
- **Cold-context (`20`, macro trên 4/22 cell line đủ 2 lớp, threshold 0,5):** XGBoost context-only F1 `0,1099` / AP `0,2670`; strict context+pair-disjoint F1 `0,1162` / AP `0,2161`.

---

## 7\. Hạn chế chính cần lưu ý

1. **Đánh giá chính là warm-start (CV1):** Chia disjoint theo cặp nhưng gene vẫn xuất hiện giữa các tập; hiệu năng giảm mạnh khi đánh giá gene chưa từng thấy (CV2/CV3) hoặc cell line mới (cold-context).  
2. **Tập test đã được quan sát qua nhiều vòng thử nghiệm:** Các chỉ số trên test nên được hiểu là đánh giá thăm dò, chưa phải ước lượng cuối cùng trên external holdout độc lập.  
3. **Độ lệch dữ liệu contextual:** 16/22 cell line trong test chỉ có một lớp; hai dòng K-562 và JURKAT chiếm 70,3% tập test.  
4. **Trạng thái GNN:** Nhánh GCN contextual bị dừng ở khoảng epoch 95 do thời gian chạy CPU lớn và GNN tuning chưa được chạy lại trên kiến trúc/snapshot mới nhất.  
5. **Phạm vi đặc trưng:** Chưa tích hợp dữ liệu đột biến (mutation), CNV, tương đồng paralog, tương đồng GO/pathway cấp cặp hay mutual exclusivity.

---

## 8\. Tài liệu tham khảo nền

- Wang, J. et al. (2022). *Computational methods, databases and tools for synthetic lethality prediction*. Briefings in Bioinformatics. [PMC9116379](https://pmc.ncbi.nlm.nih.gov/articles/PMC9116379/)  
- *Benchmarking machine learning methods for synthetic lethality prediction in cancer* (2024). [PMC11491473](https://pmc.ncbi.nlm.nih.gov/articles/PMC11491473/)