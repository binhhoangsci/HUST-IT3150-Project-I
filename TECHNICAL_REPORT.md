# Dự đoán cặp gene Synthetic Lethality bằng học máy

> **Trạng thái dữ liệu/kết quả:** contextual dataset và thí nghiệm 5-feature đã được dựng/chạy lại sau khi bổ sung ánh xạ duy nhất `MDA468` → `MDA-MB-468`. Các bảng contextual 10-feature và GNN ở các mục lịch sử bên dưới thuộc snapshot cũ; không dùng chúng như kết quả mới nhất. Mục 8.6 ghi kết quả 5-feature hiện tại. GNN 600 epoch và tuning đầy đủ cần hoàn tất trước khi cập nhật hiệu năng GNN.

## 1. Mục tiêu

Repository giải quyết hai dạng phân loại:

- Mỗi gene là một thực thể có mã NCBI Entrez Gene ID.
- Non-contextual: mỗi mẫu là một cặp gene không thứ tự `{gene A, gene B}`.
- Contextual: mỗi mẫu là cặp gene đó trong một DepMap model cụ thể.
- Non-contextual: `1` là cặp chỉ xuất hiện trong bảng SL; `0` là cặp chỉ xuất hiện trong bảng NONSL sau chuẩn hóa. Một cặp không xuất hiện trong các bảng là chưa biết, không phải NONSL.
- Contextual: một mẫu chỉ được tạo khi có nhãn nguồn tường minh cho đúng cặp và cell line ánh xạ được duy nhất. `1` là ghi nhận SL; `0` là ghi nhận NONSL. Không có bản ghi thì không tạo mẫu; nếu cùng pair-context có cả hai nhãn thì loại khỏi tập.
- NONSL ở cả hai nhánh chỉ mô tả nhãn trong nguồn và quy tắc xử lý; không khẳng định cặp không thể SL ở mọi cell line hay điều kiện thí nghiệm.
- Đầu vào là feature số của hai gene; contextual dùng feature DepMap theo model.

Mô hình trả về điểm hoặc xác suất dự đoán của nhãn dựa trên dữ liệu huấn luyện. Kết quả không tự chứng minh quan hệ sinh học hoặc quan hệ nhân quả.

Repository hiện có hai bài toán riêng: **non-contextual** dự đoán một cặp gene nói chung (các mục 3.1–7) và **contextual** dự đoán `(gene A, gene B, DepMap model)` khi nhãn SynLethDB chỉ rõ cell line có thể ánh xạ chính xác (mục 8). Contextual không có nghĩa là nhãn chung được nhân ra cho mọi cell line.

Trong nhánh non-contextual, `BOTH_LABELS` có thể gợi ý hai nhãn đến từ bối cảnh khác nhau, nhưng không thể mặc định như vậy nếu thiếu nhãn theo từng model. Nhánh contextual chỉ phân giải theo `cell_line` khi ánh xạ được chính xác; pair-context vẫn bị loại nếu bản thân nó có cả hai nhãn.

## 2. Nguồn dữ liệu

| Bộ dữ liệu | File | Phiên bản/ghi chú | Vai trò |
|---|---|---|---|
| SynLethDB | `Data/Human.SL.detailed.tsv`, `Data/Human.non.SL.detailed.tsv` | SynLethDB 3.0; tải từ Zenodo record 22843223 | Nhãn và bằng chứng của cặp gene |
| DepMap | `Data/DepMap/CRISPRGeneEffect.csv`, `Data/DepMap/OmicsExpressionTPMLogp1HumanProteinCodingGenes.csv`, `Data/DepMap/Model.csv` | DepMap Public 26Q3 | Đặc trưng gene theo model/cell line và metadata model |
| STRING | `Data/9606.protein.links.v12.5.txt.gz`, `Data/9606.protein.aliases.v12.5.txt.gz` | STRING v12.5, người (taxon 9606) | Mạng liên kết chức năng và ánh xạ ID protein–gene |

Các file được ghi nhận là tải ngày 2026-11-04. Mô tả chi tiết các file DepMap nằm trong `Data/DepMap/README.txt`. Các file `.gz` được Python đọc trực tiếp, không cần giải nén.

### 2.1. Hai bài báo tham khảo

- [Computational methods, databases and tools for synthetic lethality prediction](https://pmc.ncbi.nlm.nih.gov/articles/PMC9116379/) là bài tổng quan các cơ sở dữ liệu, phương pháp tính toán và công cụ dự đoán SL; đây không phải một benchmark huấn luyện duy nhất.
- [Benchmarking machine learning methods for synthetic lethality prediction in cancer](https://pmc.ncbi.nlm.nih.gov/articles/PMC11491473/) đánh giá 12 phương pháp: ba matrix factorization (SL2MF, CMFW, GRSMF) và chín deep learning (DDGCN, GCATSL, SLMGAE, MGE4SL, PTGNN, KG4SL, PiLSL, NSF4SL, SLGNN)—không phải các classifier phổ thông như Logistic Regression hay Random Forest.

Bài benchmark chính dự đoán quan hệ SL ở cấp cặp gene nói chung (noncontextual), đồng thời thử CV1/CV2/CV3 để đo mức tổng quát hóa từ cặp gene đã gặp đến gene chưa gặp. CV2/CV3 là cách chia theo gene, không đồng nghĩa với contextual prediction. Bài có thêm một thí nghiệm riêng về **context-specific** SL: so sánh ELISL, MVGCN-iSL và năm mô hình benchmark tốt (SLMGAE, NSF4SL, KG4SL, PTGNN, GCATSL) trên bốn cell line 293T, Jurkat, OVCAR8 và HeLa.

## 3. Quy trình xử lý

Chạy các script từ thư mục gốc của dự án, theo thứ tự:

```powershell
python .\01_preprocess_labels.py
python .\02_preprocess_depmap.py
python .\03_analyze_gene_universe.py
python .\04_build_pair_dataset.py
python .\05_add_string_pair_features.py
```

`03_analyze_gene_universe.py` gọi g:Profiler qua Internet; nếu không cần chạy lại enrichment thì có thể dùng tùy chọn `--skip-enrichment`.

### Bản đồ tiền xử lý: từ file nguồn đến bảng mô hình

Hãy hình dung dữ liệu ban đầu là nhiều bảng có định dạng khác nhau. Mục tiêu của tiền xử lý là chuẩn hóa khóa, xác định nhãn, tra các phép đo số phù hợp, rồi tạo một bảng mà mỗi hàng là một mẫu và mỗi cột đầu vào là một số.

| Script | Đọc và thực hiện | Vì sao cần bước này? | Kết quả chính |
|---|---|---|---|
| `01_preprocess_labels.py` | Đọc hai file SynLethDB; bỏ hàng thiếu ID/self-pair; sắp xếp hai ID để A–B và B–A thành cùng cặp; tổng hợp nguồn và nhãn; tách cặp một nhãn khỏi cặp có cả hai nhãn. | Tạo khóa cặp nhất quán và một đáp án duy nhất cho supervised learning. | `Data/processed_labels/pair_summary_all.tsv`, `pair_baseline_no_conflicts.tsv`, `pairs_with_both_labels.tsv`. |
| `02_preprocess_depmap.py` | Đọc CRISPR, expression và `Model.csv`; lấy Entrez ID từ header; chỉ giữ hàng expression mặc định; lấy giao các ModelID; chọn gene có nhãn ở `pair_summary_all.tsv` và có cột trong cả hai ma trận; giữ missing dưới dạng ô trống; đồng thời tạo `candidate_gene_universe.tsv`. | Đảm bảo ba nguồn có thể nối bằng ID ổn định, giữ cả gene chỉ có trong cặp BOTH_LABELS cho contextual, và tạo đầu vào tái lập cho bước 03. | Các ma trận và metadata đã lọc trong `Data/processed_depmap/`, `gene_coverage.tsv` và `Data/gene_universe_analysis/candidate_gene_universe.tsv`. |
| `03_analyze_gene_universe.py` | Thống kê trạng thái nhãn/partner; chạy GO/pathway enrichment và phân tích degree STRING; có tùy chọn bỏ enrichment trực tuyến. | Trả lời câu hỏi phân tích dữ liệu trước modeling; đây là bước phân tích, không tạo feature huấn luyện. | `Data/sl_analysis/`. |
| `04_build_pair_dataset.py` | Với non-contextual, lấy median CRISPR/expression cho từng gene qua các model có số đo; tạo bốn phép tóm tắt cho mỗi loại; bỏ cặp thiếu feature; chia train/validation/test phân tầng theo nhãn. | Biến dữ liệu gene-level thành một vector cố định cho mỗi cặp, không phụ thuộc thứ tự A/B. | `Data/model_dataset/` và các split cặp chưa có STRING. |
| `05_add_string_pair_features.py` | Ánh xạ protein STRING sang Entrez; gộp điểm cao nhất về gene-pair; thêm score chuẩn hóa và cờ cạnh; giữ nguyên split. | Thêm thông tin liên kết cho cặp và hoàn tất đầu vào của non-contextual mà không chia tập lại. | `Data/model_dataset_final/`: 8 feature DepMap + 2 STRING; 135.855 cặp. |
| `11_build_contextual_pair_dataset.py` | Với contextual, ánh xạ tên cell line sang ModelID duy nhất; tạo nhãn theo `(pair, ModelID)`; tra CRISPR/expression đúng model; bỏ conflict/missing; chia nhóm theo pair. | Giữ lại context thay vì gộp các model thành median, đồng thời tránh gán nhãn của một model sang model khác. | `Data/contextual_model_dataset/`: snapshot mới nhất có 208.419 pair-context rows thuộc 22 model. |
| `16_run_gnn_models.py` | Dựng weighted GCN trên STRING; tạo node features cho hai bài toán; huấn luyện baseline. | Đánh giá baseline GNN trên cùng split non-contextual/contextual, không đưa nhãn đích vào graph. | `Data/model_results/gnn/{noncontextual,contextual}/baseline/`. |
| `17_tune_gnn_models.py` | Tuning hidden dimension, dropout, learning rate và threshold bằng 5-fold CV; refit cấu hình được chọn. | Tìm cấu hình GNN trên train; contextual giữ nguyên toàn bộ pair_id trong cùng một fold. | `Data/model_results/gnn/{noncontextual,contextual}/tuned/`. |

Scripts `06`–`10` huấn luyện/evaluate/tune non-contextual; scripts `12`–`14` làm các công việc tương tự cho contextual. Scripts `16`–`17` chạy baseline/tuning GNN cho cả hai nhánh. Chúng không phải bước làm sạch file nguồn mà là bước modeling và đánh giá.

### 3.1. Chuẩn hóa nhãn SynLethDB

`01_preprocess_labels.py` đọc hai bảng gốc, loại dòng thiếu ID hoặc self-pair, chuẩn hóa mỗi cặp bằng cách sắp xếp hai Entrez ID để A–B và B–A được tính là cùng cặp, rồi tổng hợp bằng chứng.

Đầu ra nằm trong `Data/processed_labels`:

- `pair_summary_all.tsv`: tất cả cặp duy nhất và trạng thái nhãn.
- `pair_baseline_no_conflicts.tsv`: cặp chỉ có một nhãn; đây là đầu vào cho bài toán phân loại baseline.
- `pairs_with_both_labels.tsv`: cặp xuất hiện trong cả bảng SL và NONSL.

Kết quả: 37.943 dòng SL, 112.246 dòng NONSL; 143.905 cặp duy nhất sau chuẩn hóa; trong đó 31.659 `SL_ONLY`, 106.369 `NONSL_ONLY`, và 5.877 `BOTH_LABELS`. Các cặp `BOTH_LABELS` bị loại khỏi baseline vì mô hình cấp cặp gene chỉ nhận một nhãn duy nhất. Điều này không chứng minh dữ liệu sai: bằng chứng có thể đến từ nghiên cứu hoặc bối cảnh khác nhau.

**Cách hiểu bắt buộc về `NONSL`:** trong non-contextual, nhãn 0 được gán cho cặp có trong bảng NONSL nhưng không có nhãn SL sau chuẩn hóa. Cặp không xuất hiện trong bảng nhãn nào là chưa biết, không phải NONSL. Trong contextual, nhãn 0 chỉ được gán khi nguồn ghi NONSL tường minh cho đúng cặp và cell line được ánh xạ duy nhất tới DepMap model; thiếu bản ghi thì không tạo mẫu, còn pair-context có cả SL lẫn NONSL thì bị loại. Ở cả hai nhánh, nhãn NONSL không chứng minh cặp không thể SL trong cell line hoặc điều kiện khác.

Script hiện giữ nhãn theo sự hiện diện trong hai bảng và **không lọc theo loại bằng chứng**. `rel_source` của các cặp `SL_ONLY` có thể chứa nguồn thực nghiệm, cơ sở dữ liệu tổng hợp, dự đoán tính toán hoặc text mining; một cặp có thể có nhiều nguồn. Trong 31.659 cặp `SL_ONLY`, 9.232 cặp có nguồn `Computational Prediction` và 5.211 có nguồn `Text Mining` (các nhóm có thể chồng lấp). Vì thế tập nhãn hiện tại là tập tổng hợp rộng, không phải tập chuẩn chỉ gồm bằng chứng thực nghiệm. Nếu cần đánh giá tuyên bố thực nghiệm nghiêm ngặt, hãy tạo thêm một benchmark lọc nguồn bằng chứng, ghi rõ tiêu chí và so sánh kết quả; không nên tự ý diễn giải nhãn hiện tại thành xác nhận thực nghiệm.

### 3.2. Lọc và kiểm tra DepMap

`02_preprocess_depmap.py`:

1. Tách Entrez Gene ID khỏi tên cột dạng `SYMBOL (ID)`.
2. Chọn hàng expression có `IsDefaultEntryForModel = Yes`.
3. Ghép expression, CRISPR và `Model.csv` bằng `ModelID`.
4. Giữ các gene xuất hiện trong baseline và có cả hai loại đặc trưng DepMap.

Đầu ra trong `Data/processed_depmap` gồm hai ma trận đã lọc, `model_metadata_common.tsv`, `gene_coverage.tsv` và `preprocessing_summary.txt`. Lần chạy mới nhất giữ 1.292 model và 11.828 gene vừa có nhãn SynLethDB vừa có CRISPR và expression; 317 gene trong danh sách có nhãn thiếu ít nhất một loại đặc trưng. Ma trận CRISPR có 256.027 ô thiếu; expression có 0 ô thiếu trong các model được giữ. Con số 18.365 ở bước phân tích 3.3 là tập gene có cả hai loại dữ liệu DepMap trước khi yêu cầu gene phải có nhãn SynLethDB; vì vậy hai số đếm có phạm vi khác nhau.

### 3.3. Phân tích thống kê và mạng

`03_analyze_gene_universe.py` tạo thống kê phân bố cặp, số partner theo gene, GO/pathway enrichment và một kiểm tra liên hệ giữa degree STRING với nhãn cặp. Đầu ra nằm trong `Data/sl_analysis`.

Đây là phạm vi phân tích rộng 18.365 gene có feature DepMap, không phải 11.828 gene có nhãn và feature dùng để huấn luyện. Trong phạm vi phân tích rộng, có 168.627.430 cặp gene không thứ tự có thể có; 141.649 có ít nhất một trạng thái nhãn SynLethDB, còn 168.485.781 cặp chưa có nhãn quan sát được. “Chưa có nhãn” không có nghĩa NONSL.

Kết quả hiện tại trả lời sơ bộ các câu hỏi nghiên cứu:

- **Phân bố SL:** trong 18.365 gene ứng viên có 31.082 cặp `SL_ONLY`, 104.773 `NONSL_ONLY`, 5.794 `BOTH_LABELS` và 168.485.781 cặp chưa được gán nhãn trong SynLethDB. Trong 9.690 gene là đầu mút của các cặp SL_ONLY, số partner có trung vị 1, trung bình 3,385, phân vị 90 là 6 và lớn nhất là 2.384.
- **Gene có nhiều partner:** KRAS đứng đầu với 2.384 partner SL_ONLY trong phạm vi ứng viên; tiếp theo là NAE1 (1.449), HRAS (1.397), NRAS (1.392) và PTEN (743). Đây là số partner ghi nhận trong nguồn sau lọc theo phạm vi ứng viên, không phải số đích điều trị đã được xác nhận.
- **GO/pathway làm giàu:** các nhóm nổi bật gồm quá trình chuyển hóa (GO:BP), gắn protein (GO:MF), khoang trong nhân (GO:CC), chuyển hóa RNA và chu kỳ tế bào (Reactome), cùng các pathway ung thư và chu kỳ tế bào (KEGG). Ví dụ, primary metabolic process có FDR $p=7{,}29\times10^{-151}$; Cell Cycle của Reactome có FDR $p=1{,}32\times10^{-54}$. Danh sách đầy đủ và overlap nằm trong `go_pathway_enrichment.tsv`. Đây là các nhóm rộng, chồng lấp nhiều; không nên hiểu là các nguyên nhân đã được chứng minh.
- **Độ trung tâm STRING:** mạng dùng ngưỡng `combined_score >= 700`, có 262.387 cạnh gene-level trong universe. Bậc trung bình hai đầu mút của cặp SL_ONLY là 84,73, NONSL_ONLY là 85,88; phép Mann–Whitney ngây thơ cho $p\approx6{,}48\times10^{-79}$ nhưng kiểm định hoán vị nhãn node (9.999 lần) cho $p=0{,}7086$, effect size rank-biserial $=-0{,}070$. Sau khi tính đến việc một gene lặp lại ở nhiều cặp, chưa thấy bằng chứng rằng degree có liên hệ đáng kể với nhãn trong kiểm định này. Đây là kết quả thăm dò, không phải kết luận nhân quả; phép hoán vị vẫn dựa trên giả định nhãn có thể hoán đổi giữa các gene.

GO/pathway enrichment là phân tích mô tả danh sách gene; nó không phải feature của mô hình hiện tại và không chứng minh pathway gây ra SL. Tập query là gene xuất hiện ở đầu mút các cặp `SL_ONLY`; background là 18.365 gene ứng viên. Phép kiểm tra centrality sử dụng mạng STRING độc lập, nhưng vẫn có thể chịu ảnh hưởng của sai lệch trong mức độ nghiên cứu các gene.

### 3.4. Tổng hợp đặc trưng DepMap theo gene

`04_build_pair_dataset.py` tính riêng cho mỗi gene:

- Trung vị CRISPR gene effect trên các model có giá trị.
- Trung vị expression đã log-transform trên các model.
- Số model quan sát được và tỷ lệ thiếu CRISPR, lưu để kiểm tra.

Ô CRISPR thiếu được bỏ qua khi tính trung vị; không thay bằng 0. Không gene nào trong 11.828 gene bị thiếu CRISPR ở tất cả model. Gene có tỷ lệ thiếu cao nhất thiếu khoảng 82,9% model, nên độ tin cậy của median gene đó thấp hơn; tỷ lệ thiếu được lưu trong `gene_level_depmap_summary.tsv`. Đây là chiến lược tổng hợp cho bài toán cấp cặp gene, không phải điền giá trị CRISPR cho từng model.

Từ hai giá trị gene-level của cặp A–B, script tạo tám feature đối xứng:

- `crispr_min`, `crispr_max`, `crispr_mean`, `crispr_abs_diff`.
- `expression_min`, `expression_max`, `expression_mean`, `expression_abs_diff`.

Các feature lần lượt là min, max, trung bình và độ chênh tuyệt đối của hai gene. Chúng **được tính ra từ dữ liệu gene-level**, chứ không phải những phép đo độc lập được thu thập trực tiếp. Tuy nhiên, sau khi tính, mỗi giá trị được đưa thành một cột số trong vector đầu vào; theo cách dùng của học máy, mỗi cột như vậy là một **feature dẫn xuất**. Chúng tóm tắt cặp theo cách không phụ thuộc thứ tự A/B: hoán đổi hai gene không đổi các giá trị.

Lưu ý, nếu đặt $u=\min(A,B)$ và $v=\max(A,B)$, thì `mean` bằng $(u+v)/2$, còn `abs_diff` bằng $v-u$. Vì vậy min, max, mean, chênh lệch không mang bốn mảnh thông tin độc lập; mean và chênh lệch có thể tính lại từ min/max. Chúng được giữ để biểu diễn trực tiếp các cách tóm tắt dễ diễn giải, nhưng có quan hệ đại số và tương quan. Đây là một lựa chọn thiết kế feature, không phải yêu cầu bắt buộc.

Hai feature STRING hiện tại cũng có quan hệ xác định: trong các tập đã tạo, `string_has_recorded_edge` bằng 1 đúng khi `string_score > 0`. Vì vậy cờ này không thêm thông tin mới nếu đã có điểm score; giữ cả hai vẫn có thể làm thay đổi regularization của Logistic Regression, dù không tăng thông tin quan sát.

Đã chạy so sánh ablation bằng cách fit từng bộ feature trên train và đo trên validation, giữ nguyên cấu hình Logistic Regression, đồng thời chọn ngưỡng tối đa F1 riêng trên validation cho từng bộ. Chạy lại bằng:

```powershell
python .\07_compare_feature_sets.py
```

Script không đọc test. Kết quả hiện tại:

| Bộ feature | Số chiều | F1 validation tại ngưỡng tối đa F1 |
|---|---:|---:|
| Đầy đủ | 10 | **0,5947** |
| Gọn: min/max DepMap + STRING score và cờ | 6 | 0,5945 |
| Gọn đề xuất: min/max DepMap + STRING score | 5 | 0,5914 |
| DepMap đầy đủ, không STRING | 8 | 0,5867 |
| DepMap chỉ min/max | 4 | 0,5867 |
| Chỉ STRING score và cờ | 2 | 0,3758 |

Theo F1 validation trong ablation ban đầu, bộ 10 feature đạt 0,5947 và bộ 5 feature đạt 0,5914. Đây là **phân tích thăm dò trên một validation set**, cùng cấu hình baseline LR nhưng chọn threshold riêng trên validation; không dùng test và không tuning siêu tham số. Sau đó đã chạy thêm baseline và tuning đầy đủ với 5 feature trên cả non-contextual lẫn contextual; kết quả nằm ở mục 8.5. Cờ STRING có thể bỏ do trùng thông tin với score; các mean/chênh lệch có thể bỏ khi đã giữ min/max. Chưa kết luận bộ nào tối ưu: kết quả test của bộ 5 đã được xem và test cũng đã được dùng trong các báo cáo trước đó.

Bảng chi tiết và các ngưỡng tương ứng được ghi tại `Data/model_results/feature_ablation/validation_feature_ablation.tsv`.

Script tạo và lưu phân chia cặp train/validation/test với tỷ lệ xấp xỉ 70/15/15, phân tầng theo nhãn, random seed 42. Hai gene trong cặp phải có đủ cả hai loại feature; do đó 2.173/138.028 cặp baseline bị loại, còn 135.855 cặp. Ở lần tái lập pipeline mới nhất, `02_preprocess_depmap.py` giữ 11.828 gene có nhãn và đủ hai ma trận (thay vì chỉ lấy gene trong nhãn baseline); các cặp non-contextual được giữ và split vẫn là 135.855 như trước.

Đây là chia ngẫu nhiên theo cặp (warm-start): một cặp không lặp giữa các tập, nhưng một gene có thể xuất hiện ở nhiều tập. Phép chia đánh giá dự đoán cặp mới giữa các gene đã thấy, không phải dự đoán cho gene hoàn toàn mới. Các cặp `BOTH_LABELS` không nằm trong ba tập.

#### Kiểm tra tách tập và kiểm soát rò rỉ dữ liệu

Mỗi mẫu non-contextual là **một cặp gene không thứ tự**, nhãn SL/NONSL và 10 feature số của chính cặp đó. Vì vậy “10 feature” nghĩa là 10 cột đầu vào cho mỗi mẫu, không phải 10 cặp gene. Contextual cũng dùng một mẫu cho mỗi cặp gene trong một DepMap model; vector đầu vào của mẫu đó có 10 feature (hoặc 5 trong thí nghiệm rút gọn). `pair_id`, gene ID/tên, `label` và `label_status` là cột định danh/đáp án; script huấn luyện loại chúng khỏi ma trận đầu vào, chỉ đưa các cột feature vào mô hình.

Đã kiểm tra các tập hiện tại:

| Tập | Số cặp | Gene duy nhất |
|---|---:|---:|
| Train | 95.098 | 10.462 |
| Validation | 20.378 | 5.044 |
| Test | 20.379 | 4.986 |

Không có cặp gene trùng giữa các tập: giao nhau theo cặp là 0 cho cả train–validation, train–test và validation–test. Gene có giao nhau: 4.349 gene giữa train–validation, 4.296 giữa train–test và 2.861 giữa validation–test. Đây là **warm-start có chủ đích**, không phải gene-disjoint split.

Trong mục tiêu warm-start, việc cùng một gene xuất hiện trong nhiều cặp là bình thường và **không tự động có nghĩa nhãn của test bị đưa vào train**. Các mẫu có chung gene có thể tương quan, nên không được coi mọi cặp là các quan sát hoàn toàn độc lập; kết quả chỉ trả lời khả năng dự đoán cặp mới giữa các gene đã thấy. Không dùng kết quả này để tuyên bố mô hình tổng quát hóa cho gene chưa từng thấy.

Các hàng rào chống rò rỉ nhãn trong quy trình mô hình:

- Chia sau khi chuẩn hóa cặp không thứ tự và loại `BOTH_LABELS`; mỗi cặp duy nhất chỉ thuộc một tập.
- Không đưa label, ID hay tên gene vào feature matrix.
- Logistic Regression fit scaler và mô hình chỉ trên train; XGBoost tính `scale_pos_weight` chỉ từ nhãn train.
- **Baseline chọn ngưỡng (threshold):**
  1. Huấn luyện mô hình trên `train.tsv`: mô hình học các hệ số/quy tắc từ feature và nhãn SL/NONSL đã biết. Đây là nghĩa của “fit”.
  2. Dùng mô hình vừa huấn luyện để dự đoán xác suất SL cho từng mẫu trong `validation.tsv`.
  3. Thử các ngưỡng ứng viên từ đường precision--recall. Với ngưỡng \(t\), dự đoán SL nếu xác suất \(\ge t\), nếu không thì dự đoán NONSL. Tính `precision`, `recall` và `F1 = 2 * precision * recall / (precision + recall)` trên validation; chọn ngưỡng có F1 cao nhất.
  4. Giữ nguyên mô hình và ngưỡng đã chọn, rồi chấm `test.tsv` một lần. Không chỉnh ngưỡng theo kết quả test.

  Ví dụ minh họa: mẫu có xác suất SL 0,72 sẽ được dự đoán là SL nếu ngưỡng là 0,60, nhưng là NONSL nếu ngưỡng là 0,80. Ngưỡng thấp thường tăng số dự đoán SL (có thể tăng recall lẫn false positive); ngưỡng cao thường giảm số dự đoán SL (có thể tăng precision nhưng bỏ sót thêm SL).
- Với GNN baseline, ngoài chọn ngưỡng theo F1 validation, validation còn theo dõi Average Precision để chọn epoch dừng sớm. Các baseline LR/XGBoost không có bước dừng sớm này.
- Cấu hình trong các script baseline được ấn định trước, không phải kết quả tuning. Tìm kiếm siêu tham số được chạy riêng bằng `09_tune_hyperparameters.py`, chỉ trên train.

Quy tắc trên là cho baseline. Tuning dùng 5-fold CV bên trong `train.tsv`: chọn siêu tham số và threshold theo F1 trung bình trên các fold. Tuning LR/XGBoost/GNN dùng lưới 19 threshold cố định từ 0,05 đến 0,95; baseline thì lấy cutoff ứng viên từ xác suất dự đoán trên validation.

Test đã được dùng để báo cáo kết quả baseline Logistic Regression và XGBoost; validation cũng đã được dùng chọn threshold và khảo sát feature. Vì vậy, lần tuning mới chỉ dùng CV trên train, không dùng validation/test để chọn cấu hình. Test hiện tại không còn là holdout hoàn toàn chưa xem.

### 3.5. Ánh xạ STRING và tạo bộ dữ liệu cuối

`05_add_string_pair_features.py` đọc trực tiếp hai file `.gz`:

1. Lấy ánh xạ từ `protein.aliases` với nguồn `Ensembl_HGNC_entrez_id`, để nối protein STRING sang Entrez Gene ID.
2. Đọc các liên kết protein và điểm `combined_score` từ `protein.links`.
3. Nếu nhiều protein ánh xạ thành cùng cặp gene, giữ điểm cao nhất.
4. Chuẩn hóa điểm bằng cách chia `combined_score` cho 1000, đưa vào khoảng 0–1.
5. Thêm `string_has_recorded_edge`: 1 nếu có liên kết ghi trong file STRING, 0 nếu không có.
6. Giữ nguyên các phân chia đã tạo ở bước 3.4; không chia lại.

Nếu không có liên kết STRING trong file, feature được ghi là `string_score = 0` và `string_has_recorded_edge = 0`. Điều này chỉ có nghĩa file STRING đang dùng không ghi nhận cạnh đó, không chứng minh hai gene không liên quan. STRING `combined_score` là mức độ liên kết chức năng tổng hợp, không nhất thiết là tương tác vật lý trực tiếp.

Đầu ra cuối cùng nằm trong `Data/model_dataset_final`: `train.tsv`, `validation.tsv`, `test.tsv`, `split_summary.tsv`, `string_gene_mapping_audit.tsv`, `string_preprocessing_metadata.json` và `dataset_report.txt`. Mỗi mẫu có 8 feature DepMap và 2 feature STRING. Lần tái lập mới nhất có 11.828 gene ứng viên, trong đó 11.772 có ít nhất một ánh xạ protein STRING không mơ hồ; gene không có ánh xạ vẫn được giữ lại với STRING score 0 khi cặp không có cạnh ghi nhận.

| Tập cuối | Số mẫu | SL_ONLY | NONSL_ONLY | BOTH_LABELS | Cặp có cạnh STRING |
|---|---:|---:|---:|---:|---:|
| Train | 95.098 | 21.757 | 73.341 | 0 | 26.906 |
| Validation | 20.378 | 4.662 | 15.716 | 0 | 5.756 |
| Test | 20.379 | 4.663 | 15.716 | 0 | 5.681 |

`BOTH_LABELS = 0` trong cả ba tập vì các cặp có nhãn mâu thuẫn đã được loại trước khi chia; chúng không bị phân bổ vào train, validation hay test.

**Tiền xử lý feature đã hoàn tất cho baseline này.** Scaling không được ghi cố định vào dữ liệu; `StandardScaler` nằm trong pipeline Logistic Regression và được fit riêng trên dữ liệu fit. Baseline Logistic Regression giữ nguyên cấu hình ban đầu; tuning được chạy riêng trên train bằng script 09.

#### Vì sao baseline non-contextual không dùng toàn bộ mặc định thư viện?

Đây là lựa chọn thiết kế của lần chạy ban đầu, không phải yêu cầu của thuật toán:

- Logistic Regression được khai báo rõ `C=1`, `class_weight=balanced`, `solver=lbfgs`, `max_iter=5000`. `balanced` được chọn để tăng trọng số loss cho lớp SL ít mẫu; `max_iter` cao là giới hạn cho phép optimizer có đủ vòng hội tụ (lần fit ghi nhận dừng sau 12 vòng). Các thiết lập này tạo baseline tham chiếu đã định trước; không có tuning để chứng minh chúng tối ưu.
- XGBoost được khai báo rõ 300 cây, depth 4, learning rate 0,05, lấy mẫu hàng/cột 0,8 và regularization đã nêu trong script. `scale_pos_weight` được tính từ tỷ lệ NONSL/SL ở train để bù mất cân bằng. Những giá trị cấu hình cây là baseline thủ công/định trước, không phải mặc định XGBoost và cũng không được khẳng định là tối ưu.
- Contextual baseline được tạo theo yêu cầu dùng cấu hình mặc định làm điểm xuất phát. LR dùng mặc định estimator (kèm `StandardScaler` và seed); XGBoost dùng mặc định estimator, nhưng cố định objective, evaluation metric, thiết bị CPU, cách dựng histogram, số luồng và seed để chạy nhất quán. Vì không đặt `class_weight` hoặc `scale_pos_weight`, contextual baseline không bù lớp mất cân bằng ở bước fit.

Do đó, hai bộ baseline **không phải phép so sánh công bằng về “mặc định so với mặc định”**. Chúng là các mốc tham chiếu theo hai thiết lập khác nhau. Không nên quy chênh lệch điểm số cho riêng contextual/non-contextual hoặc kết luận thiết lập baseline nào tốt hơn. Tuning là thí nghiệm riêng trên train/CV; ngay cả vậy, kết quả còn phụ thuộc tập mẫu, cách chia và chất lượng nhãn.

### 3.6. Baseline Logistic Regression

Chạy từ thư mục gốc:

```powershell
python .\06_train_logistic_regression.py
```

#### Mục tiêu và biến đổi đầu vào

Mỗi cặp gene được biểu diễn bằng $x\in\mathbb{R}^{10}$, theo đúng thứ tự feature trong các file dữ liệu. Trước khi fit, `StandardScaler` biến đổi từng feature:

$$
z_j = \frac{x_j-\mu_j}{s_j},
$$

trong đó $\mu_j$ là trung bình và $s_j$ là độ lệch chuẩn tính **chỉ trên train**. Logistic Regression sau đó tính:

$$
q = b + \sum_{j=1}^{10} w_j z_j,\qquad
p(\mathrm{SL}\mid x)=\frac{1}{1+\exp(-q)}.
$$

Hàm mất mát Logistic Regression trong pipeline là binary cross-entropy có trọng số lớp cộng với regularization L2:

$$
\mathcal{L}_{\mathrm{LR}}(\mathbf{w},b)
=\sum_{i=1}^{n} a_{y_i}\left[-y_i\log(p_i)-(1-y_i)\log(1-p_i)\right]
+\frac{1}{2C}\lVert\mathbf{w}\rVert_2^2,\qquad
p_i=\sigma(\mathbf{w}^{\mathsf T}\mathbf{z}_i+b).
$$

Ở đây $a_{y_i}=1$ khi `class_weight=None`; với `class_weight=balanced`, $a_k=n/(K n_k)$, trong đó $n_k$ là số mẫu lớp $k$ trong phần fit và $K=2$. Cách `balanced` không thêm/bớt mẫu mà tăng trọng số loss của lớp ít mẫu (và giảm tương đối trọng số lớp nhiều mẫu). Trong công thức dùng tổng loss này, hệ số regularization $\lambda$ theo quy ước $\lambda\lVert\mathbf{w}\rVert_2^2/2$ bằng $1/C$: vì vậy **`C` nhỏ tương ứng regularization mạnh**, còn `C` lớn tương ứng regularization yếu. Intercept $b$ không bị phạt L2. $w$ và $b$ là **tham số học được**; scaler và Logistic Regression được đặt chung trong pipeline để tránh học thống kê chuẩn hóa từ validation/test. Threshold không nằm trong hàm mất mát; nó chỉ đổi xác suất thành nhãn sau khi fit.

#### Cấu hình Logistic Regression và cách chọn

| Tham số/cấu hình | Giá trị chạy hiện tại | Ý nghĩa và cách quyết định |
|---|---:|---|
| `C` | 1,0 | Nghịch đảo độ mạnh regularization; dùng giá trị baseline, chưa được chọn bằng tìm kiếm siêu tham số. |
| Regularization | L2 (`l1_ratio=0`) | Co nhỏ hệ số để hạn chế mô hình quá khớp; cố định cho baseline. |
| `class_weight` | `balanced` | Tăng trọng số lớp ít mẫu dựa trên tần suất trong train; với train hiện tại, trọng số lớp 0 là 0,6483 và lớp 1 là 2,1855. Đây là trọng số loss, không thay đổi số mẫu. |
| `solver` | `lbfgs` (L-BFGS) | Bộ tối ưu quasi-Newton giới hạn bộ nhớ; dùng gradient và xấp xỉ thông tin độ cong để tìm nghiệm. Không phải vanilla gradient descent hay SGD. |
| `fit_intercept` | `True` | Học intercept $b$. |
| `max_iter` | 5000 | Giới hạn vòng lặp tối ưu; đặt cao để thuật toán có đủ lượt hội tụ. |
| `tol` | $10^{-4}$ | Dung sai điều kiện dừng tối ưu. |
| `random_state` | 42 | Được truyền vào Logistic Regression; với solver `lbfgs`, tham số này không điều khiển kết quả tối ưu (scikit-learn dùng nó cho các solver có tính ngẫu nhiên như `sag`, `saga`, `liblinear`). |
| Phiên bản thư viện | scikit-learn 1.9.1 | Phiên bản dùng để fit và lưu mô hình. |

Solver `lbfgs` là quasi-Newton, không phải SGD/Adam; nó không nhận `learning_rate`. Lần fit dừng sau 12 vòng (giới hạn `max_iter=5000`). Đây là baseline chưa tuning; ngưỡng F1 được chọn trên validation.

#### Phạm vi của random seed trong dự án

Random seed không phải một thiết lập toàn cục tự động áp dụng cho mọi script. Nó chỉ tái lập một phép tính ngẫu nhiên khi được truyền vào đúng hàm hoặc bộ sinh số ngẫu nhiên:

| Công việc | Seed hiện dùng | Tác dụng |
|---|---:|---|
| Chia train/validation/test trong `04_build_pair_dataset.py` | 42 | Đặt `random_state=42` cho hai lần chia phân tầng; giúp tạo lại cùng phép chia. |
| Hoán vị nhãn gene để kiểm tra centrality trong `03_analyze_gene_universe.py` | 20261109 | Khởi tạo `numpy.random.default_rng`; giúp tái lập các lần hoán vị trong phép kiểm định. |
| Logistic Regression trong `06_train_logistic_regression.py` | 42 | Được khai báo, nhưng không ảnh hưởng solver `lbfgs`; không có ngẫu nhiên trong lần fit này cần seed. |
| Các bước tiền xử lý khác | Không có seed riêng | Các thao tác chuẩn hóa ID, tổng hợp và ánh xạ hiện là xác định; cùng đầu vào tạo cùng kết quả. |

Do đó, dự án hiện **không dùng một seed chung cho toàn bộ pipeline**. Cần ghi seed cạnh từng phép toán ngẫu nhiên; đổi seed chia tập không tự động đổi seed hoán vị, và ngược lại.

Hệ số đã học, intercept, scaler và số vòng lặp được lưu trong `Data/model_results/logistic_regression/model_parameters.json`; không lặp lại các hệ số chi tiết ở đây.

#### Đánh giá và đầu ra

Mô hình được fit trên train; validation được dùng chọn ngưỡng; test chỉ được mở để đánh giá sau khi đã fit và chọn ngưỡng. Kết quả dưới đây vì thế là đánh giá test cho **cấu hình baseline cố định**, chưa phải kết quả sau tuning siêu tham số.

Để trình bày, tập trung vào **accuracy, precision, recall, F1 và confusion matrix**. Không nên chỉ báo cáo accuracy vì lớp SL/NONSL mất cân bằng; cần đọc cùng precision, recall, F1 và confusion matrix.

**Chỉ số chính để trình bày:**

| Tập/đánh giá | Ngưỡng | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Validation | 0,6067 | 0,7875 | 0,5275 | 0,6815 | 0,5947 |
| Test | 0,6067 | 0,7846 | 0,5230 | 0,6682 | 0,5868 |

**Balanced accuracy (chỉ số bổ sung):**

| Tập/đánh giá | Balanced accuracy |
|---|---:|
| Validation | 0,7502 |
| Test | 0,7437 |

Balanced accuracy là trung bình recall của hai lớp, giúp hạn chế việc lớp đông chi phối accuracy. Precision, recall và F1 ở bảng chính được tính tại ngưỡng 0,6067.

Trên test, mô hình nhận đúng 3.116 cặp SL, bỏ sót 1.547 cặp SL và dự đoán nhầm 2.842 cặp NONSL thành SL. Các con số này là baseline ban đầu, không đủ để kết luận mô hình tốt nếu chưa so sánh cấu hình và kiểm tra sai số.

Thư mục `Data/model_results/logistic_regression` chứa `metrics.json`, `model_parameters.json`, `feature_coefficients.tsv`, `test_predictions.tsv` và `model.joblib` của baseline. Kết quả tuning riêng nằm trong `Data/model_results/hyperparameter_tuning`.

Đây là baseline warm-start ở cấp cặp gene. Kết quả không đại diện cho dự đoán trên gene hoàn toàn mới; nhãn cũng là nhãn SynLethDB tổng hợp nhiều loại bằng chứng như mô tả ở mục 3.1.

## 4. Từ điển thuật ngữ Anh–Việt

| Thuật ngữ | Giải nghĩa |
|---|---|
| SL / NONSL | Nhãn theo bảng nguồn và quy tắc xử lý; không có nhãn là chưa biết, còn NONSL không khẳng định cặp không thể SL ở mọi bối cảnh. |
| SL_ONLY / NONSL_ONLY / BOTH_LABELS | Cặp chỉ có nhãn SL, chỉ có nhãn NONSL, hoặc xuất hiện trong cả hai bảng; BOTH_LABELS bị loại khỏi baseline. |
| Gene | Đơn vị sinh học được nhận diện chủ yếu bằng mã Entrez Gene ID. |
| Gene pair | Cặp gene không thứ tự `{A, B}`; mỗi mẫu trong mô hình hiện tại là một cặp. |
| Partner | Gene khác được ghép thành cặp SL với gene đang xét. |
| Baseline | Thiết lập tham chiếu ban đầu để so sánh các phương pháp nâng cao. |
| SynLethDB | Nguồn nhãn và bằng chứng về các quan hệ SL. |
| DepMap | Dữ liệu đặc tính và mức phụ thuộc gene của các mô hình tế bào ung thư. |
| Model / cell line | Model là mô hình tế bào DepMap; cell line là dòng tế bào nuôi cấy, không đại diện hoàn toàn cho mọi khối u bệnh nhân. |
| ModelID | Mã nối cùng một model giữa các bảng DepMap. |
| Entrez Gene ID | Mã định danh gene của NCBI, dùng để ghép dữ liệu giữa các nguồn. |
| Protein | Phân tử được tạo từ gene; STRING ghi nhận liên kết giữa protein. |
| CRISPR / knockout | CRISPR là kỹ thuật perturb gene; knockout làm mất hoặc giảm chức năng gene để đo phản ứng tế bào. |
| CRISPR gene effect | Điểm Chronos ước lượng ảnh hưởng của knockout gene lên tăng trưởng/sống còn của model; thường điểm âm hơn gợi ý phụ thuộc mạnh hơn. Không phải nhãn hay xác suất SL của cặp. |
| Gene expression | Mức RNA được phiên mã trong model; không đo trực tiếp lượng/hoạt tính protein hay tính thiết yếu của gene. File TPM Logp1 đã log-transform. |
| RNA interference (RNAi) | Phương pháp làm giảm hoạt động gene bằng can thiệp RNA; khác với xóa gene hoàn toàn. |
| Chronos | Phương pháp DepMap tích hợp tín hiệu từ các guide/screen CRISPR thành điểm gene effect theo model, có hiệu chỉnh sai lệch kỹ thuật. |
| RNA-seq / TPM | RNA-seq đo RNA bằng giải trình tự; TPM là đơn vị chuẩn hóa biểu hiện RNA, không đo trực tiếp protein. |
| Logp1 | Giá trị expression đã log-transform trong file nguồn; không log lại trong pipeline. |
| Attribute | Thuộc tính mô tả đối tượng; ví dụ median CRISPR của từng gene trước khi tạo feature. |
| STRING | Nguồn liên kết chức năng protein; cạnh STRING không nhất thiết là tương tác vật lý trực tiếp. |
| Feature / derived feature | Giá trị đầu vào mô hình; có thể đo trực tiếp hoặc tính từ dữ liệu khác. Các min/max/mean/chênh lệch trong dự án là feature dẫn xuất. |
| Feature vector | Dãy 10 feature số của một cặp gene đưa vào mô hình. |
| Feature selection / ablation | Chọn một tập con feature / thử bỏ feature hoặc nhóm feature để so sánh hiệu quả. |
| Label | Nhãn mục tiêu: `1` = SL_ONLY, `0` = NONSL_ONLY. |
| Logistic Regression | Mô hình phân loại tuyến tính, ước lượng xác suất thuộc lớp SL. |
| Tham số mô hình / siêu tham số | Tham số mô hình được học khi fit (ví dụ $w,b$); siêu tham số được đặt trước khi fit (ví dụ `C`, `max_depth`). |
| Regularization | Điều chuẩn, giúp hạn chế mô hình quá khớp bằng cách phạt độ phức tạp/hệ số lớn. |
| L2 regularization / `C` | L2 phạt bình phương hệ số; trong scikit-learn, `C` là nghịch đảo độ mạnh regularization (với quy ước loss dùng tổng trong công thức ở mục 3.6, $\lambda=1/C$), nên `C` nhỏ hơn tương ứng regularization mạnh hơn. |
| Solver / L-BFGS | Solver tìm nghiệm khi fit; L-BFGS là phương pháp quasi-Newton, không phải SGD hay Adam. |
| Learning rate | Độ dài bước trong các optimizer kiểu gradient descent; không phải tham số của solver L-BFGS đang dùng. |
| Gradient descent / SGD | Họ thuật toán cập nhật tham số theo gradient; SGD cập nhật theo từng mẫu hoặc mini-batch. |
| Momentum / Adam / AdamW | Biến thể optimizer gradient descent; không dùng trong baseline Logistic Regression hiện tại. |
| Class weight | Trọng số lớp trong hàm loss; không thay đổi số lượng mẫu hoặc nhãn. |
| StandardScaler | Chuẩn hóa feature bằng trung bình và độ lệch chuẩn học trên train. |
| Threshold | Ngưỡng chuyển xác suất thành nhãn; threshold ảnh hưởng F1/precision/recall nhưng không đổi thứ tự xếp hạng. |
| Precision / recall | Trong các dự đoán SL, tỷ lệ có nhãn SL / trong toàn bộ SL theo nhãn, tỷ lệ mô hình tìm được. |
| F1 | Trung bình điều hòa precision và recall tại một threshold. |
| Accuracy / balanced accuracy | Tỷ lệ dự đoán đúng / trung bình recall theo lớp, giúp giảm ảnh hưởng của lớp đông. |
| Specificity | Trong các cặp NONSL theo nhãn, tỷ lệ được mô hình nhận đúng. |
| Confusion matrix | Bảng đếm TP, FP, TN và FN. |
| Coefficient | Hệ số mô hình; không chứng minh tác động nhân quả sinh học. |
| Sample / pair-level prediction | Non-contextual: một mẫu là cặp gene và không phân biệt cell line; contextual: một mẫu là cặp gene trong một DepMap model. |
| Gene-level / model-level | Cấp một gene / cấp một model (cell line); khác cấp cặp gene. |
| Context | Bối cảnh như cell line, loại ung thư hoặc điều kiện thí nghiệm. |
| Pair-context | Một cặp gene trong một DepMap model cụ thể; nhãn và CRISPR/expression được gắn với đúng model. |
| Evidence source | Nguồn bằng chứng kèm quan hệ, có thể là thực nghiệm, tính toán hoặc text mining. |
| Text mining / computational prediction | Khai thác văn bản / dự đoán tính toán; không tự đồng nghĩa với xác nhận thực nghiệm. |
| Self-pair | Cặp một gene với chính nó; bị loại khỏi bài toán. |
| STRING edge / combined score | Cạnh là bằng chứng liên hệ chức năng giữa protein, có thể gián tiếp; score 0–1000 tóm tắt mức hỗ trợ, không phải cường độ tương tác vật lý hay xác suất SL. Không có cạnh ghi nhận không chứng minh hai gene không liên quan. |
| GO / pathway enrichment | Kiểm tra gene list có dư thừa gene thuộc term/pathway so với tập nền hay không. |
| Degree / centrality | Degree là số cạnh của gene trong mạng; một phép đo đơn giản về độ trung tâm. |
| Degree distribution | Phân bố số cạnh của các gene trong mạng. |
| Background / term / overlap | Tập gene nền dùng trong enrichment / nhóm chức năng được kiểm định / số gene query thuộc nhóm đó. |
| Reactome / KEGG | Cơ sở dữ liệu pathway được dùng trong phân tích enrichment. |
| Train / validation / test | Fit mô hình / chọn cấu hình và threshold / đánh giá sau khi đã chốt quy trình. |
| Cross-validation (CV) | Chia train thành folds để chấm từng cấu hình; dùng điểm trung bình qua folds để chọn siêu tham số. |
| Stratified split / random seed | Chia giữ tỷ lệ nhãn gần nhau / giá trị giúp tái lập phép tính ngẫu nhiên. |
| Grid search | Thử có hệ thống các tổ hợp siêu tham số định trước, thường kết hợp CV. |
| Warm-start / cold-start | Đánh giá cặp mới giữa gene đã gặp / cặp có gene chưa gặp khi huấn luyện. |
| Data leakage | Thông tin từ fold đánh giá, validation hoặc test lọt vào fit/chọn cấu hình, làm điểm số lạc quan. |
| Class imbalance | Số mẫu các lớp chênh lệch đáng kể; lớp SL hiện ít hơn NONSL. |
| Link prediction | Dự đoán khả năng tồn tại của một liên kết giữa hai node. |
| Mapping / protein isoform | Ánh xạ một ID sang ID khác / dạng protein khác nhau từ cùng gene; khi gộp về gene, pipeline giữ điểm STRING cao nhất. |
| Missing value / median / imputation | Giá trị không đo được / giá trị giữa sau sắp xếp / thay giá trị thiếu bằng giá trị ước lượng. |
| Scaling | Co giãn feature; nếu dùng, cần fit riêng trong mỗi phần train để tránh leakage. |
| FDR | Hiệu chỉnh nhiều phép kiểm định, dùng trong phân tích enrichment. |
| Mann–Whitney / permutation test | Kiểm định so sánh thứ hạng giữa hai nhóm / kiểm định bằng cách hoán vị nhãn theo quy tắc xác định. |
| p-value / effect size | Mức tương thích với giả thuyết không theo kiểm định / độ lớn khác biệt, bổ sung cho p-value. |
| g:Profiler | Dịch vụ trực tuyến dùng cho phân tích GO/pathway enrichment. |
| Exploratory analysis / reproducibility | Phân tích thăm dò cần kiểm chứng thêm / khả năng tái tạo kết quả từ quy trình, dữ liệu và cấu hình đã lưu. |
| Source filtering | Lọc mẫu theo nguồn/loại bằng chứng; pipeline nhãn hiện tại chưa áp dụng. |

### Chọn siêu tham số và đánh giá

Chạy tìm kiếm từ thư mục gốc:

```powershell
python .\09_tune_hyperparameters.py
```

- Dùng 5-fold stratified CV trên `train.tsv`, cùng fold cho mọi ứng viên. Scaling và trọng số lớp được fit/tính riêng từ phần fit của từng fold.
- Cụ thể, mỗi lượt fit trên 4 fold và chấm trên fold còn lại; lặp đủ 5 lượt để mỗi mẫu train được chấm một lần. Fold giữ lại trong CV được lấy từ `train.tsv`, không phải file `validation.tsv` riêng.
- Trong `train.tsv` có 21.757 SL và 73.341 NONSL: SL chiếm 22,88%, NONSL chiếm 77,12%, tương đương khoảng 1 SL : 3,37 NONSL. StratifiedKFold cố giữ tỷ lệ này trong mỗi fold. Với seed 42, các fold đánh giá có lần lượt `(SL, NONSL)`: `(4.351, 14.669)`, `(4.352, 14.668)`, `(4.352, 14.668)`, `(4.351, 14.668)`, `(4.351, 14.668)`; chênh lệch một mẫu là do không thể chia nguyên số mẫu hoàn toàn bằng nhau.
- Mục tiêu là phân loại nhị phân, nên mỗi ứng viên là `(siêu tham số mô hình, threshold)` và được chấm bằng F1. Threshold ứng viên cố định qua 5 fold; chọn cấu hình có F1 trung bình cao nhất, xem thêm độ lệch chuẩn.
- Threshold thử trước trong lưới 0,05–0,95, bước 0,05. Logistic Regression thử `C = {0,01; 0,1; 1; 10; 100}` và `class_weight = {None, balanced}`. XGBoost gồm baseline và 12 cấu hình randomized search trên `n_estimators = {150, 300, 500}`, `max_depth = {2, 3, 4, 6}`, `learning_rate = {0,03; 0,05; 0,1}`, `subsample`/`colsample_bytree = {0,7; 0,85; 1}`, `min_child_weight = {1, 3, 5}`, `reg_lambda = {1, 5, 10}`, `reg_alpha = {0; 0,1; 1}` và `scale_pos_weight = {1, tỷ lệ NONSL/SL trong fold fit}`.
- Chọn `C` theo thang log để thử mức regularization từ mạnh đến yếu; thử `class_weight` để kiểm tra tác động của mất cân bằng. Số cấu hình Logistic Regression là `5 giá trị C × 2 class_weight = 10`.
- Lưới XGBoost có 9 chiều siêu tham số rời rạc. Tích Descartes đầy đủ là:

  `3 n_estimators × 4 max_depth × 3 learning_rate × 3 subsample × 3 colsample_bytree × 3 min_child_weight × 3 reg_lambda × 3 reg_alpha × 2 scale_pos_weight_mode = 17.496 cấu hình mô hình`.

  Thừa số `2` cuối là `train_ratio` hoặc `1`; `train_ratio` được tính lại từ nhãn của phần fit trong từng fold. Con số 17.496 chỉ đếm cấu hình siêu tham số mô hình, chưa tính threshold. Với 19 threshold, vét cạn cả hai chiều sẽ thành `17.496 × 19 = 332.424` ứng viên `(cấu hình mô hình, threshold)`. Threshold được chấm trên xác suất của từng mô hình đã fit nên không cần fit lại mô hình riêng cho từng threshold.
- Search thực tế không vét cạn: lấy 12 cấu hình randomized khác từ lưới, rồi thêm một baseline cố định. Baseline này được thêm riêng (nó dùng `subsample=0,8` và `colsample_bytree=0,8`, không thuộc các mức `{0,7; 0,85; 1}` trong lưới). Vì vậy thực tế có 13 cấu hình XGBoost và `13 × 19 = 247` ứng viên cấu hình-threshold. Trong 5-fold CV, đó là 65 lần fit XGBoost; mỗi lần fit đánh giá xác suất ở cả 19 threshold. Search vì thế chỉ khảo sát một phần nhỏ của không gian đầy đủ, không chứng minh đã tìm được tối ưu toàn cục.
- Lưới là một tìm kiếm thăm dò có giới hạn, không chứng minh đã tìm được tối ưu toàn cục. CV mean là trung bình điểm qua folds, không phải trung bình siêu tham số. Điểm cấu hình thắng có thể lạc quan do dùng để lựa chọn; test mới hoặc nested CV cần cho đánh giá độc lập.

Trong lần tuning này, `validation.tsv` và `test.tsv` không được dùng để chọn siêu tham số hoặc threshold. `validation.tsv` đã được dùng trước đó cho baseline (chọn threshold) và khảo sát feature; với các mô hình tuned, threshold được chọn bên trong CV. Sau khi chọn cấu hình, model được fit lại trên toàn bộ `train.tsv`, rồi đánh giá trên test. Lưu ý test này đã được dùng báo cáo baseline trước đó.

**Các ứng viên thực sự đã thử**

Randomized search lấy mẫu có seed cố định 42 để kết quả có thể tái lập: với XGBoost, thử 12 cấu hình khác baseline từ không gian đã nêu, cộng thêm baseline thành 13 cấu hình. Logistic Regression thử hết tích Descartes dưới đây:

| `C` | `class_weight` |
|---:|---|
| 0,01; 0,1; 1; 10; 100 | `None` và `balanced` cho mỗi giá trị `C` |

Các cấu hình XGBoost được ghi theo thứ tự `(n_estimators, max_depth, learning_rate, subsample, colsample_bytree, min_child_weight, reg_lambda, reg_alpha, scale_pos_weight_mode)`. `train_ratio` là tỷ lệ số mẫu NONSL/SL tính riêng trên phần fit của fold; `1` là giá trị cố định.

| ID trong kết quả | Bộ siêu tham số XGBoost |
|---|---|
| XGBClassifier_01 (baseline) | `(300; 4; 0,05; 0,8; 0,8; 1; 1; 0; train_ratio)` |
| XGBClassifier_02 | `(300; 2; 0,1; 0,7; 1; 3; 5; 0,1; 1)` |
| XGBClassifier_03 | `(150; 3; 0,03; 1; 0,7; 5; 10; 1; train_ratio)` |
| XGBClassifier_04 | `(150; 6; 0,1; 1; 0,7; 1; 5; 1; train_ratio)` |
| XGBClassifier_05 | `(500; 2; 0,03; 0,7; 1; 3; 10; 0,1; train_ratio)` |
| XGBClassifier_06 | `(300; 6; 0,1; 0,85; 0,85; 1; 10; 1; 1)` |
| XGBClassifier_07 | `(500; 2; 0,03; 0,85; 0,85; 5; 1; 0; train_ratio)` |
| XGBClassifier_08 | `(150; 4; 0,1; 1; 1; 5; 1; 0; train_ratio)` |
| XGBClassifier_09 | `(150; 3; 0,1; 0,85; 0,7; 1; 10; 1; 1)` |
| XGBClassifier_10 | `(150; 3; 0,05; 1; 1; 5; 1; 0; 1)` |
| XGBClassifier_11 | `(150; 6; 0,1; 1; 0,85; 3; 1; 0,1; 1)` |
| XGBClassifier_12 | `(500; 2; 0,1; 0,7; 1; 5; 1; 1; 1)` |
| XGBClassifier_13 | `(300; 3; 0,05; 0,7; 0,85; 1; 5; 0; train_ratio)` |

Mỗi cấu hình mô hình được ghép với toàn bộ 19 threshold `0,05; 0,10; 0,15; 0,20; 0,25; 0,30; 0,35; 0,40; 0,45; 0,50; 0,55; 0,60; 0,65; 0,70; 0,75; 0,80; 0,85; 0,90; 0,95`. Vì vậy đã chấm 190 ứng viên Logistic Regression và 247 ứng viên XGBoost (437 tổ hợp mô hình-threshold). Mỗi threshold được giữ nguyên qua cả 5 fold; không tối ưu threshold riêng trên từng fold.

| Mô hình | Cấu hình được chọn | Threshold | Mean CV Precision ± std | Mean CV Recall ± std | Mean CV F1 ± std | Baseline tốt nhất trong cùng CV |
|---|---|---:|---:|---:|---:|---:|
| Logistic Regression | `C=10`, `class_weight=None` | 0,35 | 0,5629 ± 0,0023 | 0,6571 ± 0,0043 | 0,6064 ± 0,0018 | 0,5997 ± 0,0018 (`C=1`, balanced; threshold 0,60) |
| XGBoost | `n_estimators=300`, `max_depth=6`, `learning_rate=0.1`, `subsample=0.85`, `colsample_bytree=0.85`, `min_child_weight=1`, `reg_lambda=10`, `reg_alpha=1`, `scale_pos_weight=1` | 0,40 | 0,8468 ± 0,0068 | 0,7977 ± 0,0038 | 0,8215 ± 0,0050 | 0,7610 ± 0,0067 (cấu hình baseline; threshold 0,65) |

Precision, recall và F1 trong bảng là trung bình ± độ lệch chuẩn qua 5 fold, tại threshold ghi ở mỗi hàng. Cấu hình vẫn được chọn theo mean CV F1. Logistic Regression có các cấu hình gần như hòa điểm; chênh lệch rất nhỏ nên `C=10` chỉ là cấu hình đứng đầu trong lưới đã thử, không phải bằng chứng nó tốt hơn rõ rệt. `09_tune_hyperparameters.py` fit lại hai cấu hình được chọn trên toàn bộ train và lưu cùng `cv_f1_results.tsv`, `selected_parameters.json` và các file model trong `Data/model_results/hyperparameter_tuning`. Validation và test không được dùng trong lần search này.

**Đánh giá bổ sung mô hình đã tuning trên test**

Chạy sau khi tuning để áp dụng các model đã refit lên train và threshold đã chọn bằng CV; threshold không được tối ưu lại trên test:

```powershell
python .\10_evaluate_tuned_models.py
```

| Mô hình tuned | Threshold từ CV | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0,35 | 0,7992 | 0,5533 | 0,6346 | 0,5911 |
| XGBoost | 0,40 | 0,9191 | 0,8430 | 0,7946 | 0,8181 |

Confusion matrix: Logistic Regression có TN=13.327, FP=2.389, FN=1.704, TP=2.959; XGBoost có TN=15.026, FP=690, FN=958, TP=3.705. Cả hai dùng cùng 20.379 cặp test. Kết quả được lưu ở `Data/model_results/hyperparameter_tuning/tuned_test_evaluation.json` và các file `*_tuned_test_predictions.tsv`. Test này đã được dùng báo cáo baseline trước đó, nên đây là so sánh bổ sung trên test đã xem, không phải ước lượng cuối cùng từ holdout độc lập.

**Giới hạn đánh giá:** test hiện tại đã được xem khi báo cáo baseline, validation đã dùng chọn threshold và khảo sát feature; vì vậy test hiện tại không còn là holdout hoàn toàn chưa đụng tới. Không dùng nó để chọn cấu hình tiếp theo.

#### Mức cần hiểu về dữ liệu

Để giải thích kết quả, cần biết một mẫu là cặp gene không thứ tự; nguồn và giới hạn của nhãn SL/NONSL/BOTH_LABELS; ý nghĩa feature CRISPR, expression và STRING; cách chia warm-start; cùng ý nghĩa false positive/false negative. Không cần thuộc cơ chế sinh học của từng dự đoán.

## 5. Phạm vi đánh giá: benchmark và test set

**Benchmark** là bộ dữ liệu cùng quy trình đánh giá được xác định rõ để so sánh phương pháp công bằng; nó quy định nguồn dữ liệu, tiêu chí nhãn, cách chia và chỉ số. Benchmark có thể chứa các tập train/validation/test hoặc là một bộ đánh giá độc lập.

**Test set** là tập cụ thể được giữ lại để đánh giá mô hình đã chốt. Không dùng test để lựa chọn mô hình, siêu tham số hay ngưỡng. Trong dự án này, các tập hiện tại là một phép chia ngẫu nhiên theo cặp trên nhãn SynLethDB đã xử lý. Chúng dùng làm test set của baseline, nhưng chưa phải benchmark bằng chứng thực nghiệm chất lượng cao vì nhãn tổng hợp nhiều nguồn và `NONSL` không chắc là âm tính trong mọi bối cảnh.

Một benchmark chỉ dùng bằng chứng thực nghiệm có thể được xây dựng riêng nếu có tiêu chí rõ ràng cho cả nhãn SL và NONSL. Nó vẫn có thể được chia thành train/validation/test hoặc dùng như bộ đánh giá độc lập; benchmark và test set không phải hai khái niệm loại trừ nhau.

## 6. Số chiều đầu vào và số tham số học được

Mỗi mẫu là một cặp gene được mô tả bằng vector 10 chiều, theo đúng 10 cột số trong tập dữ liệu:

| Tọa độ đầu vào | Ý nghĩa |
|---|---|
| `crispr_min` | Giá trị nhỏ hơn trong hai median CRISPR gene effect của cặp |
| `crispr_max` | Giá trị lớn hơn trong hai median CRISPR gene effect của cặp |
| `crispr_mean` | Trung bình hai median CRISPR gene effect |
| `crispr_abs_diff` | Độ chênh tuyệt đối giữa hai median CRISPR gene effect |
| `expression_min` | Giá trị nhỏ hơn trong hai median expression đã log-transform |
| `expression_max` | Giá trị lớn hơn trong hai median expression đã log-transform |
| `expression_mean` | Trung bình hai median expression đã log-transform |
| `expression_abs_diff` | Độ chênh tuyệt đối giữa hai median expression đã log-transform |
| `string_score` | Điểm STRING đã chuẩn hóa cho liên kết của cặp gene |
| `string_has_recorded_edge` | 1 nếu cặp có cạnh được ghi nhận trong STRING, ngược lại 0 |

Vì có đúng 10 feature dẫn xuất/đầu vào nên:

$$
x=(x_1,\ldots,x_{10})\in\mathbb{R}^{10},\qquad
z_j=(x_j-\mu_j)/s_j.
$$

Mô hình có **10 hệ số feature** $w_1,\ldots,w_{10}$, mỗi hệ số nhân với một tọa độ chuẩn hóa tương ứng $z_j$, theo tên và thứ tự feature ở bảng trên. Nó còn học **một intercept** $b$. Vì vậy, số chiều đầu vào là 10, còn số tham số phân loại được học là **11 tổng cộng**: 10 hệ số $w_j$ cộng với $b$. Intercept là hằng số, không phải feature thứ 11. `StandardScaler` cũng có các giá trị $\mu_j,s_j$, nhưng đây là thống kê chuẩn hóa học từ train, không phải 10 hệ số Logistic Regression.

Đầu ra được tính từ $q=b+\sum_{j=1}^{10}w_jz_j$, rồi sigmoid biến $q$ thành xác suất SL. Cách gán ý nghĩa cho từng $w_j$ đến từ định nghĩa feature tương ứng: ví dụ $w_{\text{string_score}}$ là hệ số của điểm STRING đã chuẩn hóa. Không thể kết luận hệ số đó là tác động nhân quả, và do các feature có tương quan/quan hệ đại số, không nên diễn giải từng hệ số tách rời bối cảnh của các feature còn lại.

## 7. XGBoost: mô hình so sánh thứ hai

XGBoost phù hợp để so sánh với Logistic Regression trên bộ dữ liệu dạng bảng hiện tại. Logistic Regression là mô hình tuyến tính theo các feature đã biến đổi; XGBoost là phương pháp boosting dựa trên cây, có thể học quan hệ phi tuyến và tương tác giữa các feature mà không cần tạo thủ công các phép biến đổi đó. XGBoost thường không cần chuẩn hóa feature như `StandardScaler`, nhưng cần kiểm soát độ phức tạp cây để tránh quá khớp.

Chạy từ thư mục gốc bằng:

```powershell
python .\08_train_xgboost.py
```

Baseline XGBoost hiện dùng **cùng 10 feature và cùng các tập train/validation/test** với Logistic Regression để phép so sánh dễ diễn giải. Thư viện đã cài là `xgboost 3.4.1`. Cấu hình baseline: `n_estimators=300`, `max_depth=4`, `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.8`, `min_child_weight=1`, `reg_lambda=1`, `reg_alpha=0`, `tree_method=hist`, CPU, seed 42. Do lớp SL ít hơn, `scale_pos_weight=3.370915`, tính từ số NONSL chia số SL trong train. Đây là cấu hình tham chiếu chưa tuning; cấu hình được chọn bằng CV và file model nằm ở mục 4.

#### Hàm mục tiêu XGBoost

XGBoost cộng điểm đầu ra của các cây với giá trị khởi tạo $b_0$ để tạo $F(\mathbf{x}_i)=b_0+\sum_{t=1}^{T}f_t(\mathbf{x}_i)$, rồi sigmoid đổi điểm đó thành xác suất $p_i$. Hàm mục tiêu logistic nhị phân có trọng số lớp và regularization cho các giá trị ở lá cây:

$$
\mathcal{L}_{\mathrm{XGB}}
=\sum_{i=1}^{n} r_i\left[-y_i\log(p_i)-(1-y_i)\log(1-p_i)\right]
+\sum_{t=1}^{T}\left[
\gamma L_t
+\frac{\lambda}{2}\sum_{j=1}^{L_t}w_{tj}^{2}
+\alpha\sum_{j=1}^{L_t}|w_{tj}|
\right],\qquad
p_i=\sigma\!\left(F(\mathbf{x}_i)\right).
$$

Trong đó $T$ là số cây, $L_t$ là số lá của cây $t$, còn $w_{tj}$ là điểm đầu ra của lá $j$. $r_i$ bằng `scale_pos_weight` nếu $y_i=1$ (SL), và bằng 1 nếu $y_i=0$ (NONSL); `train_ratio` đặt trọng số SL bằng tỷ lệ NONSL/SL tính trên phần fit. $\lambda$ tương ứng `reg_lambda` (L2), $\alpha$ tương ứng `reg_alpha` (L1), còn $\gamma$ là penalty cho việc thêm lá/split và bằng 0 theo mặc định trong cấu hình hiện tại. Các tham số như `max_depth`, `min_child_weight`, `subsample`, `colsample_bytree` và `learning_rate` điều khiển cấu trúc/lấy mẫu/độ lớn bước của cây; chúng không phải tất cả đều xuất hiện như một hạng tử riêng trong công thức trên. Threshold được chọn sau khi mô hình fit, không nằm trong loss XGBoost.

Ngưỡng được chọn riêng trên validation để tối đa F1; XGBoost có ngưỡng riêng vì xác suất đầu ra khác Logistic Regression. Sau khi chọn ngưỡng, test được dùng để đánh giá. Cả hai mô hình dùng cùng quy trình chọn ngưỡng, cùng các cặp test và cùng định nghĩa confusion matrix.

| Mô hình | Ngưỡng | Accuracy | Precision | Recall | F1 | TP | FP | TN | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0,6067 | 0,7846 | 0,5230 | 0,6682 | 0,5868 | 3.116 | 2.842 | 12.874 | 1.547 |
| XGBoost | 0,6474 | 0,8898 | 0,7659 | 0,7465 | 0,7561 | 3.481 | 1.064 | 14.652 | 1.182 |

Ở đây lớp dương tính là SL: **TP** là SL được dự đoán đúng, **FP** là NONSL bị dự đoán nhầm thành SL, **TN** là NONSL được nhận đúng, **FN** là SL bị bỏ sót. Test có 4.663 cặp SL và 15.716 cặp NONSL; mỗi hàng confusion matrix cộng lại đúng các tổng này.

Trong lần chạy hiện tại, XGBoost có các chỉ số test cao hơn Logistic Regression ở bảng trên. Đây là kết quả so sánh ban đầu, không kết luận chắc chắn mô hình tốt hơn trong mọi cách chia hoặc có thể áp dụng sinh học. Cấu hình XGBoost chưa được tối ưu; phép chia là warm-start và nhãn SynLethDB tổng hợp nhiều loại bằng chứng. Vì test đã được xem để so sánh hai baseline này, không dùng lại test để chọn siêu tham số hoặc feature cho các lần thử tiếp theo.

Đầu ra nằm trong `Data/model_results/xgboost`: `metrics.json`, `test_model_comparison.tsv`, `test_predictions.tsv`, `feature_importances.tsv`, `model.json` và `model.joblib`. Script dùng train để fit, validation để chọn threshold và test để báo cáo cuối.

## 8. Dự đoán contextual theo DepMap model

Pipeline contextual tạo một mẫu cho mỗi `(gene A, gene B, DepMap ModelID)` có nhãn và đủ feature trong đúng model. Mục tiêu là dự đoán quan hệ SL trong bối cảnh được ghi nhận, không khẳng định quan hệ nhân quả hoặc hiệu quả điều trị.

### 8.1. Tạo nhãn, lọc và chia tập

Chạy từ thư mục gốc:

```powershell
python .\11_build_contextual_pair_dataset.py
```

Script đọc `cell_line` trong `Data/Human.SL.detailed.tsv` và `Data/Human.non.SL.detailed.tsv`, tách các giá trị phân cách bằng dấu chấm phẩy, rồi chỉ giữ tên khớp sau chuẩn hóa chữ hoa/ký tự với một `CellLineName` hoặc `StrippedCellLineName` trong `model_metadata_common.tsv`. Không dùng fuzzy match hoặc truyền nhãn sang cell line khác. Một alias hẹp `MDA468` → `MDA-MB-468` chỉ được dùng khi đích phân giải duy nhất; tên mơ hồ/không có trong DepMap vẫn bị loại. HeLa và 293T không có model tương ứng trong common model set hiện tại, còn RPE1 có nhiều submodel nên không được gán tùy tiện. Audit nằm ở `cell_line_mapping_audit.tsv`.

Nhãn được xác định riêng cho từng cặp và từng model. Nếu cùng một pair-context có bằng chứng cả SL lẫn NONSL, pair-context đó bị loại; một cặp vẫn có thể mang nhãn khác nhau ở hai context khác nhau. Sau đó loại mẫu nếu thiếu CRISPR hoặc expression của một trong hai gene trong đúng model. Kết quả hiện tại:

- 1.940 pair-context xung đột nhãn bị loại.
- 15.077 mẫu bị loại do thiếu một trong các feature DepMap theo model.
- Snapshot mới nhất còn 208.419 mẫu, 107.213 cặp gene, thuộc 22 DepMap contexts; gồm 17.695 SL và 190.724 NONSL.
- Còn 27 token cell-line không ánh xạ được duy nhất; chi tiết nguồn và tình trạng có trong audit.

Trong contextual, **mẫu NONSL chỉ được tạo khi nguồn có ghi nhận NONSL tường minh cho đúng cặp và cell line sau khi ánh xạ duy nhất**. Không có bản ghi cho pair-context không được đổi thành NONSL; nếu cùng pair-context có cả nhãn SL và NONSL thì bị loại. Ngay cả nhãn NONSL tường minh cũng không phải xác nhận âm tính tuyệt đối ở cell line đó hay mọi điều kiện khác.

#### Context đi vào mô hình cụ thể ra sao?

`cell_line` không được đổi thành số thứ tự, one-hot hay embedding. Nó điều khiển việc **gắn nhãn và tra đúng phép đo DepMap theo bối cảnh**:

Nếu chưa từng mở các file, có thể hình dung chúng như sau:

- Một dòng trong `Human.SL.detailed.tsv` hoặc `Human.non.SL.detailed.tsv` có ID hai đầu mút (`x:START_ID`, `y:END_ID`) và có thể có cột `cell_line`. Cột này có thể rỗng hoặc là danh sách tên cách nhau bằng dấu `;`.
- `Model.csv` là bảng tra cứu; mỗi dòng mô tả một model, gồm `ModelID`, `CellLineName`, `StrippedCellLineName` cùng metadata khác.
- Ma trận CRISPR và expression là bảng rộng: **mỗi dòng là một `ModelID`; mỗi cột gene là một Entrez ID; ô giao nhau là giá trị số của gene trong model đó**. Các ma trận đã lọc nằm ở `crispr_effect_common_models.tsv` và `expression_logp1_common_models.tsv`.

Với mỗi dòng nhãn, pipeline thực hiện:

1. Chuẩn hóa cặp bằng cách sắp ID số tăng dần; A–B và B–A dùng chung `pair_id`.
2. Tách từng tên trong `cell_line` theo dấu `;`. Hàm chuẩn hóa viết hoa rồi bỏ ký tự không phải chữ/số. Ví dụ `PA-TU-8988S` thành `PATU8988S`.
3. Tra tên đã chuẩn hóa trong alias map tạo từ `CellLineName` và `StrippedCellLineName` của **các ModelID common**. Chỉ nhận khi tên khớp đúng một ModelID. Không khớp, khớp nhiều model hoặc tên rỗng thì không tạo contextual sample; không fuzzy-match và không suy đoán.
4. Mỗi tên cell line hợp lệ tạo một khóa riêng `(pair_id, ModelID)`. Nếu một dòng có nhiều tên thì mỗi tên hợp lệ có thể tạo pair-context riêng. Bằng chứng được gom theo khóa này; nhãn chung không được nhân sang model khác. Nếu cùng khóa có cả hai lớp thì bỏ khóa xung đột.
5. Dùng `ModelID` làm khóa chọn **một hàng** trong ma trận CRISPR và expression; dùng hai Entrez ID để chọn **hai cột**. Như vậy có bốn giá trị: CRISPR của A/B và expression của A/B trong đúng model. Thiếu một trong bốn ô thì bỏ pair-context.
6. Từ hai giá trị CRISPR và hai giá trị expression vừa tra, tính riêng cho từng loại phép đo:

   `min = min(A,B)`, `max = max(A,B)`, `mean = (A+B)/2`, `abs_diff = |A-B|`.

   Đây tạo ra tám feature DepMap. Thêm `string_score` (combined score lớn nhất chia 1000) và `string_has_recorded_edge` (0/1) của cặp gene; hai feature STRING này không đổi theo context. Tổng cộng mô hình nhận vector 10 số theo đúng thứ tự:

   `[crispr_min, crispr_max, crispr_mean, crispr_abs_diff, expression_min, expression_max, expression_mean, expression_abs_diff, string_score, string_has_recorded_edge]`.

**Ví dụ đã kiểm tra trong dữ liệu processed:** cặp `AADAC–AADACL3` ở `PA-TU-8988S` có `ModelID=ACH-000022`; ở `PK-1` có `ModelID=ACH-000307`. Đây là hai khóa khác nhau nên pipeline tra hai hàng khác nhau trong ma trận. Ở mẫu thứ nhất `crispr_min=0,027`, `crispr_max=0,078`, `expression_min=0,005`, `expression_max=0,991`; ở mẫu thứ hai các giá trị tương ứng là `-0,012`, `0,181`, `0`, `4,344`. Điểm STRING vẫn là `0,259` ở cả hai mẫu. Như vậy, tên cell line không trở thành số; nó giúp chọn ModelID, rồi ModelID chọn các phép đo theo bối cảnh. Metadata `context_model_id`, `cell_line_name`, gene IDs/tên và nhãn được lưu để truy vết; bộ đọc dữ liệu chỉ lấy 10 cột feature.

Baseline và tuning hiện fit **một mô hình chung trên các hàng của mọi context**, không fit 21 mô hình cell line riêng. LR đặt `StandardScaler` trong pipeline, và scaler chỉ học từ phần train của lần fit tương ứng; XGBoost nhận trực tiếp cùng 10 feature số. Mô hình không có biến cell-line riêng hay cell-line-specific intercept: tác động context chỉ có thể được biểu diễn qua các feature DepMap theo model. Do đó, nếu hai context tình cờ có cùng vector 10 feature, mô hình này không thể phân biệt chúng chỉ dựa vào tên cell line và sẽ cho cùng dự đoán. Sau khi dự đoán, metrics được phân tích riêng theo `context_model_id` để so sánh hiệu năng giữa các context; đây là báo cáo phân nhóm, không phải mô hình hóa ID cell line.

Các mẫu được chia theo `pair_id` bằng StratifiedGroupKFold 20 fold, seed 42: fold 0–2 test, 3–5 validation, 6–19 train. Mọi context của cùng một cặp cùng nằm trong một split, không có pair_id giao giữa ba tập:

| Tập | Mẫu | Cặp gene | SL | NONSL | Context |
|---|---:|---:|---:|---:|---:|
| Train | 145.893 | 75.039 | 12.385 | 133.508 | 22 |
| Validation | 31.263 | 16.087 | 2.655 | 28.608 | 22 |
| Test | 31.263 | 16.087 | 2.655 | 28.608 | 22 |

### 8.2. Baseline mặc định

> **Số liệu trong mục này là lịch sử:** chạy trên contextual snapshot 207.237 dòng/21 model trước khi bổ sung alias `MDA468`; không phải kết quả baseline hiện tại.

Chạy:

```powershell
python .\12_train_contextual_baselines.py
```

Logistic Regression dùng `StandardScaler` fit trên train và cấu hình mặc định scikit-learn (`C=1`, `class_weight=None`, `solver=lbfgs`, `max_iter=100`, `random_state=42`); XGBoost dùng cấu hình mặc định của thư viện (trong đó `n_estimators=100`, `max_depth=6`, `learning_rate=0,3`, `scale_pos_weight=1`), ngoại trừ objective/eval metric, huấn luyện CPU `hist`, `n_jobs=-1` và seed 42. Hai mô hình fit trên train; threshold tối đa F1 được chọn riêng trên validation, rồi giữ nguyên để đánh giá test.

| Mô hình | Threshold validation | Tập | Accuracy | Precision | Recall | F1 |
|---|---:|---|---:|---:|---:|---:|
| Logistic Regression | 0,1666 | Validation | 0,8846 | 0,3111 | 0,3532 | 0,3308 |
| Logistic Regression | 0,1666 | Test | 0,8712 | 0,2701 | 0,3493 | 0,3046 |
| XGBoost | 0,3803 | Validation | 0,9633 | 0,8780 | 0,6332 | 0,7358 |
| XGBoost | 0,3803 | Test | 0,9601 | 0,8510 | 0,6141 | 0,7134 |

Confusion matrix test (TN, FP, FN, TP): Logistic Regression `(26.208, 2.370, 1.634, 877)`; XGBoost `(28.308, 270, 969, 1.542)`. XGBoost có F1 cao hơn trong phép chia hiện tại; cần xem precision, recall, confusion matrix và giới hạn dữ liệu cùng nhau, không chỉ accuracy.

#### Vì sao baseline XGBoost contextual tốt hơn trong lần chạy này?

Đây là cách giải thích hợp lý từ cấu trúc mô hình và các chỉ số, không phải kết luận nhân quả đã được chứng minh:

- Hai mô hình dùng cùng mẫu contextual, cùng 10 feature và cùng test split; chỉ threshold được chọn riêng trên validation (LR `0,1666`, XGBoost `0,3803`).
- Logistic Regression mặc định học một ranh giới tuyến tính trên các feature đã scale: tác động của mỗi cột cộng lại trên log-odds, trừ khi ta tự tạo feature tương tác. XGBoost là tập hợp cây quyết định, có thể học các ngưỡng phi tuyến và tương tác giữa các feature. Nếu tín hiệu SL phụ thuộc vào tổ hợp/ngưỡng CRISPR và expression, cây có thể biểu diễn chúng trực tiếp hơn LR.
- Trên test của snapshot lịch sử có 2.511 SL trong 31.089 mẫu (khoảng 8,1%). XGBoost đạt precision/recall/F1 `0,8510/0,6141/0,7134`, còn LR đạt `0,2701/0,3493/0,3046`. XGBoost có `TP=1.542`, `FN=969`, `FP=270`; LR có `TP=877`, `FN=1.634`, `FP=2.370`. Vậy chênh lệch không chỉ đến từ accuracy vốn dễ bị chi phối bởi lớp NONSL đông: ở threshold đã chọn, XGBoost đồng thời tìm được nhiều SL hơn và tạo ít false positive hơn.
- Cả hai baseline contextual đều không đặt trọng số riêng cho lớp SL (`class_weight=None` ở LR, `scale_pos_weight=1` ở XGBoost), nên việc dùng class weight không giải thích riêng lợi thế của XGBoost. XGBoost không yêu cầu chuẩn hóa feature; LR được đặt trong pipeline `StandardScaler`.
- Đây vẫn không phải phép so sánh “cùng một mức tuning”: baseline dùng mặc định riêng của từng thư viện (LR có `C=1`, `max_iter=100`; XGBoost có `n_estimators=100`, `max_depth=6`, `learning_rate=0,3`). Do đó không thể kết luận XGBoost luôn tốt hơn LR hay chênh lệch chỉ do loại thuật toán. Tuy vậy, trong tuning CV trên contextual train, XGBoost cũng đạt mean F1 `0,6944 ± 0,0066`, cao hơn LR `0,3238 ± 0,0141`; điều này cho thấy khác biệt vẫn xuất hiện trong lần tìm kiếm đã thử, nhưng không loại bỏ được giới hạn của không gian tìm kiếm và nhãn.

Tóm lại: lời giải thích đáng tin nhất là **các quan hệ trong feature contextual có thể phi tuyến/tương tác và XGBoost biểu diễn được linh hoạt hơn cấu hình LR hiện tại**. Muốn xác nhận cơ chế này cần thí nghiệm kiểm soát như so sánh nhiều cấu hình LR/XGBoost trên cùng CV, thêm tương tác vào LR, và phân tích lỗi/feature; không thể suy ra chỉ từ F1 test.

### 8.3. Tuning và đánh giá mô hình đã tuning

> **Số liệu trong mục này là lịch sử:** chạy trên contextual snapshot cũ 207.237 dòng/21 model. Không dùng để so sánh trực tiếp với snapshot 208.419 dòng hiện tại.

Chạy tuning và sau đó đánh giá:

```powershell
python .\13_tune_contextual_hyperparameters.py
python .\14_evaluate_tuned_contextual_models.py
```

Tuning dùng StratifiedGroupKFold 5-fold **chỉ bên trong train**, nhóm theo `pair_id` để các context của cùng cặp không lọt qua hai phía của fold. Một contextual row là `(pair_id, ModelID)`, nhưng group chỉ là `pair_id`: ví dụ mọi mẫu của cặp A–B ở tất cả cell line đang có đều phải cùng ở phần fit hoặc cùng ở fold chấm. `Stratified` cố giữ tỷ lệ nhãn SL/NONSL ở mức gần nhau; `Group` áp đặt điều kiện không tách các hàng cùng cặp. Khi group có nhãn khác nhau giữa các context, không thể đảm bảo tỷ lệ từng lớp hoàn toàn giống nhau ở mỗi fold.

**Ý nghĩa lý thuyết:** các hàng theo context của cùng một cặp không phải những quan sát độc lập hoàn toàn — chúng dùng cùng gene pair, thường lặp lại feature STRING và có thể chia sẻ tín hiệu/nguồn nhãn. Nếu chia hàng ngẫu nhiên, một context của cặp có thể xuất hiện lúc fit, còn context khác của chính cặp đó dùng chấm điểm. Khi ấy CV trả lời bài toán dễ hơn: dự đoán một context khác của cặp đã thấy. Group theo `pair_id` chặn dạng rò rỉ tương quan này và làm đơn vị đánh giá khớp hơn với cặp gene độc lập.

**Ý nghĩa thực tế trong dự án:** F1 CV nhằm ước lượng khả năng chấm các cặp gene chưa xuất hiện trong phần fit, trong những cell line thuộc phạm vi các context đã có. Đây là đánh giá *pair-disjoint*, **không** phải kiểm tra gene hoàn toàn mới hoặc cell line hoàn toàn mới: cùng một gene có thể xuất hiện trong nhiều pair_id, và cùng ModelID có thể có ở cả phía fit lẫn fold chấm. Group cũng không làm thay đổi feature hoặc cách học của LR/XGBoost; nó chỉ thay đổi cách chia dữ liệu để đo khả năng tổng quát hóa.

Scaling và các trọng số lớp được fit/tính lại trên phần fit của mỗi fold. Script tái sử dụng không gian ứng viên của `09_tune_hyperparameters.py`: 10 cấu hình Logistic Regression, 13 cấu hình XGBoost (baseline cộng 12 cấu hình randomized), ghép với 19 threshold từ 0,05 đến 0,95 bước 0,05; tổng cộng 190 và 247 ứng viên model-threshold. Chọn theo mean F1 qua 5 fold, sau đó std F1 thấp hơn để phá hòa; threshold cũng được chọn trong CV. Mỗi cấu hình thắng được fit lại trên toàn bộ contextual train. Validation không tham gia tuning và test chỉ được dùng sau khi đã chọn cấu hình.

Kết quả chọn cấu hình và test:

| Mô hình | Cấu hình thắng | Threshold | CV precision ± std | CV recall ± std | CV F1 ± std | Test accuracy | Test precision | Test recall | Test F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | `C=0,01`, `class_weight=None` | 0,15 | 0,2797 ± 0,0154 | 0,3845 ± 0,0110 | 0,3238 ± 0,0141 | 0,8562 | 0,2460 | 0,3779 | 0,2980 |
| XGBoost | `n_estimators=300`, `max_depth=6`, `learning_rate=0,1`, `subsample=0,85`, `colsample_bytree=0,85`, `min_child_weight=1`, `reg_lambda=10`, `reg_alpha=1`, `scale_pos_weight=1` | 0,30 | 0,8203 ± 0,0151 | 0,6022 ± 0,0069 | 0,6944 ± 0,0066 | 0,9550 | 0,7871 | 0,6065 | 0,6851 |

Confusion matrix test (TN, FP, FN, TP): Logistic Regression `(25.669, 2.909, 1.562, 949)`; XGBoost `(28.166, 412, 988, 1.523)`. Trong lần chạy này, tuned F1 trên test thấp hơn baseline mặc định của cùng mô hình (LR 0,2980 so với 0,3046; XGBoost 0,6851 so với 0,7134). Vì vậy không nên diễn giải tuning là đã cải thiện test; kết quả CV là tiêu chí chọn trong các ứng viên, còn test chỉ là lần đánh giá sau chọn và đã có caveat về nguồn cặp.

#### Vì sao XGBoost baseline contextual tốt hơn tuned trên test?

Tuning chọn cấu hình theo mean F1 trên CV của train, không tối ưu điểm test; vì thế không có đảm bảo tuned sẽ thắng baseline trên test. Trong kết quả này, XGBoost tuned có CV F1 `0,6944 ± 0,0066`, nhưng test F1 `0,6851`, thấp hơn baseline test `0,7134`. Đây là một generalization gap có thể xảy ra khi ước lượng CV/candidate thắng không dự báo chính xác thứ hạng trên test; search cũng chỉ khảo sát 13 cấu hình XGBoost, không vét cạn toàn không gian.

Hai kết quả còn dùng **quy tắc chọn threshold khác nhau**: baseline lấy threshold `0,3803` bằng cách tối đa F1 trên validation; tuned lấy `0,30` theo CV. Trên test, tuned dự đoán dương tính nhiều hơn (1.935 so với 1.812), nhưng có ít hơn 19 TP (1.523 so với 1.542) và thêm 142 FP (412 so với 270). Do đó precision giảm `0,8510 → 0,7871`, recall gần như tương tự `0,6141 → 0,6065`, và F1 giảm. Threshold thấp hơn là một yếu tố trực tiếp phù hợp với số false positive tăng, nhưng không thể tách riêng tác động của threshold khỏi thay đổi trọng số mô hình; baseline và tuned cũng có tham số học khác nhau.

Kết luận đúng phạm vi: **baseline tình cờ đạt kết quả test tốt hơn trong phép chia hiện tại; không chứng minh baseline mặc định tốt hơn nói chung hay tuning vô ích**. Vì test đã được xem và dùng trong báo cáo trước, coi đây là so sánh thăm dò. Muốn so sánh công bằng hơn cần dùng cùng grouped folds, cùng chính sách chọn threshold và đánh giá độc lập mới hoặc nested CV.

Kết quả CV từng fold, mọi threshold/ứng viên, siêu tham số, model đã refit và tham số được lưu tại `Data/model_results/contextual/hyperparameter_tuning/`: `cv_results.tsv`, `selected_parameters.tsv/json`, `selected_model_parameters.tsv`, `tuned_test_evaluation.tsv/json`, per-context metrics và dự đoán test.

### 8.4. Đầu ra và giới hạn diễn giải

- `Data/contextual_model_dataset/`: ba split, `pair_split_assignments.tsv`, audit ánh xạ cell line, cache điểm STRING và `dataset_metadata.json`.
- `Data/model_results/contextual/baseline/`: metrics tổng hợp/per-context, dự đoán test, siêu tham số và tham số học được, model đã fit và metadata baseline.
- `Data/model_results/contextual/hyperparameter_tuning/`: `cv_results.tsv`, `selected_parameters.tsv/json`, `selected_model_parameters.tsv`, metrics tổng hợp/per-context sau tuning, dự đoán test và model đã chọn.

Split contextual không trùng pair_id giữa train/validation/test, nhưng các cặp nhãn nguồn SynLethDB cũng đã xuất hiện trong phân tích/mô hình non-contextual của repository. Vì vậy test này không phải một external holdout hoàn toàn chưa từng xem. Nhãn contextual cũng phụ thuộc vào cách SynLethDB ghi `cell_line`; các kết quả nên được xem là đánh giá mô hình trên tập con ánh xạ được, không phải bằng chứng thực nghiệm độc lập cho mọi cell line.

### 8.5. Kết quả 5-feature cũ (lưu để tham khảo)

> Bảng trong tiểu mục này là lần chạy trước khi contextual dataset được mở rộng lên 22 model. Kết quả đã được thay thế bởi bảng 8.6.

Để kiểm tra bộ feature gọn trong các cấu hình thực tế, script sau chạy baseline và tuned Logistic Regression/XGBoost trên **cả hai bộ dữ liệu** mà không thay đổi split gốc:

```powershell
python .\15_run_five_feature_models.py
```

Mỗi mẫu chỉ dùng `crispr_min`, `crispr_max`, `expression_min`, `expression_max`, `string_score`. Tức bỏ các feature DepMap `mean`/`abs_diff` có thể tính lại từ min/max và bỏ `string_has_recorded_edge`, vốn trùng với việc `string_score > 0` trong dataset này.

- Baseline: giữ chính sách tham số của baseline hiện hữu cho từng bài toán. Threshold được chọn theo F1 trên validation rồi áp dụng nguyên trạng lên test.
- Tuned: chạy lại search trên đúng 5 feature, không dùng siêu tham số đã chọn từ bộ 10 feature. Thử 10 cấu hình LR và 13 cấu hình XGBoost, mỗi cấu hình đánh giá với 19 threshold. Dùng 5-fold CV trên train; non-contextual dùng StratifiedKFold, contextual dùng StratifiedGroupKFold nhóm theo `pair_id`. Chọn theo mean F1, std thấp hơn để phá hòa, refit trên toàn bộ train rồi đánh giá test.

Kết quả của snapshot cũ:

| Dữ liệu | Mô hình | Giai đoạn | Threshold | Accuracy | Precision | Recall | F1 test | Mean CV F1 ± std (tuned) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Non-contextual | Logistic Regression | Baseline | 0,5942 | 0,7795 | 0,5135 | 0,6905 | 0,5890 | — |
| Non-contextual | Logistic Regression | Tuned | 0,35 | 0,7984 | 0,5517 | 0,6337 | 0,5899 | 0,6057 ± 0,0028 |
| Non-contextual | XGBoost | Baseline | 0,6229 | 0,8870 | 0,7473 | 0,7647 | 0,7559 | — |
| Non-contextual | XGBoost | Tuned | 0,40 | 0,9210 | 0,8480 | 0,7980 | 0,8222 | 0,8242 ± 0,0048 |
| Contextual | Logistic Regression | Baseline | 0,1659 | 0,8705 | 0,2686 | 0,3501 | 0,3039 | — |
| Contextual | Logistic Regression | Tuned | 0,65 | 0,8677 | 0,2647 | 0,3588 | 0,3046 | 0,3250 ± 0,0147 |
| Contextual | XGBoost | Baseline | 0,3062 | 0,9606 | 0,8147 | 0,6635 | 0,7313 | — |
| Contextual | XGBoost | Tuned | 0,30 | 0,9553 | 0,7898 | 0,6089 | 0,6877 | 0,7030 ± 0,0083 |

Đối chiếu F1 test trong snapshot lịch sử 10-feature: non-contextual baseline/tuned LR là 0,5868/0,5911; XGBoost là 0,7561/0,8181. Contextual baseline/tuned LR là 0,3046/0,2980; XGBoost là 0,7134/0,6851. Các con số này không so trực tiếp với kết quả 5-feature mới vì dataset contextual đã được cập nhật. Không diễn giải chênh lệch nhỏ trên các snapshot khác nhau là cải thiện chắc chắn hay bằng chứng feature bị bỏ không hữu ích.

Kết quả, cấu hình, CV, dự đoán test và model được lưu riêng để không ghi đè các thí nghiệm 10 feature trong `Data/model_results/five_feature_models/`: `test_summary.tsv`; thư mục `noncontextual/baseline`, `noncontextual/tuned`, `contextual/baseline`, `contextual/tuned`. Các file `metrics_by_context.tsv`/`test_metrics_by_context.tsv` cung cấp kết quả theo cell line cho nhánh contextual.

### 8.6. Kết quả 5-feature trên snapshot mới nhất

Chạy lại `15_run_five_feature_models.py` sau khi rebuild contextual dataset. Các kết quả dưới đây dùng các split hiện tại, feature và ngưỡng được chọn riêng trên validation (baseline) hoặc CV trên train (tuned). Test đã được quan sát trong các lần phân tích trước, nên đây không phải ước lượng holdout độc lập.

| Dữ liệu | Mô hình | Giai đoạn | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | Average Precision |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| Non-contextual | LR | Baseline | 0,6066 | 0,7796 | 0,5140 | 0,6760 | 0,5840 | 0,8148 | 0,5683 |
| Non-contextual | LR | Tuned | 0,35 | 0,7978 | 0,5497 | 0,6442 | 0,5932 | 0,8179 | 0,5905 |
| Non-contextual | XGBoost | Baseline | 0,6343 | 0,8889 | 0,7551 | 0,7611 | 0,7581 | 0,9269 | 0,8372 |
| Non-contextual | XGBoost | Tuned | 0,40 | 0,9217 | 0,8471 | 0,8029 | 0,8244 | 0,9550 | 0,9049 |
| Contextual | LR | Baseline | 0,1661 | 0,8755 | 0,3005 | 0,3510 | 0,3238 | 0,7059 | 0,2631 |
| Contextual | LR | Tuned | 0,65 | 0,8785 | 0,3075 | 0,3443 | 0,3249 | 0,7085 | 0,2611 |
| Contextual | XGBoost | Baseline | 0,2914 | 0,9607 | 0,8306 | 0,6742 | 0,7443 | 0,9410 | 0,8018 |
| Contextual | XGBoost | Tuned | 0,25 | 0,9531 | 0,7635 | 0,6482 | 0,7012 | 0,9333 | 0,7702 |

Test contextual có 31.263 mẫu, gồm 2.655 SL và 28.608 NONSL. 16/22 model test chỉ có một lớp; K-562 và JURKAT chiếm 21.964/31.263 mẫu (70,3%). Vì vậy accuracy tổng và các điểm theo từng context cần được đọc cùng số lượng từng lớp; ROC-AUC/AP không được xác định khi context chỉ có một lớp.

### 8.7. Sensitivity, cold-start và phân tích lỗi

Các script `18`–`22` bổ sung những phép kiểm tra còn thiếu; tất cả đều tái sử dụng các split/nhãn hiện có và mang tính thăm dò.

| Phân tích | Kết quả chính |
|---|---|
| Lọc nguồn nhãn (`18`) | Test subset còn 18.266 cặp. LR đạt F1 0,4967 / ROC-AUC 0,8137 / AP 0,4314; XGBoost đạt 0,7877 / 0,9434 / 0,8550. Whitelist screen là một sensitivity policy, không khẳng định mọi nhãn được giữ đều là gold standard. |
| Cold-start gene CV2 (`19`) | OOF với threshold cố định 0,5: LR F1 0,5819, AP 0,5377; XGBoost F1 0,6365, AP 0,7209. Mỗi mẫu test có một gene chưa thấy trong train. |
| Cold-start gene CV3 (`19`) | OOF với threshold 0,5: LR F1 0,5918, AP 0,5568; XGBoost F1 0,5727, AP 0,6000. Cả hai gene của cặp test đều chưa xuất hiện trong train. |
| Cold-context (`20`) | Chỉ 4/22 context có ít nhất 50 mẫu mỗi lớp. Macro XGBoost context-only đạt F1 0,1099 / ROC-AUC 0,6160 / AP 0,2670; strict context+pair-disjoint đạt 0,1162 / 0,5084 / 0,2161. Z-score trong context không cải thiện nhất quán. |
| MLP không graph (`21`) | Trên non-contextual 5-feature, test F1 0,6331 / ROC-AUC 0,8579 / AP 0,6601; so với XGBoost 5-feature tuned F1 0,8244 / AP 0,9049. Đây là baseline NN không đồ thị, chưa phải ablation graph-edge hoàn toàn đồng nhất. |
| Phân tích lỗi (`22`) | Với XGBoost tuned 5-feature, non-contextual error rate theo STRING score: không có cạnh 6,22% (n=14.603), 0–0,7 là 12,23% (n=4.458), 0,7–0,9 là 15,53% (n=483), 0,9–1,0 là 7,90% (n=835). Ví dụ `MRPL13–MRPS5` có score 0,993 nhưng nhãn train là NONSL. Các bin có tỷ lệ lớp khác nhau; không suy ra STRING gây lỗi hay có tác động nhân quả. |

CV2/CV3 không dùng ngưỡng tối ưu trên test; ngưỡng 0,5 được cố định. Cold-context cũng dùng threshold 0,5 và macro trung bình không trọng số qua bốn context đủ hai lớp. Các phép đo này không khắc phục được test set đã được xem nhiều lần; chúng chỉ bộc lộ mức độ suy giảm khi loại bỏ khả năng dựa vào gene/cặp/context đã gặp. `22_error_analysis.py` cũng xuất thống kê theo nguồn, cell line và gene; so sánh error rate theo source không có ý nghĩa nếu không xét phân bố lớp, vì một số nguồn gần như chỉ chứa một nhãn. Mô hình hiện vẫn thiếu mutation/CNV, paralog similarity, GO/pathway similarity làm pair features, mutual exclusivity và validation perturbation độc lập.

## 9. Graph Neural Network (GCN): baseline và tuning

Chạy thử nghiệm non-contextual và contextual bằng cùng các split hiện có:

```powershell
python -m pip install -r requirements-gnn.txt
python .\16_run_gnn_models.py
python .\17_tune_gnn_models.py
```

Runner thứ nhất giữ lại baseline GNN cố định; runner thứ hai thực hiện tuning riêng. Tuning chỉ dùng train và không thay đổi split dữ liệu.

### Đồ thị, node features và pair readout

- Mỗi gene Entrez là một node. Cạnh không hướng lấy từ STRING v12.5 sau ánh xạ alias `Ensembl_HGNC_entrez_id`; giữ cạnh có `combined_score >= 700`, đặt trọng số bằng score chia 1000. STRING là liên kết chức năng, không nhất thiết là tương tác vật lý trực tiếp.
- Đồ thị hiện có 11.828 node và 172.368 cạnh vô hướng. Ngưỡng đồ thị được cố định độc lập với nhãn SL; không thêm nhãn hoặc cạnh SL vào adjacency. Thêm self-loop và chuẩn hóa đối xứng \(D^{-1/2}(A+I)D^{-1/2}\).
- Non-contextual dùng 4 node features: median CRISPR, median expression, tỷ lệ thiếu CRISPR và log1p bậc STRING có trọng số. Cờ thiếu expression bị bỏ vì bằng 0 ở toàn bộ dữ liệu.
- Contextual dùng đúng CRISPR effect và expression của từng ModelID, cờ thiếu CRISPR và log1p bậc STRING; các node features được chuẩn hóa trên node xuất hiện trong train. Cờ thiếu expression bị bỏ vì không có giá trị thiếu expression trong dữ liệu đã xử lý. Các context dùng chung một mô hình, không tạo classifier riêng cho từng cell line.
- Hai tầng GCN có hidden dimension 32 và dropout 0,3. Với cặp không thứ tự \(\{A,B\}\), pair head nhận `[h_A + h_B, |h_A - h_B|, h_A * h_B]` cùng STRING score và cờ cạnh trực tiếp; do đó đổi thứ tự A/B không đổi dự đoán và không làm mất tín hiệu STRING riêng của cặp.

### Huấn luyện và chọn mô hình

- Dùng Adam (learning rate 0,01; weight decay \(5\times10^{-4}\)) và binary cross-entropy với `pos_weight = số NONSL train / số SL train`.
- Baseline code hiện tại: hidden dimension 32, dropout 0,3, learning rate 0,01, weight decay \(5\times10^{-4}\). Tối đa 600 epoch; early stopping chỉ bắt đầu sau warm-up 20 epoch, patience 25 theo Average Precision validation; lưu riêng `best_epoch` và `stopping_epoch`.
- Tuned code hiện tại: thử 5 cấu hình xác định trước gồm baseline và các biến thể hidden dimension 16/64, dropout 0,5 và learning rate 0,003. Mỗi cấu hình chạy 5 fold và 19 threshold (0,05–0,95, bước 0,05); tối đa 600 epoch với cùng warm-up/early stopping. Chọn mean F1 qua fold cao nhất; phá hòa bằng std thấp hơn rồi thứ tự cấu hình.
- Non-contextual tuning dùng StratifiedKFold; contextual tuning dùng StratifiedGroupKFold nhóm theo `pair_id`, để tất cả context của cùng cặp ở cùng fold. Node-feature scaler được fit riêng theo các node endpoint của training fold.
- Cấu hình GNN thắng được refit trên toàn bộ train; số epoch là median best epoch của 5 fold. Threshold được chọn trong CV. Validation/test không tham gia chọn siêu tham số; test chỉ chấm sau khi refit.
- Seed là 42; chạy CPU. Non-contextual và contextual giữ nguyên split train/validation/test đã có; split contextual group-disjoint theo `pair_id`.

**Phân biệt feature:** GNN nhận 4 đặc trưng ở cấp node, truyền thông tin trên STRING, rồi đọc ra cặp với hai STRING features trực tiếp; LR/XGBoost nhận 10 hoặc 5 đặc trưng ở cấp cặp gene. Vì vậy so sánh GNN với classifier tabular không phải ablation chỉ riêng tác động của graph.

Pair head hiện có tín hiệu STRING trực tiếp của cặp, nhưng GCN chưa có skip/residual connection riêng từ raw node input tới embedding cuối. Pair MLP ở mục 8.7 cũng không phải đối chứng đồng nhất với GCN vì dùng feature theo cặp thay vì node features; cần thiết kế ablation có kiểm soát nếu muốn kết luận tác động riêng của graph.

Đánh giá là **transductive theo gene**: STRING graph và node features của các gene trong tập đánh giá có sẵn khi lan truyền thông tin, nhưng không có nhãn SL/NONSL của test trong graph. Vì vậy đây không phải đánh giá cold-start cho gene chưa từng thấy. Test split đã được dùng trong các báo cáo trước; nhãn NONSL là nhãn theo nguồn/quy tắc dựng tập, không phải khẳng định cặp âm tính ở mọi bối cảnh. Kết quả cần được xem là thăm dò chứ không phải xác nhận thực nghiệm độc lập.

### Kết quả thực nghiệm

> **Các bảng GNN dưới đây là kết quả lịch sử của code cũ** (5 node features, không đưa STRING score/cờ cạnh của cặp trực tiếp vào pair head, giới hạn 100 epoch và contextual snapshot 21 model). Chúng không phải kết quả của kiến trúc/thiết lập hiện tại. Code hiện đã bỏ feature hằng, thêm pair-level STRING features, warm-up và patience hợp lý hơn, tăng giới hạn lên 600 epoch.

Kết quả baseline và tuned lịch sử trên test split cũ:

| Dữ liệu | Giai đoạn | Cấu hình GCN | F1-CV | Threshold | Accuracy | Precision | Recall | F1 test | ROC-AUC | Average Precision |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Non-contextual | Baseline | hidden 32, dropout 0,3 | — | 0,6178 | 0,8611 | 0,6932 | 0,7053 | 0,6992 | 0,8956 | 0,7672 |
| Non-contextual | Tuned | hidden 64, dropout 0,3, lr 0,01 | 0,7123 ± 0,0090 | 0,55 | 0,8536 | 0,6546 | 0,7626 | 0,7045 | 0,9003 | 0,7897 |
| Contextual | Baseline | hidden 32, dropout 0,3 | — | 0,7832 | 0,9347 | 0,6206 | 0,4930 | 0,5495 | 0,8587 | 0,5324 |
| Contextual | Tuned | hidden 64, dropout 0,3, lr 0,01 | 0,5635 ± 0,0071 | 0,80 | 0,9392 | 0,6667 | 0,4954 | 0,5684 | 0,8660 | 0,5568 |

Confusion matrix lịch sử theo thứ tự `(TN, FP, FN, TP)`: non-contextual baseline `(14.260, 1.456, 1.374, 3.289)`, tuned `(13.840, 1.876, 1.107, 3.556)`; contextual baseline `(27.821, 757, 1.273, 1.238)`, tuned `(27.956, 622, 1.267, 1.244)`. Các lần refit chạm giới hạn 100 epoch ở code cũ. Contextual test snapshot cũ có 8,1% SL nên accuracy cao không đủ mô tả khả năng nhận diện SL; cần đọc precision, recall, F1 và Average Precision cùng nhau.

Các điểm GNN trên chỉ lưu để đối chiếu lịch sử. Chúng không được so trực tiếp với 5-feature XGBoost ở mục 8.6 vì code, số node features, pair-level STRING input, số epoch và contextual snapshot đều khác.

### Baseline code mới nhất

Đã chạy `16_run_gnn_models.py` với kiến trúc hiện tại trên non-contextual: best/stopping epoch đều chạm giới hạn 600; validation AP là 0,8713. Test đạt F1 0,7843, ROC-AUC 0,9373, AP 0,8610 tại threshold 0,6401. Vì validation AP vẫn tăng ở epoch cuối, đây là checkpoint tốt nhất trong giới hạn thử chứ chưa chứng minh đã hội tụ.

Nhánh contextual của lần chạy mới bị dừng trong quá trình huấn luyện (log đạt khoảng epoch 95) do thời gian chạy lớn; không có metrics test mới. File metrics contextual hiện còn thuộc snapshot/kiến trúc cũ và đã được đánh dấu lịch sử ở trên. Tuning GNN 5-fold cũng chưa được chạy lại trên kiến trúc mới. Vì thế không đưa điểm GNN contextual/tuned cũ làm kết quả hiện tại.

Ở phân tích contextual theo cell line, ROC-AUC và Average Precision không xác định nếu test của cell line chỉ có một lớp; các giá trị đó để trống thay vì báo số giả. Xem `test_metrics_by_context.tsv` để biết số mẫu và số nhãn của từng ModelID.

### Đầu ra

Kết quả nằm trong `Data/model_results/gnn/`:

- `summary.tsv`: bảng tổng hợp hai bài toán.
- `tuned_summary.tsv`: kết quả tuned của hai bài toán.
- `shared/graph_metadata.json`, `shared/string_graph.npz`, `shared/node_index.tsv`: đồ thị và ánh xạ node dùng chung.
- `noncontextual/baseline/`, `contextual/baseline/`: baseline metrics, lịch sử, checkpoint, metadata và dự đoán test.
- `noncontextual/tuned/`, `contextual/tuned/`: `cv_results.tsv`, `fold_metrics.tsv`, cấu hình thắng, test metrics, checkpoint và dự đoán; contextual còn có metrics theo ModelID.
- `17_tune_gnn_models.py` không ghi đè các đầu ra baseline.
- `requirements-gnn.txt`: phiên bản PyTorch dùng cho runner. Unit tests: `python -m unittest discover -s tests -v`.
