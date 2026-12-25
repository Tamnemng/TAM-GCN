# TAM-GCN

Nhận dạng hành vi người từ **skeleton 3D + ảnh RGB** trên NW-UCLA và NTU RGB+D 60.
Nhánh skeleton hướng dẫn nhánh ảnh qua cross-modal attention. (Trong khóa luận, mô hình có tên TAM-GCM.)

- [Mô hình](#mô-hình)
- [Cài đặt](#cài-đặt)
- [Dữ liệu](#dữ-liệu)
- [Train và test](#train-và-test)
- [Kiểm tra dữ liệu](#kiểm-tra-dữ-liệu)
- [Cấu trúc repo](#cấu-trúc-repo)
- [Lỗi thường gặp](#lỗi-thường-gặp)

## Mô hình

1. **CTROGC-GCN** (`models/ctrgcn.py`): CTR-GCN thêm Offset Graph Convolution. Được train trước, sau đó đóng băng.
2. **ResNet-50** nhận ảnh ST-ROI: lưới 5×5 gồm 5 bộ phận (đầu, tay trái, tay phải, chân trái, chân phải) tại 5 thời điểm.
3. **Fusion sau `layer2`** (`models/resnet_ctrgcn_ontheflyv18.py`): skeleton tạo channel attention cho 512 kênh ảnh; confidence gate chỉnh mức tin vào skeleton của từng mẫu.

**v18 là bản khớp với kiến trúc trong khóa luận.** Các bản trước được giữ lại để tham khảo.

## Cài đặt

Cần Python 3 và GPU NVIDIA. Cài [PyTorch](https://pytorch.org/get-started/locally/) bản hợp với CUDA trên máy trước, rồi:

```bash
git clone https://github.com/Tamnemng/TAM-GCN.git
cd TAM-GCN
pip install -r requirements.txt
```

Mọi lệnh bên dưới chạy từ thư mục `TAM-GCN`. Lần train fusion đầu tiên cần mạng để tải ResNet-50 pretrained.

## Dữ liệu

Dữ liệu không nằm trong repo. Đặt thư mục `data` **cạnh** `TAM-GCN`:

```
TAM-GCN/
data/
├── nucla/
│   ├── skeleton/<mẫu>/<mẫu>.json     skeleton 3D
│   ├── ucla_fivefs/<mẫu>.png         ảnh ST-ROI 480×480
│   └── frames5/                      5 frame gốc mỗi mẫu, chỉ cần khi muốn cắt lại
└── ntu/
    ├── NTU60_CS_CLEAN.npz            skeleton X-Sub
    ├── NTU60_CV_CLEAN.npz            skeleton X-View
    └── ntu_rgbd_fivefs.zip           ảnh ST-ROI, để nguyên file zip
```

### NW-UCLA

1. Tải [all_sqe.zip](https://www.dropbox.com/s/10pcm4pksjy6mkq/all_sqe.zip?dl=0) (14 MB, nguồn: [CTR-GCN](https://github.com/Uason-Chen/CTR-GCN)).
2. Chạy:

```bash
python tools/data_gen/build_nucla.py --skeleton_zip all_sqe.zip --out ../data/nucla
```

Script đọc 16.8 GB ảnh từ [trang gốc](http://users.eecs.northwestern.edu/~jwa368/my_data.html) theo luồng và cắt ngay, không lưu file nén.
Kết quả chiếm khoảng 2.2 GB. Lần dựng gần nhất mất gần một giờ. Nếu bị ngắt giữa chừng thì phải chạy lại từ đầu.

Chạy đúng sẽ kết thúc bằng `XONG 1484 thiếu 0`. Chi tiết nằm trong `build_log.json`.
Tọa độ để cắt ảnh lấy từ `result/nucla/nwucla_yolo_2d_skeletons.pkl` có sẵn trong repo.

### NTU RGB+D 60

1. Tải skeleton gốc [nturgbd_skeletons_s001_to_s017.zip](https://drive.google.com/file/d/1CUZnBtYwifVXS21yVg62T-vrPVayso5H/view) (5.8 GB, nguồn: [repo của tác giả NTU](https://github.com/shahroudy/NTURGB-D)).
2. Tải ảnh ST-ROI [ntu_rgbd_fivefs.zip](https://drive.google.com/file/d/1NjLSNaJjR-XuSv3MmrQisFJTTg-Vc8ID/view) (13 GB, nguồn: [MMNet](https://github.com/bruceyo/MMNet)) vào `data/ntu/`. Không cần giải nén.
3. Chạy:

```bash
python tools/data_gen/build_ntu_skeleton.py --zip nturgbd_skeletons_s001_to_s017.zip --out ../data/ntu
```

Lệnh tạo cả hai file X-Sub và X-View, mỗi file khoảng 1.6 GB. Thêm `--workers 2` nếu máy ít RAM.

| Split | Train | Test |
|---|---|---|
| X-Sub (CS) | 40.205 | 16.506 |
| X-View (CV) | 37.756 | 18.955 |

Tổng cộng 56.711 mẫu; 169 mẫu không có người bị bỏ và được ghi trong `dropped.txt`.

> **Không dùng file `.npz` tạo từ `gen_ntu_data.py` để train fusion.** File đó không có tên mẫu nên feeder chỉ ghép được theo thứ tự nhãn, có thể gán skeleton với ảnh của video khác. File mới có `name_train`/`name_test` để ghép đúng theo tên.

Dữ liệu NTU chỉ dùng cho nghiên cứu, theo [điều khoản của ROSE Lab](https://rose1.ntu.edu.sg/dataset/actionRecognition/). Không chia sẻ lại công khai.

## Train và test

Tham số trên dòng lệnh được ưu tiên hơn file config, nên không cần sửa đường dẫn trong YAML.

### 1. GCN (có thể bỏ qua)

Repo đã có sẵn weight:

| Dữ liệu | Weight |
|---|---|
| NW-UCLA | `result/nucla/CTROGC-GCN.pt` |
| NTU60 X-Sub | `result/ntu/ntu_gcn_xsub.pt` |
| NTU60 X-View | `result/ntu/ntu_gcn_xview.pt` |

Muốn train lại:

```bash
# NW-UCLA
python main.py recognition -c config/nucla/gcn.yaml --data_path ../data/nucla/skeleton --work_dir ./work_dir/nucla/gcn

# NTU60 X-View. X-Sub: thay bằng NTU60_CS_CLEAN.npz và đổi work_dir
python main.py recognition -c config/ntu/gcn_cv.yaml --data_path ../data/ntu/NTU60_CV_CLEAN.npz --work_dir ./work_dir/ntu/gcn_cv
```

Để dùng weight vừa train cho fusion, sửa `gcn_weights` trong config fusion.

### 2. Fusion v18

```bash
# NW-UCLA
python main.py recognition_onthefly -c config/nucla/resnet_ontheflyv18.yaml --data_path ../data/nucla/skeleton --rgb_path ../data/nucla/ucla_fivefs/

# NTU60 X-Sub
python main.py recognition_onthefly -c config/ntu/resnet_ontheflyv18_CS_A100.yaml --npz_path ../data/ntu/NTU60_CS_CLEAN.npz --rgb_path ../data/ntu/ntu_rgbd_fivefs.zip

# NTU60 X-View
python main.py recognition_onthefly -c config/ntu/resnet_ontheflyv18_CV_A100.yaml --npz_path ../data/ntu/NTU60_CV_CLEAN.npz --rgb_path ../data/ntu/ntu_rgbd_fivefs.zip --work_dir ./work_dir/ntu/v18_CV
```

- `--rgb_path` của NW-UCLA **phải có dấu `/` ở cuối**.
- Config NTU đặt batch 128 cho A100. GPU nhỏ hơn thì giảm cả batch lẫn learning rate theo cùng tỉ lệ, ví dụ `--batch_size 32 --test_batch_size 64 --base_lr 0.005`.
- Weight và log được lưu vào `work_dir`; `best_model.pt` là epoch có điểm cao nhất trên tập test.

### 3. Test một weight fusion

Thêm `--phase test --weights` vào đúng lệnh train:

```bash
python main.py recognition_onthefly -c config/nucla/resnet_ontheflyv18.yaml --data_path ../data/nucla/skeleton --rgb_path ../data/nucla/ucla_fivefs/ --phase test --weights ./work_dir/nucla/resnet_ontheflyv18/best_model.pt
```

### 4. Ensemble v18 + GCN

`score = softmax(fusion) + alpha × softmax(GCN)`

```bash
# NW-UCLA
python ensemble/ensemble_v18.py --dataset nucla --weights ./work_dir/nucla/resnet_ontheflyv18/best_model.pt --data_path ../data/nucla/skeleton --rgb_path ../data/nucla/ucla_fivefs/

# NTU60 X-Sub
python ensemble/ensemble_v18.py --dataset ntu_cs --weights ./work_dir/resnet_ontheflyv18_CS_A100/best_model.pt --npz_path ../data/ntu/NTU60_CS_CLEAN.npz --rgb_path ../data/ntu/ntu_rgbd_fivefs.zip

# NTU60 X-View
python ensemble/ensemble_v18.py --dataset ntu_cv --weights ./work_dir/ntu/v18_CV/best_model.pt --npz_path ../data/ntu/NTU60_CV_CLEAN.npz --rgb_path ../data/ntu/ntu_rgbd_fivefs.zip
```

- `alpha` mặc định là 1.0 cho NW-UCLA và 0.7 cho NTU, như trong khóa luận. Đổi bằng `--alpha`.
- Kết quả nằm trong `results/ensemble_v18_<dataset>/`: `summary.txt`, `per_class.csv` và `scores.npz`.
- `--sweep` in kết quả với nhiều `alpha`, nhưng chọn trên chính tập test nên **chỉ để tham khảo, không dùng làm kết quả báo cáo**.

### Chạy trên Colab

Chép dữ liệu từ Drive vào ổ của Colab trước, vì đọc trực tiếp từ Drive rất chậm. Ví dụ với NTU60 X-Sub (sửa lại đường dẫn Drive của bạn):

```python
from google.colab import drive
drive.mount('/content/drive')
```

```bash
%%bash
mkdir -p /content/data/ntu
cp /content/drive/MyDrive/Data/NTU60_CS_CLEAN.npz /content/drive/MyDrive/Data/ntu_rgbd_fivefs.zip /content/data/ntu/
cd /content && git clone https://github.com/Tamnemng/TAM-GCN.git
cd TAM-GCN && pip install -r requirements.txt
```

Sau đó `%cd /content/TAM-GCN` và chạy lệnh train như trên, thêm `!` ở đầu. Nhớ chép `work_dir` về Drive trước khi phiên Colab kết thúc.

## Kiểm tra dữ liệu

Dùng weight GCN có sẵn (chỉ luồng joint) trên dữ liệu dựng bằng hai script ở trên:

| Dữ liệu | Top-1 |
|---|---|
| NW-UCLA | 94.18% (437/464) |
| NTU60 X-Sub | 89.51% (14.774/16.506) |
| NTU60 X-View | 95.08% (18.022/18.955) |

Trên NTU, `ensemble_v18.py` lấy mẫu frame theo feeder fusion nên điểm GCN lệch nhẹ: 89.64% (X-Sub) và 94.89% (X-View).

Repo chưa có weight fusion v17/v18, nên cần train để có kết quả fusion trên bộ dữ liệu này.

## Cấu trúc repo

| Đường dẫn | Nội dung |
|---|---|
| `main.py` | Điểm chạy chung: `recognition` (GCN hoặc ResNet riêng), `recognition_onthefly` (fusion) |
| `config/` | Config cho `nucla` và `ntu` |
| `models/` | CTR-GCN gốc, CTROGC-GCN, ResNet và các bản fusion |
| `feeder/` | Đọc dữ liệu; `*_fused_ctr_resnet.py` dùng cho fusion |
| `processor/` | Vòng lặp train và test |
| `graph/` | Đồ thị khớp xương của hai bộ dữ liệu |
| `tools/data_gen/build_nucla.py` | Dựng NW-UCLA |
| `tools/data_gen/build_ntu_skeleton.py` | Dựng skeleton NTU60 |
| `tools/data_gen/gen_ntu_data.py` | Bản cũ cho Colab; `build_ntu_skeleton.py` dùng lại các hàm xử lý trong đây |
| `ensemble/ensemble_v18.py` | Ensemble v18 cho cả hai bộ dữ liệu |
| `tools/`, phần còn lại của `ensemble/` | Vẽ attention, thử nhiễu và ensemble cho các bản cũ |
| `result/` | Weight có sẵn |

Những phần chưa hỗ trợ v18:

- `ensemble/ensemble_onthefly_ctrgcn.py` chỉ hỗ trợ v0, v2 và v7–v10. Với v18, dùng `ensemble/ensemble_v18.py`.
- `tools/evaluate_ntu_v17.py` chỉ dùng cho v17.
- `tools/gen_ucla_stroi.py` là script cũ, dùng chỉ số khớp COCO nên cắt sai bộ phận với file pose trong repo. Hãy dùng `build_nucla.py`.

## Lỗi thường gặp

| Hiện tượng | Cách xử lý |
|---|---|
| `Error loading base STROI image` | Sai `--rgb_path` hoặc thiếu dấu `/` ở cuối. Phải sửa ngay, vì chương trình vẫn chạy tiếp với ảnh đen |
| `WARNING: npz has no sample names` | Đang dùng `.npz` cũ, hãy dựng lại bằng `build_ntu_skeleton.py` |
| `CUDA out of memory` | Giảm `--batch_size` và `--test_batch_size` |
| Hết RAM khi nạp NTU | Cần khoảng 10 GB chỉ cho skeleton, hãy dùng máy nhiều RAM hơn |
| Lỗi DataLoader worker | Thử `--num_worker 0` |

## Nguồn tham khảo

[CTR-GCN](https://github.com/Uason-Chen/CTR-GCN) · [MMNet](https://github.com/bruceyo/MMNet) · [NTU RGB+D](https://github.com/shahroudy/NTURGB-D) · [Northwestern-UCLA](http://users.eecs.northwestern.edu/~jwa368/my_data.html)
