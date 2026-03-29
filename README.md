# Đồ án Cuối kỳ Môn Học Máy học (CSC14005)
## Tái tạo Thí nghiệm từ "Positional Description Matters for Transformers Arithmetic"

*Thành viên nhóm:*
*   Trần Hữu Lượng - 23127415
*   Nguyễn Công Toàn - 23127500

---
## LƯU Ý QUAN TRỌNG VỀ DỮ LIỆU & MÔ HÌNH (DATASETS & PRE-TRAINED MODELS)
**Do giới hạn dung lượng lưu trữ của GitHub (tối đa 100MB/file), toàn bộ các thư mục nặng bao gồm Tập dữ liệu (`data/`) và Trọng số mô hình đã huấn luyện (`models/`, `checkpoints/`) KHÔNG được tải lên repository này.**

Để có thể chạy lại mã nguồn, đánh giá mô hình hoặc trực quan hóa kết quả, vui lòng tải toàn bộ tài nguyên trên tại Google Drive công khai của nhóm:

🔗 **[https://drive.google.com/drive/folders/1mFbxaeV__ntd-WFhAYB7TYdATNCT8qdx?usp=drive_link]**

*(Lưu ý: Sau khi tải về, vui lòng đặt các thư mục `data/`, `models/`, `checkpoints/`, `results/` vào cùng thư mục gốc chứa các file `.ipynb` để mã nguồn hoạt động chính xác).*

## 1. Giới thiệu Tổng quan

Repository này chứa mã nguồn và các tài nguyên để tái tạo lại các thí nghiệm cốt lõi trong bài báo khoa học "Positional Description Matters for Transformers Arithmetic". Cụ thể, project tập trung vào *Section 2: Large Number Multiplication*, nhằm kiểm chứng hiệu quả của các kỹ thuật định dạng dữ liệu trong việc cải thiện khả năng thực hiện phép nhân số lớn của mô hình Transformer (GPT-2 nhỏ).

Mục tiêu chính là cài đặt và huấn luyện các mô hình trên 3 định dạng dữ liệu khác nhau và so sánh kết quả độ chính xác với các kết quả được báo cáo trong *Bảng 2* và *Bảng 4* của bài báo gốc.

## 2. Cấu trúc Thư mục
```text
├── data/               # Chứa tập dữ liệu thô và dữ liệu đã tiền xử lý
├── models/             # Chứa các mô hình đã được huấn luyện xong, sẵn sàng để đánh giá
├── checkpoints/        # Lưu lại tiến độ huấn luyện, cho phép phục hồi/tiếp tục chạy mô hình từ vị trí cũ nếu chẳng may gặp sự cố hoặc bị ngắt quãng.
├── results/            # Chứa kết quả thực nghiệm: biểu đồ, bảng chỉ số, file log
├── 1_generate_data.ipynb  # Bước 1: Thu thập, tạo và tiền xử lý dữ liệu
├── 2_train.ipynb          # Bước 2: Thiết lập thông số và huấn luyện mô hình
├── 3_evaluate.ipynb       # Bước 3: Đánh giá mô hình trên tập Test (Accuracy, F1...)
├── 4_visualize.ipynb      # Bước 4: Trực quan hóa kết quả so sánh với bài báo gốc
└── README.md              # Tài liệu hướng dẫn này
```
## 3. Hướng dẫn Cài đặt Môi trường

Dự án được thực thi trên môi trường Google Colab. Để chuẩn bị môi trường, vui lòng thực hiện:

1.  *Kết nối Google Drive:*
    
    Dữ liệu được cấu hình tại thư mục dự án: 
    /content/drive/My Drive/ML_Project_8495
    

2.  *Cài đặt thư viện: Chạy lệnh sau trong Notebook để cài đặt các gói cần thiết:*
    
    pip install transformers accelerate datasets torch torchvision numpy matplotlib seaborn
    
    Lưu ý: Đảm bảo bạn có cài đặt PyTorch với phiên bản hỗ trợ CUDA nếu bạn muốn huấn luyện trên GPU.

## 4. Hướng dẫn Tái tạo Thí nghiệm

Quy trình thực hiện được chia làm 4 giai đoạn tương ứng với các file Notebook:

### Bước 1: Tạo Dữ liệu (1_generate_data.ipynb)
Chạy Notebook này để tạo bộ dữ liệu nhân số lớn với n = 5chữ số:

1. Dữ liệu Train: 300,000 mẫu cho mỗi định dạng (basic, padded, padded_reversed).

2. Dữ liệu Test: 100 mẫu cho mỗi cặp số (từ 1d x 1d đến 5d x 5d).
3. Định dạng Reversed: Kỹ thuật đảo ngược chuỗi kết quả (ví dụ: 12 * 34 # 804) giúp mô hình Transformer học tốt hơn cơ chế lan truyền số dư.

### Bước 2: Huấn luyện mô hình (2_train.ipynb)

Sử dụng thư viện transformers của Hugging Face để fine-tune GPT-2:

1. Huấn luyện 3 mô hình riêng biệt tương ứng với 3 định dạng dữ liệu trong 10 epochs.

2. Sử dụng hàm resume_training để huấn luyện thêm 5 epochs (tổng cộng 15 epochs) cho định dạng padded_reversed nhằm đạt độ hội tụ tối ưu nhất.

### Bước 3: Đánh giá mô hình (3_evaluate.ipynb)

Đánh giá độ chính xác của từng mô hình trên tập Test:

1. Mô hình thực hiện giải mã (decode) kết quả từ dấu phân tách #.

2. Kết quả trả về là ma trận độ chính xác 5×5. Các file kết quả được lưu vào thư mục results/ dưới định dạng .npy.

### Bước 4: Trực quan hóa (4_visualize.ipynb)
Tổng hợp kết quả cuối cùng:

1. Heatmaps: Trực quan hóa độ chính xác của các định dạng dữ liệu (Tái tạo Bảng 4 của bài báo).

2. Comparison Plot: Biểu đồ cột so sánh hiệu năng giữa phiên bản 10 epochs và 15 epochs để thấy rõ sự cải thiện mạnh mẽ ở các phép nhân số lớn.
