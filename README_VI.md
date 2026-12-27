# Tách tín hiệu QPSK trong MIMO-OFDM bằng tối ưu có ràng buộc hộp và tối ưu bền vững

Phan Anh Minh · ELEC5130

[README tiếng Anh và lệnh chạy đầy đủ](README.md) · [Thiết kế thực nghiệm](PROJECT_SETUP.md) · [Dữ liệu Bảng 2](results/paper/input_frame_solutions.csv)

## Phần kế thừa và đóng góp

Bài làm triển khai lại Box-RLS, phép chiếu gradient lên hộp và bình phương tối thiểu bền vững. Các đường BER được mô phỏng cho hệ QPSK 2 phát, 4 thu với kênh ước lượng từ pilot. Bài không tái tạo các đường tiệm cận M-PAM của nghiên cứu gốc.

Phần mở rộng giữ nguyên tín hiệu thu, ước lượng kênh, hệ số điều chuẩn và miền hộp khi thay đổi bán kính bất định. Hai nghiệm được chấm bằng cùng hàm chi phí robust tại cùng bán kính. Sau đó ta so sánh dấu từng tọa độ với bit phát để tính BER.

## Kiểm tra kết quả chính

Từ thư mục gốc của repo, dùng Python 3.11 để chạy lệnh sau. Chỉ cần thư viện chuẩn.

    python scripts/verify_archive.py

Lệnh này kiểm tra mã nguồn, cấu hình chính và log, rồi tính lại BER từ 33.600 bản ghi chính và 6.144 bản ghi với seed mới. Mỗi bản ghi ứng với một bộ thu trên một frame.

Trong [bảng chính](results/final_study/summary.csv), tại Rayleigh 10 dB, Box-PGD có 2.017 lỗi so với 2.450 của LMMSE trên cùng 153.600 bit. Robust95 giảm giá trị trung bình của cùng hàm mục tiêu từ 2,7986 xuống 2,5118 nhưng có 5.630 lỗi. ML16 với kênh ước lượng có 1.579 lỗi, thấp nhất trong bốn bộ thu này. Ở TDL-D 0 dB, bán kính nhỏ hơn (0,25 lần bán kính tham chiếu) cho BER thấp hơn Box-PGD trong hai lượt thử.

## Mở rộng từ 2 đến 8 anten phát, Bảng 8

Dùng môi trường mô phỏng đầy đủ bên dưới. Để chạy lại, chọn thư mục đầu ra mới.

    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
    python scripts/run_antenna_scaling.py --jobs 4 --output reproduced/antenna_scaling

Lần đo trên Linux thêm `--timing-cpu 7` để gắn tiến trình đo vào CPU logic số 7. Có thể bỏ tùy chọn này khi chạy trên máy khác. Lấy trung vị 9 lần đo sau khi khởi động, mỗi lần dùng 384 vector trên một lõi. Mẫu BER dùng 384 frame ở mỗi kích thước. Mỗi frame có 14 ký hiệu, trong đó số pilot bằng số anten phát. Tại 8 × 16, tổng số bit là 589.824 cho mỗi bộ thu.

Xem [bảng kết quả](results/antenna_scaling/summary.csv), [252 phép đo thời gian](results/antenna_scaling/benchmark_runs.csv) và [21 chênh lệch BER ghép cặp](results/antenna_scaling/simultaneous.csv). Mốc Box-PGD chạy nhanh hơn vét cạn là 6 × 12 trong thiết lập này. Ở 8 × 16, tỷ số trung vị thời gian ML chia cho Box-PGD xấp xỉ 29. Vét cạn vẫn có BER thấp nhất trong bốn phương pháp, LMMSE chạy nhanh nhất.

## Chạy thử trên một frame

```sh
python -m pip install numpy==2.4.6 scipy==1.17.1 clarabel==0.11.1
python scripts/demo_qp.py --solve
```

Với seed 7101, frame 0 ở Rayleigh 10 dB, Clipped LMMSE có 17 lỗi, Box-PGD có 12 lỗi và Robust95 có 60 lỗi trên 768 bit. Bảng 2 trong báo cáo dùng đúng frame này. Chạy `python scripts/explain_frame.py` để xem năm bit Box-PGD sửa được.

Bảng terminal dùng nghiệm Robust95 đã lưu. Với `--solve`, chương trình giải lại bằng Clarabel, kiểm tra chi phí, dấu và các vector bằng 0 rồi in kết quả mới ở dòng cuối. Chi phí 2,428949705… làm tròn trực tiếp đến bốn chữ số thập phân là 2,4289 và đến sáu chữ số là 2,428950. Nếu chỉ cài NumPy, chạy `python scripts/demo_qp.py` để tính lại PGD và đối chiếu nghiệm robust đã lưu.

## Chạy mô phỏng và dựng lại hình

Trong môi trường Python 3.11, chạy các lệnh sau trên Linux.

```sh
python -m pip install -r requirements-final.txt
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m pytest -q
python scripts/run_final_study.py --smoke --jobs 2 --output reproduced/smoke
python scripts/analyze_final_study.py --results reproduced/smoke
python scripts/analyze_paper.py --output reproduced/paper
python scripts/plot_snr.py --output reproduced/paper/snr.svg
python scripts/plot_box_geometry.py --output reproduced/paper
python scripts/create_paper_inputs.py --output reproduced/paper
```

Lượt thử dùng 5 điều kiện và 20 frame để kiểm tra quy trình. Bốn lệnh cuối dùng dữ liệu gốc để dựng lại phân tích và hình. Kết quả mới nằm trong `reproduced/`. Các giá trị dấu phẩy động có thể chênh nhẹ khi thay đổi môi trường chạy. Đối chiếu số lỗi nguyên của từng phương pháp và phiên bản thư viện trước khi so sánh chi phí.

Xem [README.md](README.md) để chạy đủ 21 điều kiện, hai điều kiện với seed mới, kiểm tra kết quả theo từng frame và dựng lại cảnh phố.

## Đối chứng CSI ở Rayleigh 10 dB, Bảng 6 và 7

Chạy `python scripts/run_csi_control.py --output reproduced/csi_control` trong môi trường đầy đủ. Mỗi bộ thu dùng cùng pilot của một tone và một vector dữ liệu. Nhóm conditional biết thêm phân bố Rayleigh. Dùng 384 frame mới với seed 10101–10106, tách khỏi lượt kiểm tra 9101–9106. [Tổng hợp](results/csi_control/summary.json) và [bảy chênh lệch BER ghép cặp](results/csi_control/simultaneous.csv) dùng 20.000 lượt bootstrap theo frame.

Khi đã dùng cùng mô hình CSI, thêm hộp giảm 481 lỗi trên 294.912 bit. Robust95 giảm cận chi phí nhưng làm tăng chi phí tính tại kênh thật. Bán kính phủ 5.844/6.144 ma trận theo tone và 171/384 frame trọn vẹn. Lệnh `python scripts/verify_archive.py` tính lại các tổng từ dữ liệu từng frame.

## Dữ liệu kèm theo

- [Thí nghiệm chính](results/final_study/) dùng seed 7101–7105. [Lượt kiểm tra](results/paper/validation/) dùng seed 9101–9106 tại Rayleigh 10 dB và TDL-D 0 dB.
- [Phân tích](results/paper/) chứa các khoảng tin cậy, dữ liệu đầu vào của một frame, đồ thị và [đối chiếu hai lần chạy](results/paper/environment_rerun.json).
- Ví dụ tùy chọn về [cảnh phố Sionna RT](results/street/street.png) và [kết quả ba vị trí thu](results/street/sites.csv) dùng cùng SNR chuẩn hóa để so sánh ảnh hưởng của hình học kênh.
