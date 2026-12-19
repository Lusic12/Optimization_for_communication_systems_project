# So sánh bộ thu Box-PGD và minimax trên Sionna

Phan Anh Minh · ELEC5130

[README tiếng Anh và lệnh chạy đầy đủ](README.md) · [Giải thích phương pháp và ví dụ](EXPLAIN_VI.md) · [Thiết kế thực nghiệm](PROJECT_SETUP.md) · [Demo offline](DEMO_CONVEX.html) · [Notebook](DEMO_CONVEX.ipynb)

## Phần kế thừa và đóng góp

Bài làm triển khai lại Box-RLS, phép chiếu gradient lên hộp và bình phương tối thiểu bền vững. Các đường BER được mô phỏng cho hệ QPSK 2 phát, 4 thu với kênh ước lượng từ pilot. Bài không tái tạo các đường tiệm cận M-PAM của nghiên cứu gốc.

Phần mở rộng giữ nguyên tín hiệu thu, ước lượng kênh, hệ số điều chuẩn và miền hộp khi thay đổi bán kính bất định. Hai nghiệm được chấm bằng cùng hàm chi phí robust tại cùng bán kính. Sau đó ta so sánh dấu từng tọa độ với bit phát để tính BER.

## Kiểm tra kết quả chính

Từ thư mục gốc của repo, dùng Python 3.11 để chạy lệnh sau. Chỉ cần thư viện chuẩn.

    python scripts/verify_archive.py

Lệnh này kiểm tra mã nguồn, cấu hình chính và log, rồi tính lại BER từ 33.600 bản ghi chính và 6.144 bản ghi với seed mới. Mỗi bản ghi ứng với một bộ thu trên một frame.

Trong [bảng chính](results/final_study/summary.csv), tại Rayleigh 10 dB, Box-PGD có 2.017 lỗi so với 2.450 của LMMSE trên cùng 153.600 bit. Robust95 giảm giá trị trung bình của cùng hàm mục tiêu từ 2,7986 xuống 2,5118 nhưng có 5.630 lỗi. ML16 với kênh ước lượng có 1.579 lỗi, thấp nhất trong bốn bộ thu này. Ở TDL-D 0 dB, bán kính nhỏ hơn (0,25 lần bán kính tham chiếu) cho BER thấp hơn Box-PGD trong hai lượt thử.

## Chạy thử trên một frame

```sh
python -m pip install numpy==2.4.6 scipy==1.17.1 clarabel==0.11.1
python scripts/demo_qp.py --solve
```

Với seed 7101, frame 0, nghiệm Box-PGD có 12 lỗi và Robust95 có 60 lỗi trên 768 bit. Đây là ví dụ đơn lẻ, tách biệt với kết quả trung bình của 200 frame. Chạy không có `--solve` nếu chỉ cài NumPy. [Demo HTML](DEMO_CONVEX.html) và notebook giải thích ví dụ riêng trong phụ lục với seed 12101.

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

## Kiểm tra số học bổ sung

Có thể chạy riêng lệnh sau để đối chiếu bảng tổng hợp với log 1.500 frame Linux trên 15 điều kiện.

    python scripts/check_solution_study.py

Các dòng KKT và duality gap trong demo dùng để đối chiếu nghiệm sau khi chạy PGD. Bộ thu lấy dấu trực tiếp từ ước lượng. Chỉ khi so với bit đã phát mới tính được BER.

## Dữ liệu kèm theo

- [Thí nghiệm chính](results/final_study/) dùng seed 7101–7105. [Lượt kiểm tra](results/paper/validation/) dùng seed 9101–9106 tại Rayleigh 10 dB và TDL-D 0 dB.
- [Phân tích](results/paper/) chứa các khoảng tin cậy, dữ liệu đầu vào của một frame, đồ thị và [đối chiếu hai lần chạy](results/paper/environment_rerun.json).
- [Bốn đồ thị kiểm chứng nghiệm](results/solution_study/solution_figures.pdf) dùng seed 12101–12105. [Bảng số liệu](results/solution_study/summary.csv) tách riêng 15 điều kiện.
- [Cảnh phố Sionna RT](results/street/street.png) và [kết quả ba vị trí thu](results/street/sites.csv) dùng cùng SNR chuẩn hóa để so sánh ảnh hưởng của hình học kênh.
