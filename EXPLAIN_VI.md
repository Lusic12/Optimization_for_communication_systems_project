# Từ tín hiệu thu đến bốn bit

**Câu hỏi nghiên cứu** — Khi giảm chi phí của bộ thu, ta có đọc đúng nhiều bit hơn không?

## 1. Máy thu biết gì?

Hai anten phát hai symbol QPSK. Bốn anten thu quan sát bốn hỗn hợp $y$. Máy thu dùng pilot để ước lượng ma trận kênh $A$ và tìm hai symbol $z$ sao cho $Az$ gần $y$. Mỗi phần thực hoặc phần ảo âm cho bit 1, còn lại cho bit 0. Bit phát thật dùng để chấm sau khi đã quyết định.

## 2. Vì sao bài toán lồi?

Box-RLS cực tiểu hóa

$$f(z)=\tfrac12\|y-Az\|_2^2+\tfrac{\lambda}{2}\|z\|_2^2.$$

Hạng đầu đo mức khớp với tín hiệu thu. Hạng sau phạt năng lượng của nghiệm. Ta cho bốn tọa độ thực nhận mọi giá trị từ $-1/\sqrt2$ đến $1/\sqrt2$. Đoạn nối hai điểm trong hộp vẫn thuộc hộp.

Với ma trận kênh dạng thực $C$, Hessian là $Q=C^TC+\lambda I$. Vì $\lambda>0$, với mọi $d\ne0$ ta có $d^TQd=\|Cd\|^2+\lambda\|d\|^2>0$. Hàm mục tiêu cong lên theo mọi hướng và có một nghiệm tối ưu duy nhất trong hộp.

## 3. Kẹp một lần và Box-PGD khác nhau thế nào?

LMMSE cho nghiệm tự do. Kẹp từng tọa độ vào hộp giữ nguyên dấu. PGD lặp hai bước, đi ngược gradient rồi kẹp về hộp. Mỗi lần cập nhật một tọa độ có thể ảnh hưởng đến các tọa độ khác vì hai tín hiệu trộn vào nhau.

Ví dụ trong [notebook](DEMO_CONVEX.ipynb) dùng Rayleigh 10 dB, seed 7101, frame 0. Đếm symbol dữ liệu và tone từ 0 sau hai pilot. Ở ô (3, 3), phần ảo của luồng thứ hai sau khi kẹp là +0,0079, tương ứng bit 0. Box-PGD cho −0,2334, tương ứng bit 1, trùng bit phát. Chi phí giảm từ 0,5214 xuống 0,4665.

## 4. Vì sao Robust95 có thể làm BER tăng?

Phần mở rộng giữ nguyên tín hiệu thu, kênh ước lượng, hệ số điều chuẩn và hộp, rồi thay đổi bán kính sai số kênh $\varepsilon$. Cả hai nghiệm được chấm bằng cùng hàm

$$\Phi_\varepsilon(z)=(\|y-Az\|_2+\varepsilon\|z\|_2)^2+\lambda\|z\|_2^2.$$

Khi $\varepsilon=0$, ta có $\Phi_0=2f$ nên nghiệm trùng với Box-RLS. Khi bán kính lớn, bộ thu phạt mạnh các nghiệm có độ lớn cao. Mức 95% là độ phủ mục tiêu của sai số kênh trên một tone.

Ở ô (0, 4), bán kính 0,8108 vượt ngưỡng $\|A^Hy\|/\|y\|=0,7440$. Robust95 trả về hai symbol bằng 0. Chi phí giảm từ 2,5477 xuống 1,5612 nhưng bộ thu đọc cả bốn bit thành 0 và sai một bit. Box-PGD đọc đúng cả bốn.

## 5. Đọc hai bảng kết quả

| Rayleigh 10 dB | LMMSE | Box-PGD | Robust95 | ML16 |
|---|---:|---:|---:|---:|
| Bảng 2, lỗi trên 768 bit của frame mẫu | 17 | 12 | 60 | 2 |
| Bảng 3, lỗi trên 153.600 bit của 200 frame | 2.450 | 2.017 | 5.630 | 1.579 |
| BER của 200 frame | 1,595% | 1,313% | 3,665% | 1,028% |

Dùng [kết quả chính](results/final_study/summary.csv) để so sánh BER. Ở Rayleigh 10 dB, Robust95 giảm chi phí chung và tăng BER. Ở TDL-D 0 dB, bán kính bằng 0,25 lần mức tham chiếu lại giảm BER trong cả hai lượt chạy.

## 6. Phần kế thừa và phần tự làm

Bài triển khai lại Box-RLS trên hệ QPSK hai luồng với kênh ước lượng từ pilot. Phần thực nghiệm so sánh các bộ thu trên cùng dữ liệu, thay đổi bán kính bất định và đo cả chi phí lẫn số bit sai. Các kết luận giới hạn trong những điều kiện đã mô phỏng.
