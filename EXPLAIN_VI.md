# Từ tín hiệu thu đến bốn bit quyết định

**Câu hỏi của bài** là khi thay đổi cách ước lượng symbol, số bit đọc sai thay đổi thế nào. Mình so sánh hai lựa chọn trên cùng tín hiệu thu. Thứ nhất, áp dụng giới hạn biên độ của QPSK. Thứ hai, tính thêm sai số ước lượng kênh với các bán kính khác nhau.

## Phần kế thừa và phần thực nghiệm

Mình triển khai lại nguyên lý Box-RLS cho liên kết QPSK có hai anten phát và bốn anten thu. Box-RLS là bài toán. PGD là thuật toán tính nghiệm. Box-PGD là tên bộ thu dùng trong bảng kết quả. Các phương pháp này đã có trong tài liệu tham khảo.

Phần mở rộng dùng mô hình bình phương tối thiểu robust. Với mỗi quan sát, mình giữ nguyên tín hiệu thu $y$, kênh ước lượng $A$, hệ số $\lambda$ và miền hộp, rồi thay đổi bán kính $\varepsilon$. Mình đo cả chi phí và số bit sai trên cùng dữ liệu. Các đường BER đến từ mô phỏng riêng cho hệ này.

## 1. Máy thu biết gì và cần tìm gì?

Trên một ô dữ liệu OFDM, hai anten gửi hai symbol QPSK cùng lúc. Bốn anten thu nhận bốn hỗn hợp. Pilot là tín hiệu đã biết, dùng để ước lượng kênh $A$. Máy thu tìm $z=(z_1,z_2)$ sao cho $Az$ gần với $y$.

Mỗi symbol có phần thực và phần ảo bằng $\pm c$, với $c=1/\sqrt{2}$. Hai symbol tương ứng bốn tọa độ thực. Một tọa độ âm cho bit 1, còn lại cho bit 0. Dữ liệu phát thật chỉ dùng để chấm sau khi đã có quyết định.

- **LMMSE** giải bài toán bậc hai với ước lượng kênh từ pilot. Nghiệm có thể ra ngoài hộp.
- **Clipped LMMSE** kẹp từng tọa độ về $[-c,c]$ một lần. Cách này giữ nguyên dấu nên BER trùng với LMMSE.
- **Box-PGD** tìm cả bốn tọa độ cùng lúc trong hộp. Dấu có thể thay đổi.
- **ML16** thử cả 16 cặp symbol hợp lệ. Với hệ nhỏ này, phép so sánh trực tiếp vẫn khả thi.
- **Robust95** tính thêm một mức bất định cho kênh ước lượng.

## 2. Vì sao đây là tối ưu lồi?

Với Box-RLS, ta tối thiểu hóa

$$f(z)=\tfrac12\|y-Az\|_2^2+\tfrac{\lambda}{2}\|z\|_2^2.$$

Hạng đầu đo độ khớp với tín hiệu thu. Hạng sau phạt năng lượng của nghiệm, với $\lambda$ bằng phương sai nhiễu mà bộ thu giả định. Ta cho mỗi tọa độ nhận mọi giá trị giữa hai mức QPSK. Đoạn nối hai điểm trong hộp vẫn thuộc hộp, nên miền khả thi lồi.

Viết phép nhân phức bằng ma trận thực $C$. Khi đó Hessian là $Q=C^TC+\lambda I$. Với mọi $d\ne0$, ta có $d^TQd=\|Cd\|^2+\lambda\|d\|^2>0$. Hàm mục tiêu cong lên theo mọi hướng nên nghiệm tối ưu trong hộp là duy nhất.

## 3. Vì sao không kẹp một lần?

Ở ô (5, 7) trong phụ lục, sau khi kẹp, phần ảo của symbol thứ nhất là $+0.0288$. Thử giảm riêng tọa độ này đi 0.01. Nghiệm vẫn ở trong hộp và chi phí giảm từ 0.34136 xuống 0.33996. Vậy vẫn có thể cải thiện nghiệm kẹp. Lý do là các cột của kênh có thể tương quan, nên thay đổi một thành phần ảnh hưởng đến cách khớp các thành phần còn lại.

PGD lặp hai thao tác. Đi ngược gradient để giảm chi phí, sau đó chiếu về hộp. Mỗi lần lặp tính lại gradient tại điểm mới. Đoạn NumPy sau dùng đúng dữ liệu của ô (5, 7) trong frame đầu, seed 12101. Chạy từ thư mục gốc của repo.

```python
import numpy as np

with np.load("results/solution_study/example.npz") as data:
    i = 5 * 16 + 7
    A, y = data["a"][i], data["y"][i]
C = np.block([[A.real, -A.imag], [A.imag, A.real]])
b = np.r_[y.real, y.imag]
lam, c = 0.1, 1 / np.sqrt(2)
Q, p = C.T @ C + lam * np.eye(4), C.T @ b
alpha = 1 / (np.linalg.norm(A, "fro")**2 + lam)
clipped = np.clip(np.linalg.solve(Q, p), -c, c)
u = np.zeros(4)
for k in range(3001):
    candidate = np.clip(u - alpha * (Q @ u - p), -c, c)
    eta = np.linalg.norm(candidate - u) / (alpha * (1 + np.linalg.norm(p)))
    if eta <= 1e-5:
        break
    u = candidate
else:
    raise RuntimeError("PGD chưa đạt ngưỡng dừng")
print(k, round(clipped[2], 4), round(u[2], 4))
```

Kết quả mong đợi là `18 0.0288 -0.0783`. Tọa độ đổi từ dương sang âm, bit đổi từ 0 sang 1. Trong ô này bit phát là 1. Ở ô (1, 8), chi phí cũng giảm nhưng một bit đang đúng trở thành sai. Hai bộ thu cùng mắc 8 lỗi trong frame đó. Script chính chạy theo batch nên số bước của cả batch có thể lớn hơn 18.

## 4. Tại sao Robust95 có thể làm BER tăng?

Giả sử ước lượng kênh có sai số $\Delta$ với $\|\Delta\|_F\le\varepsilon$. Với nghiệm $z$, sai số này có thể làm độ lớn phần dư tăng thêm tối đa $\varepsilon\|z\|$. Giới hạn đạt được khi phần sai lệch cộng vào cùng hướng với phần dư. Ta tối thiểu hóa

$$\Phi_\varepsilon(z)=(\|y-Az\|+\varepsilon\|z\|)^2+\lambda\|z\|^2.$$

Khi $\varepsilon=0$, ta có $\Phi_0=2f$ nên nghiệm giữ nguyên. Với bán kính dương, bộ thu dùng Clarabel để giải bài toán có hai ràng buộc chuẩn. Hai biến phụ lần lượt chặn độ lớn phần dư và độ lớn nghiệm. Hạ cận còn dư sẽ giảm chi phí, nên tại nghiệm mỗi cận bằng đúng chuẩn tương ứng.

Khi bán kính lớn, nghiệm 0 có thể cho chi phí thấp nhất. Ở ô (1, 11), ngưỡng $\|A^Hy\|/\|y\|$ là 0.62828, thấp hơn bán kính 0.81081. Bộ thu trả về bốn bit 0 và sai hai bit. Box-PGD đúng cả bốn. Khi chấm hai nghiệm bằng cùng $\Phi_{95}$, chi phí giảm từ 2.6596 xuống 1.3492.

Nếu được hỏi về ngưỡng này, hãy xét một bước rất nhỏ từ gốc. Hướng tốt nhất giảm phần chi phí khớp dữ liệu với tốc độ $2\|A^Hy\|$. Mức phạt do bất định tăng với tốc độ $2\varepsilon\|y\|$. Nếu hướng tốt nhất cũng không giảm được chi phí, tính lồi bảo đảm nghiệm 0 tối ưu. Mức 95% chỉ nói về độ phủ mục tiêu của sai số kênh trên một tone.

## 5. Đọc kết quả mà không trộn các lượt chạy

| Dữ liệu Rayleigh 10 dB | LMMSE hoặc clipping | Box-PGD | Cách dùng |
|---|---:|---:|---|
| 1 frame, seed 7101 | 17/768 | 12/768 | Demo một frame, Robust95 sai 60 bit |
| 1 frame, seed 12101 | 8/768 | 8/768 | Hai bit đổi dấu ở phụ lục |
| 100 frame, seed 12101–12105 | 1.451/76.800 | 1.196/76.800 | So sánh với clipping |
| 200 frame, seed 7101–7105 | 2.450/153.600 | 2.017/153.600 | Kết quả chính |

Trong lượt chính, BER của LMMSE là 1,595%, Box-PGD là 1,313%, ML16 dùng CSI ước lượng là 1,028% và Robust95 là 3,665%. Box-PGD ít hơn LMMSE 433 lỗi và nhiều hơn ML16 438 lỗi. ML16 cũng chạy nhanh hơn Box-PGD trong phép đo CPU của bài với hai luồng QPSK.

Để kiểm tra câu “49,1%”, mở [summary.csv](results/final_study/summary.csv), chọn `rayleigh_10db` và `robust_1`. So với Box-PGD, Robust95 gây ra 4.009 lỗi mới và sửa 396 lỗi cũ, tăng ròng 3.613 lỗi. Trên những vector Robust95 trả về 0, hai con số tương ứng là 1.866 và 93. Vậy phần tăng ròng thuộc nhóm này là $(1866-93)/(4009-396)=1773/3613$, tức khoảng 49,1%. Mẫu số là số lỗi tăng ròng giữa hai bộ thu.

Ở TDL-D 0 dB, bán kính bằng 0,25 lần mức tham chiếu lại giảm BER so với Box-PGD khoảng 0,951 điểm phần trăm ở lượt chính và 0,963 điểm phần trăm ở lượt seed mới. Chưa có cơ sở chọn một bán kính tốt nhất cho mọi kênh.

## 6. Nếu được hỏi về KKT

PGD tính nghiệm và bộ thu lấy dấu. Có thể chạy riêng phép kiểm tra bằng cách xét các tọa độ ở biên dưới, bên trong hoặc ở biên trên. Với bốn tọa độ có tối đa 81 cách. Đó là cách tạo nghiệm tham chiếu để kiểm tra PGD trên các ví dụ nhỏ. So sánh với bit phát là một phép đo khác. Hai bộ giải có thể khớp nhau và cùng đọc sai do nhiễu.

Khi demo, mở [HTML](DEMO_CONVEX.html) ở phần 2–3 cho clipping và PGD, sau đó phần 8–9 cho bit đổi dấu và nghiệm 0. Các phần 5–7 giải thích kiểm tra số học bổ sung. Xem [mã nguồn](scripts/walkthrough.py) nếu muốn tính lại.

## 7. Cách trả lời “What is your contribution?”

> I implemented box-constrained least squares for a two-stream QPSK link with pilot-based channel estimates. I compared projected gradient descent with clipping the LMMSE estimate once. Then I varied the channel uncertainty radius on the same observations and measured both the worst-case cost and bit errors. At Rayleigh 10 dB, the robust receiver reduced the cost but made more bit errors. A smaller radius helped at TDL-D 0 dB. These findings apply to the simulated conditions.
