# stitch-lab

Kiểm chứng số học (census) các con số trong abstract của STITCH — mô hình
nhỏ bắt lỗi của agent LLM trước khi lỗi thành thất bại.

**Nguồn:** arXiv:2612.47830, Fofadiya, Fofadiya, Jain, Tiwari, nộp
30/12/2026. Chỉ đọc abstract chính thức trên arXiv; không chạy hệ gốc.
Mọi phép tính dùng `Fraction` chính xác, thư viện chuẩn thuần.

## Abstract nói gì

- AgentSlips: **12.000** episode agent dùng công cụ mô phỏng, **4** miền,
  lỗi tiêm thuộc **9** loại, nhãn bước có hậu quả đã biết.
- STITCH: causal transformer **dưới 1 triệu tham số** chấm mọi hành động
  đề xuất trước khi thực thi, kèm 4 thuật toán quanh nó: mã hóa
  schema-agnostic cho công cụ chưa thấy, ngưỡng báo động conformal với tỉ
  lệ báo động giả được bảo đảm hiệu chỉnh chỉ từ lượt chạy thành công,
  late fusion với mô hình đặc trưng, và chuyển giao sang trace thật.
- Phát hiện hành động lỗi trước khi thực thi: AUROC **0,975**, khi fusion
  **0,982**; mã hóa schema-agnostic nâng AUROC miền held-out **tới 0,20**;
  hành động theo báo động trong vòng kín nâng thành công tác vụ
  **64,1% → 77,6%**.
- Trace thật: định vị bước quyết định trên Who&When **39,9%** log do thuật
  toán sinh, so với **tối đa 16,6%** của GPT-4o zero-shot; trên trace GAIA
  của TRAIL, độ chính xác joint vị trí–danh mục **0,211** so với **0,183**
  của Gemini-2.5-Pro. Detector nhỏ huấn luyện trên vài chục trace.
- Abstract cũng nói thẳng: mô hình frontier vẫn giỏi hơn ở việc gọi tên
  agent chịu trách nhiệm và danh mục lỗi, và pretrain trên lỗi mô phỏng
  **không chuyển giao** sang trace thật — ở đó mô hình đặc trưng huấn
  luyện trên fold thật mạnh hơn.
- Abstract không in: chia train/test, số bước/episode, tỉ lệ lỗi nền, mẫu
  số của bất kỳ tỉ lệ nào ở trên, mức báo động giả conformal hay cỡ tập
  hiệu chỉnh, số tham số chính xác, độ trễ/chi phí, kết quả từng
  miền/từng loại lỗi, CI hay seed.

## Phát hiện

1. **12.000 không cân bằng được cả hai chiều:** chia đều 4 miền thì
   3.000/miền, nhưng chia đều 9 loại lỗi thì 1.333,33/loại và chia đều 36
   ô (miền × loại) thì 333,33/ô — không nguyên. Phân bố thật theo
   miền/loại và chia train/test không in, nên AUROC gộp có thể bị chi
   phối bởi miền/loại đông nhất mà abstract không cho biết.
2. **Fusion đóng 28% khoảng AUROC còn lại, nhưng AUROC không phải độ
   chính xác báo động:** 0,975 → 0,982 là +0,007 (khoảng thật tương thích
   làm tròn 0,006–0,008), đóng 7/25 khoảng trống tới 1,0. Không có đường
   ROC/điểm vận hành/tỉ lệ lỗi nền nên không suy ra precision/recall của
   báo động; minh họa binormal cho thấy ở FPR 1% thì TPR chỉ ~67,2%
   (fusion ~73,9%), không phải 97,5%.
3. **"Tới 0,20" là cực đại, không phải trung bình:** một mức tăng 0,20
   AUROC đòi baseline miền held-out ≤ 0,80, tức miền đó vốn yếu hơn nhiều
   so với 0,975 trong miền. Các miền held-out còn lại tăng bao nhiêu,
   trung bình bao nhiêu — không in; "up to" tương thích với mọi miền khác
   tăng gần 0.
4. **Vòng kín +13,5 điểm cắt 37,6% thất bại, mẫu số giấu độ chắc:** thất
   bại 35,9% → 22,4%. Mẫu số chung nhỏ nhất khớp cả hai con số là 156
   tác vụ (100 → 121 thành công, chênh 21 tác vụ); ở n=156 khoảng Wilson
   của hai phía rộng ~±7 điểm. Số tác vụ thật, ghép cặp cùng tác vụ hay
   không, và chi phí báo động giả (hành động đúng bị chặn) không in.
5. **Who&When thắng ≥2,40 lần nhưng vẫn trượt 60,1%:** chênh ≥23,3 điểm
   (39,9% so với tối đa 16,6%), mẫu số chung nhỏ nhất 163 log (65 so với
   27). "Vài chục trace" huấn luyện không có con số, và chỉ tính log do
   thuật toán sinh — tập con còn lại của Who&When không có số trong
   abstract.
6. **TRAIL joint chênh 0,028 có thể chỉ là 2 trace:** 0,211 so với 0,183
   là tỉ lệ 1,153 lần, thất bại 78,9% so với 81,7%. Mẫu số chung nhỏ
   nhất khớp làm tròn là 71 trace (15 so với 13). Joint vị trí–danh mục
   không tách hai thành phần, mà abstract lại nói frontier giỏi hơn ở
   danh mục — nên phần thắng có thể nằm hết ở vị trí. Cộng với thừa nhận
   pretrain mô phỏng không chuyển giao, con số headline 0,975 không phải
   thứ thắng trên trace thật.

## Chạy

```bash
python3 -m unittest -v   # 16 test
python3 benchmark.py     # 6 bảng census
```

## English summary

Exact-arithmetic census of the STITCH abstract (arXiv:2612.47830):
12,000 episodes split evenly by 4 domains (3,000 each) but not by 9 error
types or 36 domain-type cells (1,333.33 and 333.33), with the real split
unprinted. Fusion closes 28% of the remaining AUROC gap (0.975 to 0.982),
yet AUROC fixes no alarm precision without an operating point or error
prevalence (binormal illustration: ~67.2% TPR at 1% FPR). The
schema-agnostic gain is "up to" 0.20, which requires a held-out baseline
at or below 0.80 and says nothing about the mean. Closed-loop success
64.1% to 77.6% cuts failures by 37.6% with smallest shared denominator
156 tasks; Who&When 39.9% versus at most 16.6% is a >=2.40x ratio that
still misses 60.1%; and the TRAIL joint gap 0.211 versus 0.183 is
compatible with 15 versus 13 of just 71 traces.
