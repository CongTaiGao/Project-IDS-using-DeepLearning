"""Bổ sung các thí nghiệm theo kế hoạch của SV2 vào báo cáo giữa kỳ (docs/report/Baocao.docx) — SV2, Tuần 12.

Không ghi đè file của SV1: đọc docs/report/Baocao.docx, ghi ra docs/report/Baocao_SV2_bo_sung.docx.
Mọi con số đọc từ file kết quả trong repo (không gõ tay). Định dạng được nhân bản từ chính các đoạn có sẵn
(tiêu đề mục 4.3/4.3.4, đoạn Body Text, caption và bảng 4.9, hình 4.4) để đồng bộ với báo cáo.

Thêm:
  4.4 Kiểm định thống kê và phân tích bổ sung
      4.4.1 Kiểm định ghép cặp                 (bang_rq1.json, kiem_dinh_ablation.json)
      4.4.2 Hiệu quả ở các mức báo nhầm chặt hơn (recall_nhieu_muc_fpr_results_w11_GK_02.json)
      4.4.3 Mẫu bỏ sót theo loại tấn công        (nhánh test: phan_tich_fp_fn_results_w11_GK_02.json)
      4.4.4 Đặc điểm nhãn của lớp thường        (nhánh test: kiem_tra_nhan_csv_goc.json + file trên)
      4.4.5 Chi phí huấn luyện và suy luận      (GK_02 five_seed_results.csv)
  4.5 Phân bố điểm bất thường (RQ3)             (kde_loss_thuan_va_ket_hop.json + 2 hình)
  5.1: một đoạn cho RQ3; 5.2: một đoạn về nhãn lớp thường và các mức báo nhầm chặt hơn.
  Mục lục, danh mục hình, danh mục bảng, danh mục chữ viết tắt (KDE, OVL).
Sửa tối thiểu 4 câu nói "chưa kèm kiểm định" để trỏ sang mục 4.4.1 (in danh sách khi chạy).
Hiệu chỉnh Holm cho mục 4.4.1 và các câu liên quan: them_holm_bao_cao.py.
Bổ sung lần 2 (Tóm tắt/Abstract, 2.5, 3.6.4, 4.2.3, 4.4.5, 5.3, TLTK, viết tắt): them_doi_chung_huong_phat_trien.py.
Bổ sung lần 3 (kết quả Deep SVDD, MemAE, NeuTraL AD: Bảng 4.4, 4.5, 4.10, 4.2.3, 4.4.1, 5.1–5.3): them_ket_qua_doi_chung.py.
Cỡ chữ theo yêu cầu: đoạn văn 13, caption bảng/hình 13, mục lục và danh mục 13, ô trong bảng số liệu 12.
Số trang trong mục lục là trường PAGEREF; file đặt updateFields để Word cập nhật khi mở.

Cách chạy (từ thư mục gốc repo):  python src/python/week12/bo_sung_bao_cao_giua_ky.py
"""

import copy
import json
import os
import re
import sys

import docx
import pandas as pd
from docx.oxml.ns import qn
from docx.shared import Cm

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
SRC = os.path.join(ROOT, "docs", "report", "Baocao.docx")
DST = os.path.join(ROOT, "docs", "report", "Baocao_SV2_bo_sung.docx")
KQ = os.path.join(HERE, "ket_qua")
KQ_TEST = os.path.join(ROOT, "src", "snapshots", "week12", "sv2", "ket_qua")
ANH = os.path.join(ROOT, "docs", "logs", "week12", "images")
GK02 = os.path.join(ROOT, "docs", "logs", "week11", "results", "sv1_results", "results_w11_GK_02")

doc_json = lambda p: json.load(open(p, encoding="utf-8"))
RQ = doc_json(os.path.join(KQ, "bang_rq1.json"))
AB = doc_json(os.path.join(KQ, "kiem_dinh_ablation.json"))
RF = doc_json(os.path.join(KQ, "recall_nhieu_muc_fpr_results_w11_GK_02.json"))
KDE = doc_json(os.path.join(KQ, "kde_loss_thuan_va_ket_hop.json"))
FF = doc_json(os.path.join(KQ_TEST, "phan_tich_fp_fn_results_w11_GK_02.json"))
NH = doc_json(os.path.join(KQ_TEST, "kiem_tra_nhan_csv_goc.json"))
MAU = pd.read_csv(os.path.join(KQ_TEST, "mau_fp_fn_split1_results_w11_GK_02.csv"))
GK = pd.read_csv(os.path.join(GK02, "five_seed_results.csv"))
sys.stdout.reconfigure(encoding="utf-8")


# ------------------------------------------------------------------ định dạng số kiểu Việt Nam
def so(v, n=4):
    return f"{v:.{n}f}".replace(".", ",")


def dau(v, n=4):
    return f"{v:+.{n}f}".replace(".", ",").replace("-", "−")


def nghin(v):
    return f"{int(round(v)):,}".replace(",", ".")


def pt(v, n=1):
    return so(v * 100, n) + "%"


def pv(p):
    return "p < 0,001" if p < 0.001 else "p = " + so(p, 3)


# ------------------------------------------------------------------ tìm mẫu định dạng trong báo cáo
d = docx.Document(SRC)
body = d.element.body
P = d.paragraphs


def tim(bat_dau, kieu=None):
    for p in P:
        if p.text.startswith(bat_dau) and (kieu is None or p.style.name == kieu):
            return p
    raise SystemExit(f"Không thấy đoạn: {bat_dau!r} ({kieu})")


T_H2 = tim("4.3 Thí nghiệm cắt bỏ", "Heading 2")._p
T_H3 = tim("4.3.4 Tách ảnh hưởng", "Heading 3")._p
T_BODY = tim("Bảng 4.9 lấy trung bình", "Body Text")._p
T_CAP_BANG = tim("Bảng 4.9. Chênh lệch", "Table Caption")._p
T_CAP_HINH = tim("Hình 4.4. Ma trận", "Figure Caption")._p
T_HINH = T_CAP_HINH.getprevious()
T_BANG = [t for t in d.tables if t.rows[0].cells[0].text.startswith("So sánh")][0]._tbl
TOC_H2, TOC_H3 = tim("4.3 Thí nghiệm cắt bỏ", "Normal")._p, tim("4.3.4 Tách ảnh hưởng", "Normal")._p
DM_HINH, DM_BANG = tim("Hình 4.4. Ma trận", "Normal")._p, tim("Bảng 4.9. Chênh lệch", "Normal")._p

_bm = [max(int(b.get(qn("w:id"))) for b in body.iter(qn("w:bookmarkStart")))]


def bm_moi():
    _bm[0] += 1
    return _bm[0], f"sv2_bo_sung_{_bm[0]}"


def dat_chu(el, chu):
    """Đặt chữ vào run văn bản đầu tiên, xoá chữ ở các run văn bản khác (giữ run tab/trường)."""
    runs = [r for r in el.iter(qn("w:r")) if r.find(qn("w:t")) is not None]
    t = runs[0].find(qn("w:t"))
    phan = chu.split("\n")
    t.text = phan[0]
    t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    for x in [x for x in runs[0] if x.tag == qn("w:br") or (x.tag == qn("w:t") and x is not t)]:
        runs[0].remove(x)
    sau = t
    for doan_sau in phan[1:]:
        br = runs[0].makeelement(qn("w:br"), {})
        t2 = runs[0].makeelement(qn("w:t"), {})
        t2.text = doan_sau
        t2.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
        sau.addnext(br); br.addnext(t2); sau = t2
    for r in runs[1:]:
        for x in r.findall(qn("w:t")):
            r.remove(x)


def nhan_ban(mau, chu, bookmark=True):
    el = copy.deepcopy(mau)
    for a in (qn("w14:paraId"), qn("w14:textId")):
        if a in el.attrib:
            del el.attrib[a]
    dat_chu(el, chu)
    ten = None
    for b in el.findall(qn("w:bookmarkStart")):
        i, ten = bm_moi()
        b.set(qn("w:id"), str(i)); b.set(qn("w:name"), ten)
        e = el.find(qn("w:bookmarkEnd"))
        if e is not None:
            e.set(qn("w:id"), str(i))
        if not bookmark:
            el.remove(b); el.remove(e); ten = None
    return el, ten


class Chen:
    """Chèn tuần tự sau một phần tử neo."""
    def __init__(self, neo):
        self.neo = neo

    def them(self, el):
        self.neo.addnext(el)
        self.neo = el
        return el


MUC_LUC, DS_HINH, DS_BANG = [], [], []


def h2(c, chu):
    el, ten = nhan_ban(T_H2, chu); c.them(el); MUC_LUC.append((2, chu, ten))


def h3(c, chu):
    el, ten = nhan_ban(T_H3, chu); c.them(el); MUC_LUC.append((3, chu, ten))


def doan(c, chu):
    el, _ = nhan_ban(T_BODY, chu, bookmark=False); c.them(el)


def cap_bang(c, chu):
    el, ten = nhan_ban(T_CAP_BANG, chu); c.them(el); DS_BANG.append((chu, ten))


def bang(c, hang, rong_cm):
    t = copy.deepcopy(T_BANG)
    tr_mau = t.findall(qn("w:tr"))
    tieu_de, than = tr_mau[0], tr_mau[1]
    for tr in tr_mau:
        t.remove(tr)
    tong = sum(int(g.get(qn("w:w"))) for g in t.find(qn("w:tblGrid")))
    rong = [round(tong * x / sum(rong_cm)) for x in rong_cm]
    grid = t.find(qn("w:tblGrid"))
    for g in list(grid):
        grid.remove(g)
    for w in rong:
        g = copy.deepcopy(T_BANG.find(qn("w:tblGrid"))[0]); g.set(qn("w:w"), str(w)); grid.append(g)
    for k, dong in enumerate(hang):
        tr = copy.deepcopy(tieu_de if k == 0 else than)
        tcs = tr.findall(qn("w:tc"))
        for tc in tcs:
            tr.remove(tc)
        mau_dau, mau_sau = tcs[0], tcs[1]
        for j, chu in enumerate(dong):
            tc = copy.deepcopy(mau_dau if j == 0 else mau_sau)
            tc.find(qn("w:tcPr")).find(qn("w:tcW")).set(qn("w:w"), str(rong[j]))
            dat_chu(tc.find(qn("w:p")), chu)
            tr.append(tc)
        t.append(tr)
    c.them(t)


def hinh(c, tep, chu, rong_cm=15.5):
    tam = d.add_paragraph()
    run = tam.add_run()
    run.add_picture(os.path.join(ANH, tep), width=Cm(rong_cm))
    el = copy.deepcopy(T_HINH)
    for a in (qn("w14:paraId"), qn("w14:textId")):
        if a in el.attrib:
            del el.attrib[a]
    for r in el.findall(qn("w:r")):
        el.remove(r)
    el.append(run._r)
    tam._p.getparent().remove(tam._p)
    c.them(el)
    el2, ten = nhan_ban(T_CAP_HINH, chu); c.them(el2); DS_HINH.append((chu, ten))


# ------------------------------------------------------------------ nội dung
neo = tim("Qua ba lần chia, tổ hợp L_con", "Body Text")._p
c = Chen(neo)
K, B = RQ["kiem_dinh_test"], RQ["bang"]
TEN = {"LSTM-AE": "LSTM-AE", "Isolation Forest": "IF", "One-Class SVM": "OCSVM", "LOF": "LOF", "CNN-AE": "CNN-AE"}

h2(c, "4.4 Kiểm định thống kê và phân tích bổ sung")
doan(c, "Mục này bổ sung các phân tích đã đặt ra trong kế hoạch thực nghiệm: kiểm định ghép cặp cho các so sánh ở mục "
        "4.2 và 4.3, hiệu quả ở các mức báo nhầm chặt hơn, mẫu bỏ sót theo loại tấn công, đặc điểm nhãn của lớp thường và "
        "chi phí tính toán. Các phân tích dùng lại điểm bất thường thô đã lưu của đúng lượt chạy ở mục 4.2 và 4.3, không "
        "huấn luyện lại mô hình.")

h3(c, "4.4.1 Kiểm định ghép cặp")
doan(c, "Vì mọi mô hình dùng chung chỉ số mẫu trong từng lần chia, chênh lệch được kiểm định bằng t-test ghép cặp theo "
        "lần chia: năm cặp cho thực nghiệm so sánh mô hình và ba cặp cho thí nghiệm cắt bỏ. Kiểm định Wilcoxon không được "
        "dùng làm tiêu chí chính vì với năm cặp, giá trị p hai phía nhỏ nhất có thể đạt là 0,0625. Chênh lệch được xem là "
        "có ý nghĩa khi p < 0,05; trường hợp còn lại được ghi là chưa đủ bằng chứng, dù trung bình nghiêng về phía nào. "
        "Với ba cặp, kiểm định có độ nhạy thấp, nên p ≥ 0,05 không đồng nghĩa với việc thành phần không có tác dụng.")


def o_kd(v, n):
    return f"{dau(v['chenh'])} ({v['so_split_mslg_cao_hon' if 'so_split_mslg_cao_hon' in v else 'so_split_tang']}/{n})\n{pv(v['p_ttest'])}"


cap_bang(c, "Bảng 4.10. Kiểm định ghép cặp MSLG-CAE với từng mô hình đối sánh trên tập kiểm thử (năm lần chia)")
bang(c, [["MSLG-CAE so với", "Recall", "F1", "AUROC"]] +
     [[TEN[m]] + [o_kd(K[ch][m], 5) for ch in ("Recall", "F1", "AUROC")]
      for m in ("LSTM-AE", "Isolation Forest", "One-Class SVM", "LOF", "CNN-AE")],
     [2.6, 4.2, 4.2, 4.2])
L, I, O = K["Recall"]["LSTM-AE"], K["Recall"]["Isolation Forest"], K["Recall"]["One-Class SVM"]
doan(c, "Mỗi ô ghi chênh lệch trung bình (MSLG-CAE trừ đối chứng), số lần chia MSLG-CAE cao hơn và giá trị p. MSLG-CAE "
        "cao hơn One-Class SVM, LOF và CNN-AE có ý nghĩa ở cả Recall, F1 và AUROC; riêng với One-Class SVM, Recall cao hơn "
        "ở cả năm lần chia ({}). Chênh lệch với Isolation Forest không có ý nghĩa ở cả ba chỉ số ({} với Recall). Với "
        "LSTM-AE, Recall và F1 thấp hơn nhưng chưa có ý nghĩa ({} với Recall), trong khi AUROC thấp hơn {} ở cả năm lần "
        "chia ({}). Như vậy, so với LSTM-AE, khác biệt có ý nghĩa nằm ở khả năng xếp hạng điểm trên toàn dải ngưỡng hơn "
        "là ở điểm vận hành FPR ≤ 0,10."
        .format(pv(O["p_ttest"]), pv(I["p_ttest"]), pv(L["p_ttest"]), so(-K["AUROC"]["LSTM-AE"]["chenh"]),
                pv(K["AUROC"]["LSTM-AE"]["p_ttest"])))
CAP = AB["cap"]
TEN_CAP = list(CAP)
cap_bang(c, "Bảng 4.11. Kiểm định ghép cặp cho các cặp cấu hình cắt bỏ trên tập kiểm thử (ba lần chia)")
bang(c, [["So sánh", "Recall", "F1", "AUROC"]] +
     [[t.replace(" (H1)", "").replace(" (H2)", "").replace("Gate", "cổng")] +
      [o_kd(CAP[t][ch], CAP[t]["n"]) for ch in ("Recall", "F1", "AUROC")] for t in TEN_CAP],
     [4.6, 3.6, 3.6, 3.6])
H1, H2, AD, FT = (CAP[t] for t in TEN_CAP[1:])
doan(c, "Kết quả cho phép kết luận về hai giả thuyết đặt ra trong kế hoạch. Giả thuyết thứ nhất cho rằng cổng có thể làm "
        "Recall giảm dù Precision tăng. Dữ liệu không ủng hộ giả thuyết này: khi thêm cổng, Recall tăng {} và Precision "
        "giảm {}, cả hai đều chưa có ý nghĩa ({} và {}). Giả thuyết thứ hai cho rằng tổ hợp mất mát bù lại đánh đổi do cổng "
        "gây ra. Vì đánh đổi đó không xuất hiện, giả thuyết chỉ được kiểm tra ở dạng tác dụng của tổ hợp: thêm L_con và "
        "L_sparse làm Recall tăng {} ở cả ba lần chia ({}), F1 tăng {} ({})."
        .format(so(H1["Recall"]["chenh"]), so(-H1["Precision"]["chenh"]), pv(H1["Recall"]["p_ttest"]),
                pv(H1["Precision"]["p_ttest"]), so(H2["Recall"]["chenh"]), pv(H2["Recall"]["p_ttest"]),
                so(H2["F1"]["chenh"]), pv(H2["F1"]["p_ttest"])))
doan(c, "Trọng số thích nghi làm Recall, F1 và AUROC giảm có ý nghĩa ở cả ba lần chia ({} với AUROC). Nhánh tinh chỉnh "
        "tăng ở cả ba lần chia, nhưng với ba cặp, mức tăng Recall chưa đạt ngưỡng ý nghĩa ({}); AUROC tăng có ý nghĩa ({})."
        .format(pv(AD["AUROC"]["p_ttest"]), pv(FT["Recall"]["p_ttest"]), pv(FT["AUROC"]["p_ttest"])))

h3(c, "4.4.2 Hiệu quả ở các mức báo nhầm chặt hơn")
rq = RF["rq1"]
doan(c, "Ràng buộc FPR ≤ 0,10 tương ứng khoảng 1.276 cảnh báo sai trên 12.764 mẫu thường của mỗi tập kiểm thử. Để xem "
        "thứ hạng các mô hình có giữ nguyên khi yêu cầu báo nhầm chặt hơn, ngưỡng được đặt trên tập xác thực sao cho FPR "
        "trên mẫu thường không vượt 0,01, 0,05 và 0,10, rồi giữ nguyên khi đánh giá tập kiểm thử. Khác với T* ở mục 4.1.4, "
        "ngưỡng ở đây không tối ưu F1 mà lấy đúng giới hạn FPR, nên cột 0,10 có thể lệch rất nhỏ so với Bảng 4.5.")
cap_bang(c, "Bảng 4.12. Recall trên tập kiểm thử ở ba mức giới hạn FPR (năm lần chia)")
TH = [("LSTM-AE", "LSTM-AE"), ("MSLG-CAE", "MSLG-CAE"), ("Isolation_Forest", "IF"), ("One-Class_SVM", "OCSVM"),
      ("LOF", "LOF"), ("CNN-AE", "CNN-AE")]
bang(c, [["Mô hình", "FPR ≤ 0,01", "FPR ≤ 0,05", "FPR ≤ 0,10"]] +
     [[t] + [f"{so(rq[m][f'fpr_{x}']['recall'])} ± {so(rq[m][f'fpr_{x}']['recall_std'])}" for x in (1, 5, 10)]
      for m, t in TH],
     [3.0, 4.0, 4.0, 4.0])
doan(c, "Thứ hạng thay đổi theo mức báo nhầm. Ở FPR ≤ 0,01, MSLG-CAE đạt Recall {}, cao hơn Isolation Forest ({}) nhưng "
        "thấp hơn One-Class SVM ({}) và LSTM-AE ({}); LOF giảm mạnh còn {}. Ở FPR ≤ 0,05, Isolation Forest, One-Class SVM "
        "và LSTM-AE đều vượt MSLG-CAE, còn ở FPR ≤ 0,10 MSLG-CAE và Isolation Forest gần như ngang nhau. Do đó, kết luận so sánh ở mục "
        "4.2 gắn với điểm vận hành FPR ≤ 0,10 và không nên mở rộng sang mọi mức báo nhầm."
        .format(so(rq["MSLG-CAE"]["fpr_1"]["recall"]), so(rq["Isolation_Forest"]["fpr_1"]["recall"]),
                so(rq["One-Class_SVM"]["fpr_1"]["recall"]), so(rq["LSTM-AE"]["fpr_1"]["recall"]),
                so(rq["LOF"]["fpr_1"]["recall"])))

h3(c, "4.4.3 Mẫu bỏ sót theo loại tấn công")
RL = FF["recall_theo_loai"]
loai = sorted(RL, key=lambda k: RL[k]["MSLG-CAE"]["recall"])
doan(c, "Bảng 4.13 tính Recall riêng theo nhãn tấn công CAPEC của bộ dữ liệu, tại ngưỡng T* của từng mô hình. Một mẫu "
        "mang nhiều nhãn được tính cho mọi nhãn của nó.")
cap_bang(c, "Bảng 4.13. Recall theo loại tấn công trên tập kiểm thử, trung bình năm lần chia")
bang(c, [["Loại tấn công (CAPEC)", "Số mẫu", "MSLG-CAE", "LSTM-AE", "CNN-AE", "IF"]] +
     [[k, nghin(RL[k]["so_mau_test_tb"])] + [so(RL[k][m]["recall"], 3) for m in ("MSLG-CAE", "LSTM-AE", "CNN-AE", "Isolation Forest")]
      for k in loai],
     [6.2, 1.8, 2.0, 2.0, 2.0, 1.6])
fn = MAU[MAU["ket_qua"] == "FN"]
ma_hoa = fn["request"].str.contains("%2f..%2f..", regex=False)
pt_ma_hoa = fn[ma_hoa]["loai_tan_cong"].str.contains("126 - Path Traversal").sum()
DD, MK = FF["dac_diem"], FF["mau_kho_chung"]
doan(c, "MSLG-CAE đạt Recall cao nhất ở Path Traversal ({} so với {} của LSTM-AE, {} của CNN-AE và {} của Isolation Forest). "
        "Tuy vậy, khuôn mẫu bỏ sót phổ biến nhất của mô hình lại là Path Traversal được mã hóa URL: ở lần chia đầu, {} trong "
        "{} mẫu bỏ sót có dạng %2f..%2f.., cả {} đều mang nhãn Path Traversal. Kết quả gợi ý mô hình nhận ra chuỗi ../ "
        "dạng thường tốt hơn dạng đã mã hóa; bước giải mã URL trước khi mã hóa ký tự là hướng có thể thử nhưng chưa được "
        "đánh giá. Hai loại có Recall thấp nhất của MSLG-CAE là {} và {}, đều thấp hơn LSTM-AE."
        .format(so(RL["126 - Path Traversal"]["MSLG-CAE"]["recall"], 3), so(RL["126 - Path Traversal"]["LSTM-AE"]["recall"], 3),
                so(RL["126 - Path Traversal"]["CNN-AE"]["recall"], 3), so(RL["126 - Path Traversal"]["Isolation Forest"]["recall"], 3),
                int(ma_hoa.sum()), nghin(len(fn)), int(pt_ma_hoa), loai[0], loai[1]))
doan(c, "Mẫu bỏ sót ngắn hơn mẫu phát hiện đúng (trung vị {} so với {} ký tự): phần tấn công chỉ chiếm một đoạn ngắn nên "
        "lỗi tái tạo tổng hợp thấp. MSLG-CAE và LSTM-AE còn bỏ sót những mẫu khác nhau: trung bình mỗi lần chia, LSTM-AE "
        "phát hiện được {} trong {} mẫu MSLG-CAE bỏ sót, ngược lại MSLG-CAE phát hiện được {} mẫu LSTM-AE bỏ sót. Kết hợp "
        "hai mô hình vì vậy là một hướng phát triển có cơ sở."
        .format(so(DD["FN"]["do_dai_trung_vi"], 0), so(DD["TP"]["do_dai_trung_vi"], 0), nghin(MK["lstm_bat_duoc"]),
                nghin(MK["fn_mslg"]), nghin(MK["mslg_bat_duoc_ma_lstm_sot"])))

h3(c, "4.4.4 Đặc điểm nhãn của lớp thường")
pn, et = NH["normal_url_co_payload"], NH["cung_payload_etc_passwd"]
TB = FF["toan_bo_du_lieu"]
doan(c, "Khi đọc các mẫu báo nhầm, nhiều yêu cầu mang nhãn thường được phát hiện có chứa chuỗi tấn công ngay trong đích "
        "yêu cầu, ví dụ ../../etc/passwd hoặc dấu vết của công cụ quét. Dò bằng một bộ chữ ký thận trọng trên tệp gốc của "
        "SR-BH 2020, {} trong {} yêu cầu mang nhãn thường ({}) có chuỗi như vậy; {} trong số đó trả về mã 404 và {} đến từ "
        "cùng một user-agent. Cùng chuỗi /etc/passwd xuất hiện ở {} yêu cầu nhãn thường và {} yêu cầu nhãn tấn công. Sau "
        "bước làm sạch ở mục 4.1.1, tỷ lệ này tăng lên {} trên {} mẫu thường ({}), vì yêu cầu duyệt web bình thường lặp lại "
        "nhiều và bị gộp, còn chuỗi do công cụ quét sinh ra ít trùng nhau. Bộ chữ ký bỏ sót chuỗi đã bị làm rối, nên các "
        "con số trên là cận dưới."
        .format(nghin(pn["so_request"]), nghin(NH["normal"]), pt(pn["ti_le_trong_normal"]), pt(pn["ti_le_ma_404"]),
                pt(pn["ti_le_user_agent_pho_bien_nhat"]), nghin(et["normal"]), nghin(et["attack"]),
                nghin(TB["normal_co_payload"]), nghin(TB["normal"]), pt(TB["ti_le_normal_co_payload"])))
NB = FF["ti_le_bi_bao_theo_nhom"]
cap_bang(c, "Bảng 4.14. Tỷ lệ bị báo là tấn công theo nhóm trên tập kiểm thử, trung bình năm lần chia")
nhom = ["Normal, URL sạch", "Normal, URL có payload", "Attack, URL có payload", "Attack, URL không có payload"]
ten_nhom = {"Normal, URL sạch": "Thường, đích yêu cầu không có chuỗi tấn công",
            "Normal, URL có payload": "Thường, đích yêu cầu có chuỗi tấn công",
            "Attack, URL có payload": "Tấn công, đích yêu cầu có chuỗi tấn công",
            "Attack, URL không có payload": "Tấn công, không thấy chuỗi tấn công"}
bang(c, [["Nhóm mẫu", "Số mẫu", "MSLG-CAE", "LSTM-AE", "IF"]] +
     [[ten_nhom[g], nghin(NB["MSLG-CAE"][g]["so_mau_test_tb"])] + [pt(NB[m][g]["ti_le_bi_bao"]) for m in ("MSLG-CAE", "LSTM-AE", "Isolation Forest")]
      for g in nhom],
     [6.6, 1.8, 2.4, 2.4, 2.4])
A = FF["auroc_mslg"]
doan(c, "Cả ba mô hình hầu như không báo nhóm thường có chuỗi tấn công, trong khi báo trên 94% nhóm tấn công có chuỗi "
        "tương tự. Các mô hình đã học đúng ranh giới mà nhãn của bộ dữ liệu xác định. Vì mọi mô hình được đánh giá trên cùng "
        "bộ nhãn, phép so sánh giữa chúng vẫn hợp lệ. Tuy nhiên, các chỉ số đo khả năng tái hiện nhãn SR-BH 2020 hơn là khả "
        "năng phát hiện mọi chuỗi tấn công: AUROC của MSLG-CAE là {} theo nhãn gốc, {} khi bỏ nhóm thường có chuỗi tấn công "
        "khỏi tập kiểm thử và {} nếu coi nhóm này là tấn công."
        .format(so(A["nhan_goc"]["mean"]), so(A["bo_nhom_normal_co_payload"]["mean"]),
                so(A["coi_normal_co_payload_la_tan_cong"]["mean"])))

h3(c, "4.4.5 Chi phí huấn luyện và suy luận")
t = GK[GK["Tập"] == "Test"].groupby("Model")[["Số tham số", "Thời gian huấn luyện (s)", "Latency (ms/mẫu)", "Peak VRAM (MB)"]].mean()
doan(c, "Bảng 4.15 lấy từ cùng lượt chạy năm lần chia. Thời gian huấn luyện tính đến hết vòng dừng sớm; độ trễ là thời "
        "gian chấm điểm toàn bộ tập kiểm thử chia cho số mẫu, với lô 256. Ba mô hình học sâu chạy trên GPU RTX 4060 Laptop, "
        "ba mô hình học máy chạy trên CPU, nên độ trễ của hai nhóm không so sánh trực tiếp được.")
cap_bang(c, "Bảng 4.15. Chi phí tính toán trung bình qua năm lần chia")
bang(c, [["Mô hình", "Số tham số", "Huấn luyện (s)", "Độ trễ (ms/mẫu)", "VRAM đỉnh (MB)"]] +
     [[ten, (nghin(t.loc[m, "Số tham số"]) if pd.notna(t.loc[m, "Số tham số"]) else "—"),
       so(t.loc[m, "Thời gian huấn luyện (s)"], 1), so(t.loc[m, "Latency (ms/mẫu)"], 3),
       (so(t.loc[m, "Peak VRAM (MB)"], 0) if pd.notna(t.loc[m, "Peak VRAM (MB)"]) else "—")]
      for m, ten in (("MSLG-CAE", "MSLG-CAE"), ("CNN-AE", "CNN-AE"), ("LSTM-AE", "LSTM-AE"), ("Isolation Forest", "IF"),
                     ("One-Class SVM", "OCSVM"), ("LOF", "LOF"))],
     [3.0, 2.8, 2.8, 3.2, 3.0])
doan(c, "MSLG-CAE có số tham số gấp khoảng {} lần LSTM-AE và thời gian huấn luyện dài hơn ({} so với {} giây), nhưng "
        "chấm điểm nhanh hơn ({} so với {} ms/mẫu) và dùng ít bộ nhớ đồ họa hơn ({} so với {} MB). Một nguyên nhân có thể là "
        "bộ giải mã tích chập xử lý cả chuỗi cùng lúc, còn bộ giải mã LSTM xử lý tuần tự theo vị trí; số liệu hiện có chưa "
        "tách riêng được yếu tố này."
        .format(so(t.loc["MSLG-CAE", "Số tham số"] / t.loc["LSTM-AE", "Số tham số"], 1),
                so(t.loc["MSLG-CAE", "Thời gian huấn luyện (s)"], 0), so(t.loc["LSTM-AE", "Thời gian huấn luyện (s)"], 0),
                so(t.loc["MSLG-CAE", "Latency (ms/mẫu)"], 3), so(t.loc["LSTM-AE", "Latency (ms/mẫu)"], 3),
                so(t.loc["MSLG-CAE", "Peak VRAM (MB)"], 0), so(t.loc["LSTM-AE", "Peak VRAM (MB)"], 0)))

CH = list(KDE["cau_hinh"])
SS = KDE["so_sanh_C2_C3"]
h2(c, "4.5 Phân bố điểm bất thường")
doan(c, "Theo thiết kế ở mục 3.7.2, phân bố điểm bất thường được quan sát trên ba cấu hình của thí nghiệm cắt bỏ: MS-CAE, "
        "MSLG-CAE chỉ có cổng và MSLG-CAE có thêm L_con cùng L_sparse. Cặp thứ hai và thứ ba chỉ khác nhau ở hàm mất mát, "
        "nên là cặp chính để so sánh mất mát tái tạo đơn thuần với tổ hợp mất mát. Điểm trên tập kiểm thử được chuẩn hóa "
        "theo trung vị và khoảng tứ phân vị của mẫu thường trong tập xác thực, rồi đưa về thang log có dấu; hai bước đều "
        "đơn điệu nên không làm đổi AUROC hay Recall. Mật độ được ước lượng bằng KDE, và mức chồng lấn giữa hai lớp được đo "
        "bằng hệ số OVL, tức diện tích phần chung của hai đường mật độ, nhận giá trị 0 khi hai lớp tách hẳn và 1 khi trùng "
        "hoàn toàn.")
hinh(c, "sv2_week12_kde_loss_thuan_ket_hop.png",
     "Hình 4.5. Mật độ điểm bất thường trên tập kiểm thử của ba cấu hình cắt bỏ (lần chia đầu)", 16.0)
ten_ch = {CH[0]: "MS-CAE", CH[1]: "MSLG-CAE (chỉ L_rec)", CH[2]: "MSLG-CAE + L_con + L_sparse"}
cap_bang(c, "Bảng 4.16. Mức tách hai lớp theo cấu hình trên tập kiểm thử, trung bình ba lần chia")
bang(c, [["Cấu hình", "AUROC", "OVL", "Recall"]] +
     [[ten_ch[k], so(KDE["cau_hinh"][k]["trung_binh"]["auroc_test"]), so(KDE["cau_hinh"][k]["trung_binh"]["ovl_test"], 3),
       so(KDE["cau_hinh"][k]["trung_binh"]["recall_tai_fpr10"])] for k in CH],
     [6.0, 2.6, 2.6, 2.6])
doan(c, "So với cấu hình chỉ dùng mất mát tái tạo, tổ hợp mất mát làm OVL giảm {} ({}/3 lần chia, {}). Tuy vậy, khoảng "
        "cách giữa trung vị điểm của hai lớp không tăng mà giảm nhẹ ({} xuống {} trên thang log). Bảng 4.17 cho thấy phần "
        "cải thiện nằm ở hai đuôi gần ngưỡng: đuôi dưới của lớp tấn công dịch qua ngưỡng T*, còn đuôi trên của lớp thường "
        "thu hẹp lại."
        .format(so(-SS["ovl_test"]["chenh"], 3), SS["ovl_test"]["so_split_C3_tot_hon"], pv(SS["ovl_test"]["p_ttest"]),
                so(SS["khoang_cach_trung_vi"]["C2"], 2), so(SS["khoang_cach_trung_vi"]["C3"], 2)))
cap_bang(c, "Bảng 4.17. Vị trí các phân vị so với ngưỡng T* trên thang log, trung bình ba lần chia")
bang(c, [["Phân vị", "Chỉ L_rec", "L_rec + L_con + L_sparse", "Kiểm định"]] +
     [[t, dau(SS[k]["C2"], 2), dau(SS[k]["C3"], 2), f"{SS[k]['so_split_C3_tot_hon']}/3\n{pv(SS[k]['p_ttest'])}"]
      for t, k in (("Phân vị 5% của lớp tấn công", "attack_p5_tru_nguong"),
                   ("Phân vị 10% của lớp tấn công", "attack_p10_tru_nguong"),
                   ("Phân vị 95% của lớp thường", "benign_p95_tru_nguong"))],
     [5.6, 2.6, 4.0, 3.0])
NH3 = KDE["theo_nhom"]
doan(c, "Nói cách khác, tác dụng của tổ hợp mất mát tập trung ở những yêu cầu tấn công khó, có điểm gần ranh giới, chứ không "
        "đẩy toàn bộ lớp tấn công ra xa. Hình 4.6 tách lớp thường theo đặc điểm nêu ở mục 4.4.4. Ở cả hai cấu hình, nhóm thường "
        "có chuỗi tấn công chỉ có {} số mẫu vượt ngưỡng, thấp hơn nhóm thường còn lại ({} và {}); tổ hợp mất mát không làm thay "
        "đổi điều này vì đó là đặc điểm nhãn của bộ dữ liệu."
        .format(pt(NH3[CH[1]]["Normal, URL có payload"]["ti_le_vuot_nguong"]), pt(NH3[CH[1]]["Normal, URL sạch"]["ti_le_vuot_nguong"]),
                pt(NH3[CH[2]]["Normal, URL sạch"]["ti_le_vuot_nguong"])))
hinh(c, "sv2_week12_kde_c2_c3_theo_nhom.png",
     "Hình 4.6. Mật độ điểm bất thường theo nhóm mẫu của hai cấu hình chỉ khác hàm mất mát (lần chia đầu)", 16.0)

# ------------------------------------------------------------------ chương 5
c5 = Chen(tim("Nhánh tinh chỉnh bổ sung đạt", "Body Text")._p)
doan(c5, "Đối với câu hỏi nghiên cứu thứ ba, phân bố điểm bất thường (mục 4.5) cho thấy tổ hợp mất mát làm phần chồng lấn "
         "giữa hai lớp giảm từ {} xuống {} theo hệ số OVL, giảm ở cả ba lần chia ({}). Phần cải thiện tập trung ở các mẫu gần "
         "ngưỡng: đuôi dưới của lớp tấn công dịch qua T* và đuôi trên của lớp thường thu hẹp. Kiểm định ghép cặp (mục 4.4.1) "
         "xác nhận tác dụng của tổ hợp mất mát ({} với Recall), trong khi giả thuyết cổng làm giảm Recall không được dữ liệu "
         "ủng hộ."
         .format(so(SS["ovl_test"]["C2"], 3), so(SS["ovl_test"]["C3"], 3), pv(SS["ovl_test"]["p_ttest"]),
                 pv(H2["Recall"]["p_ttest"])))
c52 = Chen(tim("Dữ liệu đánh giá đã trải qua bước lọc", "Body Text")._p)
doan(c52, "Nhãn của lớp thường cũng là một giới hạn. Khoảng một nửa số mẫu thường sau làm sạch có chuỗi tấn công trong đích "
          "yêu cầu (mục 4.4.4), và các mô hình học cách coi nhóm này là bình thường. Các chỉ số trong Chương 4 vì vậy đo khả "
          "năng tái hiện nhãn của SR-BH 2020; AUROC của MSLG-CAE giảm còn {} nếu coi nhóm này là tấn công. Một lượt huấn "
          "luyện với tập mẫu thường đã lọc các chuỗi này là bước cần làm để đánh giá khả năng phát hiện độc lập với nhãn."
          .format(so(A["coi_normal_co_payload_la_tan_cong"]["mean"])))
c53 = Chen(tim("Tỷ lệ báo nhầm vẫn là trở ngại", "Body Text")._p)
doan(c53, "Ở các mức báo nhầm chặt hơn (mục 4.4.2), Recall của MSLG-CAE giảm còn {} khi FPR ≤ 0,05 và {} khi FPR ≤ 0,01, "
          "và thứ hạng giữa các mô hình thay đổi theo mức này. Kết luận so sánh vì vậy gắn với điểm vận hành đã chọn."
          .format(so(rq["MSLG-CAE"]["fpr_5"]["recall"]), so(rq["MSLG-CAE"]["fpr_1"]["recall"])))

# ------------------------------------------------------------------ sửa tối thiểu các câu "chưa kèm kiểm định"
SUA = [
    ("Phần nhận xét phân biệt chênh lệch trung bình với ý nghĩa thống kê, do lượt chạy này chưa cung cấp kiểm định tương ứng.",
     "Phần nhận xét phân biệt chênh lệch trung bình với ý nghĩa thống kê; kiểm định ghép cặp theo lần chia được trình bày ở mục 4.4.1."),
    ("Đây là mức chênh quan sát được trên các lần chia chung; kết quả chưa kèm kiểm định để khẳng định ý nghĩa thống kê.",
     "Đây là mức chênh quan sát được trên các lần chia chung; kiểm định ghép cặp ở mục 4.4.1 cho thấy chênh lệch Recall có ý nghĩa thống kê ({}).".format(pv(O["p_ttest"]))),
    ("các giá trị này chưa thay thế kết quả kiểm định thống kê.",
     "kiểm định ghép cặp cho các cặp này được trình bày ở mục 4.4.1."),
    ("MSLG-CAE có trung bình cao hơn One-Class SVM và LOF trên cả sáu chỉ số, nhưng kết quả hiện tại chưa kèm kiểm định để kết luận ý nghĩa thống kê.",
     "MSLG-CAE có trung bình cao hơn One-Class SVM và LOF trên cả sáu chỉ số, và kiểm định ghép cặp (mục 4.4.1) cho thấy chênh lệch Recall, F1, AUROC với hai mô hình này có ý nghĩa thống kê; chênh lệch Recall với Isolation Forest và LSTM-AE chưa có ý nghĩa, còn AUROC của LSTM-AE cao hơn có ý nghĩa ({}).".format(pv(K["AUROC"]["LSTM-AE"]["p_ttest"]))),
]
da_sua = []
for cu, moi in SUA:
    hit = [p for p in d.paragraphs if cu in p.text]
    assert len(hit) == 1, (cu[:50], len(hit))
    p = hit[0]
    runs = [r for r in p.runs if r.text]
    if any(cu in r.text for r in runs):
        r = next(r for r in runs if cu in r.text); r.text = r.text.replace(cu, moi)
    else:
        toan = p.text.replace(cu, moi)
        runs[0].text = toan
        for r in runs[1:]:
            r.text = ""
    da_sua.append(cu)


# ------------------------------------------------------------------ mục lục, danh mục hình, bảng
def dong_danh_muc(mau, chu, ten_bm):
    el = copy.deepcopy(mau)
    for a in (qn("w14:paraId"), qn("w14:textId")):
        if a in el.attrib:
            del el.attrib[a]
    dat_chu(el, chu)
    for it in el.iter(qn("w:instrText")):
        it.text = re.sub(r"PAGEREF \S+", f"PAGEREF {ten_bm}", it.text)
    return el


neo_ml = Chen(TOC_H3)
for cap, chu, ten in MUC_LUC:
    neo_ml.them(dong_danh_muc(TOC_H2 if cap == 2 else TOC_H3, chu, ten))
neo_h = Chen(DM_HINH)
for chu, ten in DS_HINH:
    neo_h.them(dong_danh_muc(DM_HINH, chu, ten))
neo_b = Chen(DM_BANG)
for chu, ten in DS_BANG:
    neo_b.them(dong_danh_muc(DM_BANG, chu, ten))

# ------------------------------------------------------------------ chữ viết tắt (bảng 2 cột, xếp theo chữ cái)
bang_vt = [t for t in d.tables if t.rows[0].cells[0].text.strip() == "AE"][0]
co = {r.cells[0].text.strip() for r in bang_vt.rows}
for vt, nghia in (("KDE", "Kernel Density Estimation"), ("OVL", "Overlapping Coefficient")):
    if vt in co:
        continue
    hang = list(bang_vt.rows)
    sau = max((r for r in hang if r.cells[0].text.strip() < vt), key=lambda r: r.cells[0].text.strip())
    moi = copy.deepcopy(sau._tr)
    sau._tr.addnext(moi)
    tcs = moi.findall(qn("w:tc"))
    dat_chu(tcs[0].find(qn("w:p")), vt)
    dat_chu(tcs[1].find(qn("w:p")), nghia)

# ------------------------------------------------------------------ hiệu chỉnh Holm (them_holm_bao_cao.py, dùng chung với file đã có)
sys.path.insert(0, HERE)
from them_holm_bao_cao import ap_dung as ap_dung_holm  # noqa: E402
ap_dung_holm(d)
from them_doi_chung_huong_phat_trien import ap_dung as ap_dung_lan2  # noqa: E402
ap_dung_lan2(d)
from them_ket_qua_doi_chung import ap_dung as ap_dung_lan3  # noqa: E402
ap_dung_lan3(d)

# ------------------------------------------------------------------ cỡ chữ: caption 13, mục lục/danh mục 13, ô bảng số liệu 12
from docx.shared import Pt
from docx.table import Table
from docx.text.paragraph import Paragraph
for p in d.paragraphs:
    la_muc_luc = p.style.name == "Normal" and any("PAGEREF" in (it.text or "") for it in p._p.iter(qn("w:instrText")))
    if ("Caption" in p.style.name and p.text.strip()) or la_muc_luc:
        for r in p.runs:
            if r.text.strip() and (r.font.size is None or r.font.size.pt != 13):
                r.font.size = Pt(13)
for el in body.iterchildren():
    if el.tag != qn("w:tbl"):
        continue
    truoc = el.getprevious()
    while truoc is not None and truoc.tag == qn("w:p") and not Paragraph(truoc, d).text.strip():
        truoc = truoc.getprevious()
    if truoc is None or truoc.tag != qn("w:p") or "Caption" not in Paragraph(truoc, d).style.name:
        continue
    for row in Table(el, d).rows:
        for o in row.cells:
            for q in o.paragraphs:
                for r in q.runs:
                    if r.text.strip():
                        r.font.size = Pt(12)

# ------------------------------------------------------------------ yêu cầu Word cập nhật trường khi mở
st = d.settings.element
if st.find(qn("w:updateFields")) is None:
    u = st.makeelement(qn("w:updateFields"), {qn("w:val"): "true"})
    st.append(u)

d.save(DST)
print("Đã ghi", DST)
print("Mục mới:", [m[1] for m in MUC_LUC])
print("Bảng mới:", [b[0][:9] for b in DS_BANG], "| Hình mới:", [h[0][:8] for h in DS_HINH])
print("Đã sửa", len(da_sua), "câu của bản gốc:")
for cu, moi in SUA:
    print("  -", cu[:90], "...")
