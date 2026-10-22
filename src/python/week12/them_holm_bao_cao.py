"""Bổ sung hiệu chỉnh Holm vào bản bổ sung báo cáo giữa kỳ — SV2, Tuần 12.

Mục 4.4.1 ban đầu chỉ báo p của từng phép so sánh. Với 5 phép so sánh trên cùng chỉ số, p được hiệu chỉnh Holm
(hieu_chinh_holm.json). Script sửa đúng 6 đoạn liên quan; dùng được cho file đã có (sửa trực tiếp, giữ nguyên các
chỉnh sửa tay khác) và được bo_sung_bao_cao_giua_ky.py gọi lại khi dựng từ đầu. Chạy lại nhiều lần không thêm trùng.

Cách chạy (từ thư mục gốc repo):  python src/python/week12/them_holm_bao_cao.py
"""

import json
import os
import sys

import docx

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
F = os.path.join(ROOT, "docs", "report", "Baocao_SV2_bo_sung.docx")


def so(v, n=3):
    return f"{v:.{n}f}".replace(".", ",")


def pv(p):
    return "p < 0,001" if p < 0.001 else "p = " + so(p)


def cac_sua():
    H = json.load(open(os.path.join(HERE, "ket_qua", "hieu_chinh_holm.json"), encoding="utf-8"))
    R, C = H["rq1"], H["cat_bo"]
    oc, ls, lo = "One-Class SVM", "LSTM-AE", "LOF"
    h2, cnn = "Có Gate: thêm L_con và L_sparse (H2)", "CNN-AE: thêm Gate và hai mất mát"
    ad, ft = "Đầy đủ: thêm trọng số thích nghi", "Đầy đủ: tinh chỉnh và đổi điểm"
    them = [  # (đầu đoạn, câu nối thêm vào cuối đoạn)
        ("Mỗi ô ghi chênh lệch trung bình",
         " Vì năm phép so sánh được thực hiện trên cùng một chỉ số, giá trị p còn được hiệu chỉnh theo phương pháp Holm. "
         "Sau hiệu chỉnh, chênh lệch với One-Class SVM về Recall và F1 không còn ý nghĩa ({} và {}), trong khi AUROC vẫn "
         "có ý nghĩa ({}); các kết luận với LOF, CNN-AE và về AUROC của LSTM-AE ({}) không thay đổi."
         .format(pv(R["Recall"][oc]["p_holm"]), pv(R["F1"][oc]["p_holm"]).replace("p = ", ""),
                 pv(R["AUROC"][oc]["p_holm"]), pv(R["AUROC"][ls]["p_holm"]))),
        ("Kết quả cho phép kết luận về hai giả thuyết",
         " Khi hiệu chỉnh Holm cho năm cặp cấu hình, mức tăng Recall do tổ hợp mất mát có {}; với ba lần chia, đây là bằng "
         "chứng ủng hộ nhưng chưa đạt ý nghĩa sau hiệu chỉnh. Tác dụng của cùng tổ hợp trên CNN-AE một nhánh vẫn có ý nghĩa "
         "sau hiệu chỉnh ({})."
         .format(pv(C["Recall"][h2]["p_holm"]), pv(C["Recall"][cnn]["p_holm"]))),
        ("Trọng số thích nghi làm Recall, F1 và AUROC giảm",
         " Sau hiệu chỉnh Holm, mức giảm do trọng số thích nghi vẫn có ý nghĩa ({} với Recall), còn mức tăng AUROC của "
         "nhánh tinh chỉnh thì không ({})."
         .format(pv(C["Recall"][ad]["p_holm"]), pv(C["AUROC"][ft]["p_holm"]))),
    ]
    thay = [  # (câu cũ, câu mới) — 3 câu đã viết trước khi có hiệu chỉnh
        ("kiểm định ghép cặp ở mục 4.4.1 cho thấy chênh lệch Recall có ý nghĩa thống kê (p = 0,027).",
         "kiểm định ghép cặp ở mục 4.4.1 cho thấy chênh lệch Recall có p = 0,027 khi xét riêng, nhưng không còn ý nghĩa "
         "sau hiệu chỉnh Holm cho năm phép so sánh ({}); chênh lệch AUROC vẫn có ý nghĩa.".format(pv(R["Recall"][oc]["p_holm"]))),
        ("và kiểm định ghép cặp (mục 4.4.1) cho thấy chênh lệch Recall, F1, AUROC với hai mô hình này có ý nghĩa thống kê; "
         "chênh lệch Recall với Isolation Forest và LSTM-AE chưa có ý nghĩa, còn AUROC của LSTM-AE cao hơn có ý nghĩa (p = 0,003).",
         "và sau hiệu chỉnh Holm (mục 4.4.1), chênh lệch với {} có ý nghĩa ở Recall, F1 và AUROC, còn với One-Class SVM chỉ "
         "AUROC có ý nghĩa; chênh lệch Recall với Isolation Forest và LSTM-AE chưa có ý nghĩa, trong khi AUROC của LSTM-AE "
         "cao hơn có ý nghĩa ({} sau hiệu chỉnh).".format(lo, pv(R["AUROC"][ls]["p_holm"]))),
        ("Kiểm định ghép cặp (mục 4.4.1) xác nhận tác dụng của tổ hợp mất mát (p = 0,029 với Recall), trong khi giả thuyết "
         "cổng làm giảm Recall không được dữ liệu ủng hộ.",
         "Kiểm định ghép cặp (mục 4.4.1) ủng hộ tác dụng của tổ hợp mất mát: Recall tăng ở cả ba lần chia (p = 0,029; sau "
         "hiệu chỉnh Holm {}), còn giả thuyết cổng làm giảm Recall không được dữ liệu ủng hộ."
         .format(pv(C["Recall"][h2]["p_holm"]))),
    ]
    return them, thay


def _dat(p, chu):
    runs = [r for r in p.runs if r.text]
    runs[0].text = chu
    for r in runs[1:]:
        r.text = ""


def ap_dung(d):
    them, thay = cac_sua()
    da = []
    for dau, cau in them:
        hit = [p for p in d.paragraphs if p.text.startswith(dau)]
        assert len(hit) == 1, dau
        if "Holm" not in hit[0].text:
            _dat(hit[0], hit[0].text + cau); da.append(dau)
    for cu, moi in thay:
        hit = [p for p in d.paragraphs if cu in p.text]
        if hit:
            assert len(hit) == 1, cu[:40]
            _dat(hit[0], hit[0].text.replace(cu, moi)); da.append(cu[:40])
        else:
            assert any(moi in p.text for p in d.paragraphs), "không thấy cả câu cũ lẫn câu mới: " + cu[:40]
    return da


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    d = docx.Document(F)
    da = ap_dung(d)
    d.save(F)
    print("Đã sửa", len(da), "đoạn:"); [print("  -", x) for x in da]
