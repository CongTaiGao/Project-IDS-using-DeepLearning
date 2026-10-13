# === CHẨN ĐOÁN (SV2, Tuần 11): Val CE và Val AUROC theo TỪNG EPOCH ===
#
# CÂU HỎI: chọn checkpoint theo Val CE (cách hiện tại) có đang giữ lại một epoch tệ không?
#          Nếu chọn theo Val AUROC, hoặc cứ lấy epoch cuối, thì hơn kém bao nhiêu?
#
# CÁCH DÙNG: dán NGUYÊN file này thành một cell ở CUỐI notebook (sau khi đã chạy mọi cell định nghĩa
# hàm: make_loaders, make_dl, train_adaptive, train_epoch, validate_epoch, get_scores, reset_seed...).
# Chạy riêng cell này. Không cần chạy vòng 5 split trước.
#
# NÓ LÀM GÌ: huấn luyện lại 3 mô hình học sâu trên MỘT split, chạy đủ CD_EPOCHS epoch, KHÔNG dừng sớm,
# sau mỗi epoch ghi: Val CE, Val AUROC, Test AUROC, Recall tại FPR <= 10%.
#
# NÓ KHÔNG LÀM GÌ:
#   - Không sửa hàm huấn luyện nào, không đổi cách chọn mô hình của lượt chạy chính.
#   - Việc chấm điểm thêm không dùng bộ sinh số ngẫu nhiên, nên quá trình học giống hệt lượt chạy thật.
#     Tự kiểm tra: với cấu hình trên main (commit 2e50be7), split 1, dòng epoch 1 của MSLG-CAE phải ra
#     Val CE = 0.027569 như log lượt 9/10. Nếu khác thì cấu hình/tiền xử lý đã đổi so với main.
#   - Cột Test chỉ để SO SÁNH CÁC QUY TẮC CHỌN sau khi chạy xong; không dùng Test để chọn gì cả.
#
# THỜI GIAN: khoảng 45 phút trên RTX 4060 (50 epoch x 3 mô hình, một split).
# Chạy thử trước cho chắc: đặt CD_THU_NHANH = True (2 epoch, 3.000 mẫu, khoảng 1 phút).
#
# KẾT QUẢ: file chan_doan_epoch_split{n}.csv trong results_dir. Gửi file đó cho SV2, hoặc tự đọc bằng
#     python src/python/week11/doc_chan_doan_epoch.py <đường dẫn file csv>

CD_SPLIT_NO = 1                       # 1..5; split 1 ứng với seed 986923
CD_EPOCHS = 50
CD_MODELS = ("MSLG-CAE", "CNN-AE", "LSTM-AE")
CD_THU_NHANH = False                  # True: chạy thử 2 epoch trên 3.000 mẫu để kiểm tra code


def cd_recall_tai_fpr(y_val, s_val, y_test, s_test, fpr=0.10):
    """Chốt ngưỡng trên Validation sao cho FPR <= fpr, trả về (Recall, FPR) trên Test."""
    neg = np.sort(np.asarray(s_val)[np.asarray(y_val) == 0])
    k = int(np.floor(len(neg) * fpr))                     # số mẫu benign được phép vượt ngưỡng
    nguong = np.nextafter(neg[len(neg) - k - 1], np.inf) if k < len(neg) else -np.inf
    s_test, y_test = np.asarray(s_test), np.asarray(y_test)
    return float((s_test[y_test == 1] >= nguong).mean()), float((s_test[y_test == 0] >= nguong).mean())


def cd_chay(name, seed_id, n_epochs):
    """Lặp lại đúng vòng huấn luyện giai đoạn chính của train_dl, nhưng không dừng sớm và có chấm điểm mỗi epoch."""
    reset_seed(seed_id)
    model, optimizer, _stopper, _ = make_dl(name, seed_id)
    is_mslg = name == "MSLG-CAE"
    controller = AdaptiveLambdaCon(
        beta=mslg_5s_cfg["beta"], lambda_init=mslg_5s_cfg["lambda_con"],
        lambda_max=mslg_5s_cfg["lambda_max"], update_every=mslg_5s_cfg["update_every"]
    ) if is_mslg else None
    active = dict(mslg_5s_cfg) if is_mslg else None
    rows = []
    for epoch in range(1, n_epochs + 1):
        bat_dau = time.perf_counter()
        if is_mslg:
            log, _ = train_adaptive(model, train_loader, optimizer, device, controller, active)
            rec = log["L_rec"]
        else:
            rec = train_epoch(model, train_loader, optimizer, criterion, device)
        val_ce = validate_epoch(model, val_loader, getattr(model, "reconstruction_loss", criterion), device)
        giay_train = time.perf_counter() - bat_dau

        s_val, y_val_cd = get_scores(model, val_loader, device)        # không dùng RNG -> không đổi quá trình học
        s_test, y_test_cd = get_scores(model, test_loader, device)
        recall_test, fpr_test = cd_recall_tai_fpr(y_val_cd, s_val, y_test_cd, s_test)
        rows.append({
            "Model": name, "Split": CD_SPLIT_NO, "Seed": int(seed_id), "Epoch": epoch,
            "Train Rec": float(rec), "Val CE": float(val_ce),
            "Val AUROC": float(roc_auc_score(y_val_cd, s_val)),
            "Test AUROC": float(roc_auc_score(y_test_cd, s_test)),
            "Test Recall@FPR10": recall_test, "Test FPR": fpr_test,
            "Giây huấn luyện": giay_train,
        })
        r = rows[-1]
        print(f"[chẩn đoán] {name} | Seed {seed_id} | Epoch {epoch:02d}/{n_epochs} | Val CE {r['Val CE']:.6f} | "
              f"Val AUROC {r['Val AUROC']:.4f} | Test AUROC {r['Test AUROC']:.4f} | Test Recall@FPR10 {r['Test Recall@FPR10']:.4f}")
    del model, optimizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return rows


cd_seed = int(split_seeds[CD_SPLIT_NO - 1])
split_seed = cd_seed
train_loader, val_loader, test_loader, data_info = make_loaders(
    f"{processed_dir}/char_level_dataset.npz",
    f"{processed_dir}/char_to_index.json", batch=256, seed=split_seed
)
cd_epochs = CD_EPOCHS
if CD_THU_NHANH:                       # cắt bớt dữ liệu để thử code; số ra KHÔNG có ý nghĩa
    cd_epochs = 2
    for cd_loader in (train_loader, val_loader, test_loader):
        cd_loader.dataset.indices = cd_loader.dataset.indices[:3000]
    print("[chẩn đoán] CHẾ ĐỘ THỬ NHANH: 2 epoch, 3.000 mẫu mỗi tập — chỉ để kiểm tra code chạy được.")

cd_rows = []
cd_duong_dan = os.path.join(results_dir if not CD_THU_NHANH else ".", f"chan_doan_epoch_split{CD_SPLIT_NO}.csv")
for cd_name in CD_MODELS:
    cd_rows.extend(cd_chay(cd_name, cd_seed, cd_epochs))
    pd.DataFrame(cd_rows).to_csv(cd_duong_dan, index=False)          # lưu sau mỗi mô hình, lỡ bị ngắt vẫn còn
print(f"[chẩn đoán] Đã lưu {len(cd_rows)} dòng vào: {cd_duong_dan}")

# Khôi phục split mặc định để không làm đổi trạng thái của các cell khác.
split_seed = base_split_seed
train_loader, val_loader, test_loader, data_info = make_loaders(
    f"{processed_dir}/char_level_dataset.npz",
    f"{processed_dir}/char_to_index.json", batch=256, seed=split_seed
)
reset_seed(seed)
