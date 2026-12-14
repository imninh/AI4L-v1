"""Tiền xử lý ảnh câu hỏi: cắt lấy VÙNG SLIDE khỏi ảnh chụp màn hình (Google Meet, Zoom, PowerPoint...).

Ảnh chụp Meet có ~30–40% diện tích là nền tối, ô camera, thanh điều khiển. Cắt bỏ giúp:
  - ít token ảnh hơn -> mô hình đọc nhanh hơn
  - cùng số token nhưng chữ to hơn -> đọc dấu tiếng Việt chuẩn hơn
Cách làm: tìm hình chữ nhật SÁNG lớn nhất (slide nền sáng trên khung tối). Nếu không chắc chắn
(slide nền tối, ảnh đã cắt sẵn, vùng quá nhỏ/quá lớn) thì giữ nguyên ảnh -> không bao giờ làm hỏng ảnh.
"""
import numpy as np
from PIL import Image


def _longest_run(mask):
    best, cur, start, bs = 0, 0, 0, 0
    for i, v in enumerate(mask):
        if v:
            if cur == 0:
                start = i
            cur += 1
            if cur > best:
                best, bs = cur, start
        else:
            cur = 0
    return bs, bs + best


def crop_slide(img, tol=28, frame_frac=0.8, pad=4):
    """Trả về (ảnh đã cắt, có_cắt_không).
    Màu khung = màu trung vị ở 4 góc ảnh. Chỉ cắt khi khung TỐI (giao diện Meet/Zoom/Teams).
    Dòng/cột 'thuộc khung' nếu >= 80% pixel gần màu khung; slide = dải dòng/cột KHÔNG thuộc khung dài nhất.
    Đường kẻ đen, dải tiêu đề màu trên slide KHÔNG bị coi là khung (khác màu khung / không phủ 80%)."""
    img = img.convert("RGB")
    a = np.asarray(img, dtype=np.int16)
    H, W, _ = a.shape
    k = max(4, min(H, W) // 40)
    corners = np.concatenate([a[:k, :k].reshape(-1, 3), a[:k, -k:].reshape(-1, 3),
                              a[-k:, :k].reshape(-1, 3), a[-k:, -k:].reshape(-1, 3)])
    bg = np.median(corners, 0)
    if bg.mean() > 110:                      # góc sáng -> ảnh không có khung tối (đã cắt sẵn) -> giữ nguyên
        return img, False
    isbg = np.abs(a - bg).max(2) <= tol
    c0, c1 = _longest_run(isbg.mean(0) < frame_frac)
    if c1 - c0 < W * 0.25:
        return img, False
    r0, r1 = _longest_run(isbg[:, c0:c1].mean(1) < frame_frac)
    if r1 - r0 < H * 0.2:
        return img, False
    if (c1 - c0) * (r1 - r0) > 0.95 * W * H:
        return img, False
    box = (max(0, c0 - pad), max(0, r0 - pad), min(W, c1 + pad), min(H, r1 + pad))
    return img.crop(box), True


if __name__ == "__main__":
    import sys
    for f in sys.argv[1:]:
        im = Image.open(f)
        out, ok = crop_slide(im)
        print(f, im.size, "->", out.size, "cắt" if ok else "giữ nguyên")
