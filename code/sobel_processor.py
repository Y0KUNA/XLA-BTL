import numpy as np
from app_ui_utils import conv2d_optimized  # Optional nếu muốn dùng hàm conv2d

def sobel_edge_detection(image):
    """
    Phát hiện biên bằng Sobel (bản nhanh, dùng conv2d_optimized).
    
    Các bước:
    1. Tạo kernel Sobel theo trục X và Y.
    2. Tích chập ảnh với kernel X → gx (gradient theo chiều ngang)
    3. Tích chập ảnh với kernel Y → gy (gradient theo chiều dọc)
    4. Độ lớn gradient = sqrt(gx^2 + gy^2)
    5. Chuẩn hoá về dạng uint8 (0–255)
    """
    
    # Kernel Sobel phát hiện biên theo chiều X (đi từ trái sang phải)
    sx = np.array([[-1, 0, 1], 
                   [-2, 0, 2], 
                   [-1, 0, 1]], 
                  dtype=np.float32)

    # Kernel Sobel phát hiện biên theo chiều Y (đi từ trên xuống dưới)
    sy = np.array([[-1, -2, -1], 
                   [ 0,  0,  0], 
                   [ 1,  2,  1]], 
                  dtype=np.float32)
    
    # Tính đạo hàm theo X
    gx = conv2d_optimized(image, sx)

    # Tính đạo hàm theo Y
    gy = conv2d_optimized(image, sy)

    # Độ lớn gradient tổng hợp (công thức: sqrt(gx^2 + gy^2))
    magnitude = np.sqrt(gx*gx + gy*gy)
    
    # Ép giá trị về miền [0, 255] và chuyển sang uint8
    return np.clip(magnitude, 0, 255).astype(np.uint8)


def apply_sobel_threshold(edges, threshold):
    """
    Ngưỡng hoá ảnh biên Sobel:
    - Pixel > threshold → 255 (biên mạnh)
    - Pixel <= threshold → 0 (không phải biên)
    Kết quả: ảnh nhị phân dạng đen trắng.
    """
    return np.where(edges > threshold, 255, 0).astype(np.uint8)
