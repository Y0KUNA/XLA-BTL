import numpy as np
from app_ui_utils import conv2d_optimized, create_gaussian_kernel

# ================================
# 1. Gaussian smoothing
# ================================
def gaussian_smoothing_custom(image, ksize=5, sigma=1.4):
    """
    Làm mịn ảnh bằng Gaussian kernel tự viết, dùng conv2d_optimized.
    """
    kernel = create_gaussian_kernel(ksize, sigma)
    return conv2d_optimized(image.astype(np.float32), kernel)


# ================================
# 2. Sobel gradient
# ================================
def sobel_filters_custom(img):
    """
    Gradient magnitude + direction bằng Sobel.
    """
    Kx = np.array([[-1,0,1],
                   [-2,0,2],
                   [-1,0,1]], dtype=np.float32)
    Ky = np.array([[1,2,1],
                   [0,0,0],
                   [-1,-2,-1]], dtype=np.float32)

    Ix = conv2d_optimized(img, Kx)
    Iy = conv2d_optimized(img, Ky)

    G = np.hypot(Ix, Iy)
    theta = np.arctan2(Iy, Ix)

    return G, theta


# ================================
# 3. Non-Maximum Suppression
# ================================
def non_max_suppression_custom(G, theta):
    M, N = G.shape
    Z = np.zeros((M,N), dtype=np.float32)

    angle = theta * 180. / np.pi
    angle[angle < 0] += 180

    for i in range(1,M-1):
        for j in range(1,N-1):
            q = 255
            r = 255
            # Xác định hướng gradient gần nhất
            if (0 <= angle[i,j] < 22.5) or (157.5 <= angle[i,j] <= 180):
                q = G[i, j+1]
                r = G[i, j-1]
            elif (22.5 <= angle[i,j] < 67.5):
                q = G[i+1, j-1]
                r = G[i-1, j+1]
            elif (67.5 <= angle[i,j] < 112.5):
                q = G[i+1, j]
                r = G[i-1, j]
            elif (112.5 <= angle[i,j] < 157.5):
                q = G[i-1, j-1]
                r = G[i+1, j+1]

            if (G[i,j] >= q) and (G[i,j] >= r):
                Z[i,j] = G[i,j]
            else:
                Z[i,j] = 0

    return Z


# ================================
# 4. Double Threshold
# ================================
def threshold_custom(img, lowRatio=0.05, highRatio=0.15):
    highThreshold = img.max() * highRatio
    lowThreshold = highThreshold * lowRatio

    M, N = img.shape
    res = np.zeros((M,N), dtype=np.int32)

    strong = 255
    weak = 25

    strong_i, strong_j = np.where(img >= highThreshold)
    weak_i, weak_j = np.where((img >= lowThreshold) & (img < highThreshold))

    res[strong_i, strong_j] = strong
    res[weak_i, weak_j] = weak

    return res, weak, strong


# ================================
# 5. Hysteresis
# ================================
def hysteresis_custom(img, weak=25, strong=255):
    M, N = img.shape
    for i in range(1,M-1):
        for j in range(1,N-1):
            if img[i,j] == weak:
                # Giữ pixel yếu nếu xung quanh có pixel mạnh
                if ((img[i+1,j-1]==strong) or (img[i+1,j]==strong) or (img[i+1,j+1]==strong)
                    or (img[i,j-1]==strong) or (img[i,j+1]==strong)
                    or (img[i-1,j-1]==strong) or (img[i-1,j]==strong) or (img[i-1,j+1]==strong)):
                    img[i,j] = strong
                else:
                    img[i,j] = 0
    return img


# ================================
# 6. Canny Detector dùng conv2d_optimized
# ================================
def canny_edge_detector_custom(img, sigma=1.4, lowThreshold=0.05, highThreshold=0.15):
    """
    Pipeline Canny hoàn chỉnh, sử dụng conv2d_optimized thay vì cv2.filter2D
    """
    img = img.astype(np.float32)

    # 1️⃣ Gaussian smoothing
    smoothed = gaussian_smoothing_custom(img, ksize=5, sigma=sigma)

    # 2️⃣ Sobel gradient
    G, theta = sobel_filters_custom(smoothed)

    # 3️⃣ Non-Maximum Suppression
    Z = non_max_suppression_custom(G, theta)

    # 4️⃣ Double threshold
    res, weak, strong = threshold_custom(Z, lowThreshold, highThreshold)

    # 5️⃣ Hysteresis
    final_edges = hysteresis_custom(res, weak, strong)

    return final_edges.astype(np.uint8)
