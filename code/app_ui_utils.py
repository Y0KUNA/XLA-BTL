import numpy as np

def conv2d_optimized(image, kernel):
    """
    Tích chập 2D (optimized bằng slicing & broadcasting đơn giản)
    
    Tham số:
    - image: numpy array 2D (grayscale), kích thước (ih, iw)
    - kernel: numpy array 2D, kích thước (kh, kw). Kernel có thể không chuẩn hóa.
    
    Trả về:
    - output: numpy array 2D cùng kích thước với image (dtype float32)
    """
    ih, iw = image.shape
    kh, kw = kernel.shape

    # bán kính padding theo chiều cao & rộng (floor)
    pad_h, pad_w = kh // 2, kw // 2

    # padding cạnh bằng giá trị biên (mode="edge") để tránh artifacts do padding zeros
    padded = np.pad(image, ((pad_h, pad_h), (pad_w, pad_w)), mode="edge")

    # output là float32 để giữ độ chính xác khi cộng/trung bình
    output = np.zeros((ih, iw), dtype=np.float32)

    # Lặp qua từng phần tử kernel (thường khá nhỏ) và cộng product tương ứng
    # padded[ki:ki+ih, kj:kj+iw] là ảnh dịch tương ứng với phần tử kernel (ki,kj)
    for ki in range(kh):
        for kj in range(kw):
            output += padded[ki:ki+ih, kj:kj+iw] * kernel[ki, kj]

    return output


def rgb_to_gray(image):
    """
    Chuyển RGB -> grayscale theo công thức sáng tạo chuẩn (luminance):
      Y = 0.299 R + 0.587 G + 0.114 B

    Tham số:
    - image: numpy array 2D (đã grayscale) hoặc 3D (H x W x 3) RGB
    Trả về:
    - grayscale image (dtype uint8)
    """
    # Nếu image đã là ảnh đơn kênh thì trả về luôn
    if len(image.shape) == 2:
        return image

    # Tính theo từng kênh R,G,B (giả sử thứ tự kênh là image[:,:,0..2])
    # Khi cast về uint8, giá trị bị cắt xuống 0-255 nếu cần.
    return (0.299 * image[:, :, 0] +
            0.587 * image[:, :, 1] +
            0.114 * image[:, :, 2]).astype(np.uint8)


def create_gaussian_kernel(ksize=5, sigma=1.0):
    """
    Tạo Gaussian kernel 2D chuẩn hóa.

    Tham số:
    - ksize: kích thước kernel (must be odd để có tâm rõ ràng, ví dụ 3,5,7)
    - sigma: độ lệch chuẩn của Gaussian (điều khiển độ mềm mịn)

    Trả về:
    - kernel 2D dạng numpy array (float), đã chuẩn hóa sao cho tổng các phần tử = 1
    """
    k = ksize // 2
    # x,y chứa toạ độ lưới từ -k..k
    x, y = np.mgrid[-k:k+1, -k:k+1]
    # Gaussian (không bao gồm hằng số tiền tố 1/(2πσ²) vì ta chuẩn hóa sau)
    kernel = np.exp(-(x*x + y*y) / (2 * sigma * sigma))
    # Chuẩn hóa để tổng = 1 (giữ lại độ sáng tổng thể)
    return kernel / kernel.sum()


def gaussian_smoothing(image, ksize=5, sigma=1.4):
    """
    Làm mịn ảnh bằng Gaussian filter.

    Tham số:
    - image: ảnh grayscale 2D (dtype có thể là uint8 hoặc float)
    - ksize: kích thước kernel Gaussian (odd)
    - sigma: độ lệch chuẩn Gaussian

    Trả về:
    - Ảnh đã làm mịn (dtype uint8, values 0..255)
    """
    kernel = create_gaussian_kernel(ksize, sigma)
    result = conv2d_optimized(image, kernel)
    # Clip giới hạn [0,255] và cast về uint8 cho hiển thị/saving ảnh
    return np.clip(result, 0, 255).astype(np.uint8)


def bilateral_filter_fast(image, d=5, sigma_color=50, sigma_space=50):
    """
    Bộ lọc bilateral (phi tuyến) - phiên bản nhanh bằng slicing vùng lân cận.

    Mô tả:
    - Bilateral filter kết hợp cả hai yếu tố: khoảng cách không gian (spatial)
      và sự khác nhau về cường độ (range/color). Nhờ đó bộ lọc vừa làm mịn
      nhưng vẫn giữ biên (edges) tốt hơn Gaussian.

    Tham số:
    - image: ảnh grayscale 2D (dtype uint8 hoặc int)
    - d: kích thước cửa sổ (odd), ví dụ 5 -> cửa sổ 5x5
    - sigma_color: sigma dùng cho thành phần trọng số theo chênh lệch cường độ
                   (giá trị lớn -> chà xát hơn theo màu)
    - sigma_space: sigma dùng cho thành phần không gian (khoảng cách pixel)

    Trả về:
    - output: ảnh đã lọc (dtype uint8)
    """
    h, w = image.shape
    # Output float để tính trung bình chính xác
    output = np.zeros_like(image, dtype=np.float32)

    # bán kính cửa sổ
    k = d // 2

    # Lưới toạ độ cho thành phần không gian (space weight), tĩnh cho mọi pixel
    x, y = np.mgrid[-k:k+1, -k:k+1]
    spatial = np.exp(-(x*x + y*y) / (2 * sigma_space * sigma_space))

    # Padding ảnh để dễ lấy region xung quanh cho điểm gần biên
    padded = np.pad(image, k, mode='edge')

    # Lặp qua mỗi pixel (có thể chậm với ảnh lớn)
    for i in range(h):
        for j in range(w):
            # Lấy vùng cửa sổ (2k+1 x 2k+1) tương ứng
            region = padded[i:i+2*k+1, j:j+2*k+1]

            # Giá trị trung tâm 
            center_val = float(image[i, j])

            # Sự khác biệt intensity: dùng float để tránh overflow/underflow
            diff = region.astype(np.float32) - center_val

            # Trọng số theo khoảng cách intensity (range weight)
            range_w = np.exp(-(diff * diff) / (2 * (sigma_color * sigma_color)))

            # Tổng trọng số = spatial * range (pixel-wise)
            weights = spatial * range_w

            # Bình thường hoá trọng số rồi tính giá trị trung bình có trọng số
            weight_sum = np.sum(weights)
            if weight_sum > 0:
                output[i, j] = np.sum(region * weights) / weight_sum
            else:
                # Trường hợp ngoại lệ (không thể xảy ra với exp), fallback về giá trị trung tâm
                output[i, j] = center_val

    # Cast về uint8 để hiển thị/saving; clip để tránh overflow
    return np.clip(output, 0, 255).astype(np.uint8)
