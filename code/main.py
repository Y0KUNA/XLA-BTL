import numpy as np
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import threading, time
import cv2
# Import các processor
from canny_processor import canny_edge_detector_custom
from sobel_processor import sobel_edge_detection, apply_sobel_threshold

# Import các hàm tiện ích
from app_ui_utils import rgb_to_gray, gaussian_smoothing, bilateral_filter_fast

class SketchApp:
    def __init__(self, root):
        self.root = root
        self.root.title("🎨 Chuyển ảnh thành tranh vẽ")
        self.root.geometry("1400x900")
        self.root.configure(bg='#f0f0f0')
        
        self.input_image = None
        self.result_images = {}
        self.processing = False
        self.last_params = None
        self.cache = {}
        
        self.setup_ui()
    
    def setup_ui(self):
        # Tiêu đề
        title_frame = tk.Frame(self.root, bg='#2c3e50', height=60)
        title_frame.pack(fill=tk.X, pady=(0, 10))
        title_label = tk.Label(title_frame, text="🎨 CHUYỂN ẢNH THÀNH TRANH VẼ", 
                               font=('Arial', 16, 'bold'), bg='#2c3e50', fg='white')
        title_label.pack(pady=15)
        
        # Main container
        main_container = tk.Frame(self.root, bg='#f0f0f0')
        main_container.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        
        # Left panel - Controls
        left_panel = tk.Frame(main_container, bg='white', relief=tk.RAISED, borderwidth=2, width=300)
        left_panel.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        left_panel.pack_propagate(False)
        
        # Upload button
        upload_frame = tk.LabelFrame(left_panel, text="📤 Tải ảnh", font=('Arial', 10, 'bold'),
                                     bg='white', fg='#2c3e50')
        upload_frame.pack(fill=tk.X, padx=10, pady=10)
        
        btn_upload = tk.Button(upload_frame, text="Chọn ảnh", command=self.upload_image,
                               bg='#3498db', fg='white', font=('Arial', 10, 'bold'),
                               cursor='hand2', relief=tk.FLAT, padx=20, pady=8)
        btn_upload.pack(pady=10)
        
        # Quality settings
        quality_frame = tk.LabelFrame(left_panel, text="⚡ Hiệu năng",
                                      font=('Arial', 10, 'bold'), bg='white', fg='#2c3e50')
        quality_frame.pack(fill=tk.X, padx=10, pady=10)
        
        info_label = tk.Label(quality_frame, 
                             text="⭐ Luôn xử lý ở chất lượng gốc\n(Có thể chậm với ảnh lớn)", 
                             bg='white', font=('Arial', 9), fg='#27ae60', justify=tk.LEFT)
        info_label.pack(anchor=tk.W, padx=10, pady=5)
        
        # Filter options
        filter_frame = tk.LabelFrame(left_panel, text="⚙️ Tùy chọn làm mịn", 
                                     font=('Arial', 10, 'bold'), bg='white', fg='#2c3e50')
        filter_frame.pack(fill=tk.X, padx=10, pady=10)
        
        self.use_bilateral = tk.BooleanVar(value=False)  # Mặc định Gaussian vì nhanh hơn
        chk = tk.Checkbutton(filter_frame, text="Dùng Bilateral (chậm hơn nhưng đẹp hơn)",
                            variable=self.use_bilateral, bg='white', font=('Arial', 9), command=self.on_param_change)
        chk.pack(anchor=tk.W, padx=10, pady=5)
        
        # Edge detection method
        edge_frame = tk.LabelFrame(left_panel, text="🔍 Phát hiện biên",
                                  font=('Arial', 10, 'bold'), bg='white', fg='#2c3e50')
        edge_frame.pack(fill=tk.X, padx=10, pady=10)
        
        self.edge_method = tk.StringVar(value="Canny")
        tk.Radiobutton(edge_frame, text="Canny (chậm hơn)", variable=self.edge_method, 
                      value="Canny", bg='white', font=('Arial', 9),
                      command=self.on_param_change).pack(anchor=tk.W, padx=10, pady=3)
        tk.Radiobutton(edge_frame, text="Sobel (nhanh hơn)", variable=self.edge_method,
                      value="Sobel", bg='white', font=('Arial', 9),
                      command=self.on_param_change).pack(anchor=tk.W, padx=10, pady=3)
        
        # Parameters (simplified)
        params_frame = tk.LabelFrame(left_panel, text="🎚️ Tham số",
                                    font=('Arial', 10, 'bold'), bg='white', fg='#2c3e50')
        params_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Smoothing
        self.add_slider(params_frame, "Độ mịn (kernel size):", 3, 11, 5, 2, 'smooth_level')
        
        # Separator
        ttk.Separator(params_frame, orient='horizontal').pack(fill=tk.X, padx=10, pady=10)
        
        # Canny thresholds
        tk.Label(params_frame, text="🔸 Ngưỡng Canny:", bg='white', 
                font=('Arial', 9, 'bold'), fg='#e74c3c').pack(anchor=tk.W, padx=10, pady=(5, 2))
        self.add_slider(params_frame, "  Ngưỡng thấp (Low):", 0, 150, 10, 5, 'canny_low')
        self.add_slider(params_frame, "  Ngưỡng cao (High):", 30, 255, 40, 5, 'canny_high')
        
        # Separator
        ttk.Separator(params_frame, orient='horizontal').pack(fill=tk.X, padx=10, pady=10)
        
        # Sobel threshold
        tk.Label(params_frame, text="🔹 Ngưỡng Sobel:", bg='white', 
                font=('Arial', 9, 'bold'), fg='#3498db').pack(anchor=tk.W, padx=10, pady=(5, 2))
        self.add_slider(params_frame, "  Ngưỡng (Threshold):", 0, 255, 50, 5, 'sobel_threshold')
        
        # Progress bar (không còn nút xử lý)
        progress_frame = tk.Frame(left_panel, bg='white')
        progress_frame.pack(pady=10, padx=10, fill=tk.X)
        
        tk.Label(progress_frame, text="Trạng thái xử lý:", bg='white', 
                font=('Arial', 9)).pack(anchor=tk.W, pady=(0, 5))
        self.progress = ttk.Progressbar(progress_frame, mode='indeterminate')
        self.progress.pack(fill=tk.X)
        
        # Right panel - Images
        right_panel = tk.Frame(main_container, bg='#f0f0f0')
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        # Image display grid
        images_frame = tk.Frame(right_panel, bg='#f0f0f0')
        images_frame.pack(fill=tk.BOTH, expand=True)
        
        # Row 1
        row1 = tk.Frame(images_frame, bg='#f0f0f0')
        row1.pack(fill=tk.BOTH, expand=True, pady=5)
        
        self.create_image_panel(row1, "1. Ảnh mức xám", 'gray')
        self.create_image_panel(row1, "2. Sau làm mịn", 'smooth')
        
        # Row 2
        row2 = tk.Frame(images_frame, bg='#f0f0f0')
        row2.pack(fill=tk.BOTH, expand=True, pady=5)
        
        self.create_image_panel(row2, "3. Ảnh biên", 'edges')
        self.create_image_panel(row2, "⭐ Kết quả tranh vẽ", 'sketch')
        
        # Status bar
        status_frame = tk.Frame(right_panel, bg='white', relief=tk.SUNKEN, borderwidth=1)
        status_frame.pack(fill=tk.X, pady=(10, 0))
        
        self.status_label = tk.Label(status_frame, text="Sẵn sàng. Hãy tải ảnh lên.",
                                     bg='white', fg='#7f8c8d', font=('Arial', 9),
                                     anchor=tk.W, padx=10, pady=5)
        self.status_label.pack(fill=tk.X)
    
    def create_image_panel(self, parent, title, key):
        panel = tk.LabelFrame(parent, text=title, font=('Arial', 9, 'bold'),
                             bg='white', fg='#2c3e50', relief=tk.GROOVE, borderwidth=2)
        panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=5)
        
        canvas = tk.Canvas(panel, bg='#ecf0f1', highlightthickness=0, cursor='hand2')
        canvas.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Bind click event để phóng to
        canvas.bind('<Button-1>', lambda e: self.zoom_image(key))
        
        # Save button
        btn_save = tk.Button(panel, text="💾 Lưu", command=lambda: self.save_image(key),
                            bg='#95a5a6', fg='white', font=('Arial', 8),
                            cursor='hand2', relief=tk.FLAT, state=tk.DISABLED)
        btn_save.pack(pady=5)
        
        self.result_images[key] = {'canvas': canvas, 'image': None, 'photo': None, 'btn': btn_save}
    
    def add_slider(self, parent, label, from_, to, default, resolution, key):
        frame = tk.Frame(parent, bg='white')
        frame.pack(fill=tk.X, padx=10, pady=8)
        
        lbl = tk.Label(frame, text=label, bg='white', font=('Arial', 9))
        lbl.pack(anchor=tk.W)
        
        var = tk.IntVar(value=default)
        slider = tk.Scale(frame, from_=from_, to=to, resolution=resolution,
                         orient=tk.HORIZONTAL, variable=var, bg='white',
                         font=('Arial', 8), sliderlength=20, length=220,
                         command=lambda x: self.on_param_change())
        slider.pack(fill=tk.X)
        
        setattr(self, key, var)
    
    def upload_image(self):
        """Tải ảnh và convert sang float32"""
        file_path = filedialog.askopenfilename(
            title="Chọn ảnh",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.gif")]
        )
        
        if file_path:
            try:
                img = cv2.imread(file_path, cv2.IMREAD_GRAYSCALE)
                
                self.input_image = img
                self.cache = {}  # Clear cache
                
                h, w = self.input_image.shape[:2]
                self.status_label.config(
                    text=f"✓ Đã tải: {file_path.split('/')[-1]} ({w}x{h}px)",
                    fg='#27ae60'
                )
                
                # Xử lý ngay
                self.process_image()
                
            except Exception as e:
                messagebox.showerror("Lỗi", f"Không thể tải ảnh:\n{str(e)}")

    def on_param_change(self):
        """Callback khi thay đổi tham số - tự động xử lý lại"""
        if self.input_image is not None and not self.processing:
            # Delay nhỏ để tránh xử lý quá nhiều khi kéo slider nhanh
            if hasattr(self, '_param_change_timer'):
                self.root.after_cancel(self._param_change_timer)
            self._param_change_timer = self.root.after(300, self.process_image)
    
    def process_image(self):
        if self.input_image is None:
            messagebox.showwarning("Cảnh báo", "Vui lòng tải ảnh trước!")
            return
        
        if self.processing:
            return
        
        self.processing = True
        self.progress.start(10)
        self.status_label.config(text="⏳ Đang xử lý...", fg='#e67e22')
        
        # Process in thread
        thread = threading.Thread(target=self._process_worker, daemon=True)
        thread.start()
    
    def _process_worker(self):
        """Xử lý ảnh trong thread với float32 pipeline"""
        try:
            start_time = time.time()

            # Lấy tham số
            current_params = (
                self.use_bilateral.get(),
                self.edge_method.get(),
                self.smooth_level.get(),
                self.canny_low.get(),
                self.canny_high.get(),
                self.sobel_threshold.get()
            )

            # Check cache
            if current_params == self.last_params and self.cache:
                self.root.after(0, self._update_from_cache)
                return

            self.last_params = current_params
            use_bi, method, smooth, c_low, c_high, s_thresh = current_params

            # ===== 1️⃣ Ảnh gốc =====
            resized = self.input_image  # float32
            gray = rgb_to_gray(resized).astype(np.float32)  # float32

            # ===== 2️⃣ Smoothing =====
            if use_bi:
                smooth_img = bilateral_filter_fast(gray, d=5, sigma_color=50, sigma_space=50)
            else:
                ksize = smooth if smooth % 2 == 1 else smooth + 1
                smooth_img = gaussian_smoothing(gray, ksize=ksize, sigma=1.2)

            # ===== 3️⃣ Edge detection =====
            if method.lower() == "canny":
                edges = canny_edge_detector_custom(
                    self.input_image, sigma=1.2,lowThreshold=c_low / 255.0, highThreshold=c_high / 255.0
                ).astype(np.uint8)

            else:  # Sobel
                edges = sobel_edge_detection(smooth_img)
                edges = np.where(edges > s_thresh, 255, 0).astype(np.uint8)

            # ===== 4️⃣ Sketch =====
            sketch = 255 - edges

            # ===== 5️⃣ Cache =====
            self.cache = {
                'gray': gray,
                'smooth': smooth_img,
                'edges': edges,
                'sketch': sketch
            }

            elapsed = time.time() - start_time
            h, w = gray.shape
            quality_text = f"Full Resolution ({w}x{h}px)"

            # ===== 6️⃣ Update UI =====
            self.root.after(
                0,
                self._update_display,
                gray,
                smooth_img,
                edges,
                sketch,
                method,
                use_bi,
                elapsed,
                quality_text,
                c_low,
                c_high,
                s_thresh
            )

        except Exception as e:
            self.root.after(0, lambda: messagebox.showerror("Lỗi xử lý", str(e)))
            self.root.after(0, lambda: self.status_label.config(text="❌ Lỗi xử lý", fg='#e74c3c'))
        finally:
            self.root.after(0, self._stop_processing)

    
    def _update_from_cache(self):
        gray = self.cache['gray']
        smooth = self.cache['smooth']
        edges = self.cache['edges']
        sketch = self.cache['sketch']
        
        h, w = gray.shape
        quality_text = f"Full Resolution ({w}x{h}px)"
        
        self._update_display(gray, smooth, edges, sketch, 
                           self.edge_method.get(), 
                           self.use_bilateral.get(), 
                           0, quality_text,
                           self.canny_low.get(),
                           self.canny_high.get(),
                           self.sobel_threshold.get())
    
    def _stop_processing(self):
        self.processing = False
        self.progress.stop()
    
    def _update_display(self, gray, smooth, edges, sketch, method, use_bi, elapsed, 
                       quality_text="", c_low=0, c_high=0, s_thresh=0):
        images = {'gray': gray, 'smooth': smooth, 'edges': edges, 'sketch': sketch}
        
        for key, img in images.items():
            self.display_image(key, img)
        
        filter_type = "Bilateral" if use_bi else "Gaussian"
        
        # Hiển thị thông tin chi tiết
        if method.lower() == "canny":
            threshold_info = f"Canny(Low={c_low}, High={c_high})"
        else:
            threshold_info = f"Sobel(Threshold={s_thresh})"
        
        self.status_label.config(
            text=f"✓ Hoàn thành {elapsed:.2f}s | {quality_text} | {threshold_info} | Filter: {filter_type}",
            fg='#27ae60'
        )
    
    def display_image(self, key, img_array):
        if img_array is None:
            return
        
        canvas = self.result_images[key]['canvas']
        
        # Convert to PIL
        img = Image.fromarray(img_array)
        
        # Resize to fit canvas
        canvas.update_idletasks()
        canvas_width = canvas.winfo_width()
        canvas_height = canvas.winfo_height()
        
        if canvas_width > 1 and canvas_height > 1:
            img.thumbnail((canvas_width - 10, canvas_height - 10), Image.Resampling.LANCZOS)
        
        # Display
        photo = ImageTk.PhotoImage(img)
        canvas.delete("all")
        canvas.create_image(canvas_width // 2, canvas_height // 2, image=photo)
        
        # Store references
        self.result_images[key]['image'] = img_array  # Store original array
        self.result_images[key]['photo'] = photo
        self.result_images[key]['btn'].config(state=tk.NORMAL)
    
    def save_image(self, key):
        img_array = self.result_images[key]['image']
        if img_array is None:
            return
        
        file_path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg"), ("All files", "*.*")]
        )
        
        if file_path:
            img = Image.fromarray(img_array)
            img.save(file_path)
            messagebox.showinfo("Thành công", f"Đã lưu ảnh: {file_path.split('/')[-1]}")
    
    def zoom_image(self, key):
        """Phóng to ảnh khi click vào canvas"""
        img_array = self.result_images[key]['image']
        if img_array is None:
            return
        
        # Tạo cửa sổ phóng to
        zoom_window = tk.Toplevel(self.root)
        zoom_window.title(f"🔍 Phóng to - {self.get_image_title(key)}")
        zoom_window.geometry("900x700")
        zoom_window.configure(bg='#2c3e50')
        
        # Frame chứa ảnh
        frame = tk.Frame(zoom_window, bg='#2c3e50')
        frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Canvas với scrollbar
        canvas_frame = tk.Frame(frame, bg='white')
        canvas_frame.pack(fill=tk.BOTH, expand=True)
        
        canvas = tk.Canvas(canvas_frame, bg='#ecf0f1', highlightthickness=0)
        
        h_scrollbar = tk.Scrollbar(canvas_frame, orient=tk.HORIZONTAL, command=canvas.xview)
        v_scrollbar = tk.Scrollbar(canvas_frame, orient=tk.VERTICAL, command=canvas.yview)
        
        canvas.configure(xscrollcommand=h_scrollbar.set, yscrollcommand=v_scrollbar.set)
        
        v_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        h_scrollbar.pack(side=tk.BOTTOM, fill=tk.X)
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        # Hiển thị ảnh gốc (không resize)
        img = Image.fromarray(img_array)
        photo = ImageTk.PhotoImage(img)
        
        canvas.create_image(0, 0, anchor=tk.NW, image=photo)
        canvas.image = photo  # Keep reference
        
        # Cấu hình scroll region
        canvas.config(scrollregion=canvas.bbox(tk.ALL))
        
        # Thông tin ảnh
        info_frame = tk.Frame(zoom_window, bg='#34495e')
        info_frame.pack(fill=tk.X, padx=10, pady=(0, 10))
        
        h, w = img_array.shape[:2]
        info_text = f"Kích thước: {w}x{h}px | Click chuột phải để lưu"
        info_label = tk.Label(info_frame, text=info_text, bg='#34495e', fg='white',
                             font=('Arial', 10), pady=8)
        info_label.pack()
        
        # Nút đóng
        btn_close = tk.Button(zoom_window, text="✖ Đóng", command=zoom_window.destroy,
                             bg='#e74c3c', fg='white', font=('Arial', 10, 'bold'),
                             cursor='hand2', relief=tk.FLAT, padx=20, pady=8)
        btn_close.pack(pady=(0, 10))
        
        # Bind chuột phải để lưu ảnh
        canvas.bind('<Button-3>', lambda e: self.save_image(key))
        
        # Zoom với con lăn chuột
        def zoom_with_wheel(event):
            if event.delta > 0 or event.num == 4:
                scale = 1.1
            else:
                scale = 0.9
            
            # Get current image
            current_img = Image.fromarray(img_array)
            new_size = (int(current_img.width * scale), int(current_img.height * scale))
            
            if new_size[0] > 50 and new_size[1] > 50:  # Minimum size
                resized = current_img.resize(new_size, Image.Resampling.LANCZOS)
                new_photo = ImageTk.PhotoImage(resized)
                
                canvas.delete("all")
                canvas.create_image(0, 0, anchor=tk.NW, image=new_photo)
                canvas.image = new_photo
                canvas.config(scrollregion=canvas.bbox(tk.ALL))
        
        # Bind zoom (Windows/Linux: MouseWheel, Mac: Button-4/5)
        canvas.bind('<MouseWheel>', zoom_with_wheel)
        canvas.bind('<Button-4>', zoom_with_wheel)
        canvas.bind('<Button-5>', zoom_with_wheel)
        
        # Focus vào cửa sổ
        zoom_window.focus_set()
    
    def get_image_title(self, key):
        """Lấy tên hiển thị của ảnh"""
        titles = {
            'gray': 'Ảnh mức xám',
            'smooth': 'Sau khi làm mịn',
            'edges': 'Ảnh biên',
            'sketch': 'Kết quả tranh vẽ'
        }
        return titles.get(key, key)


# ============================================================
# CHẠY ỨNG DỤNG
# ============================================================
if __name__ == "__main__":
    root = tk.Tk()
    app = SketchApp(root)
    root.mainloop()