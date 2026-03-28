"""
Görüntü İşleme Stüdyosu — PyQt5  
Sampling · Gaussian · Kuantalama · Histogram · Kenar · Morfoloji
"""

import sys
import os
import numpy as np
import cv2

import matplotlib
matplotlib.use("Qt5Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QSlider, QComboBox, QFileDialog, QGroupBox,
    QScrollArea, QSplitter, QStatusBar, QMenuBar, QAction, QToolBar,
    QStackedWidget, QGridLayout, QFrame, QSizePolicy, QSpinBox,
    QCheckBox, QMessageBox, QTabWidget
)
from PyQt5.QtCore import Qt, QSize, QTimer
from PyQt5.QtGui import (
    QImage, QPixmap, QIcon, QFont, QPalette, QColor, QPainter,
    QLinearGradient, QBrush, QPen
)


# ─────────────────────────────────────────────────────────────────────────────
#  Yardımcı: NumPy -> QPixmap
# ─────────────────────────────────────────────────────────────────────────────
def np_to_qpixmap(img):
    """BGR veya Grayscale numpy dizisini QPixmap'e çevir."""
    if img is None:
        return QPixmap()
    if len(img.shape) == 2:  # Grayscale
        h, w = img.shape
        bytes_per_line = w
        qimg = QImage(img.data.tobytes(), w, h, bytes_per_line, QImage.Format_Grayscale8)
    else:  # BGR
        h, w, ch = img.shape
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        bytes_per_line = ch * w
        qimg = QImage(rgb.data.tobytes(), w, h, bytes_per_line, QImage.Format_RGB888)
    return QPixmap.fromImage(qimg)


def psnr(a, b):
    """İki görüntü arasındaki PSNR değerini hesapla."""
    mse = np.mean((a.astype(np.float32) - b.astype(np.float32)) ** 2)
    if mse == 0:
        return float("inf")
    return 20 * np.log10(255.0 / np.sqrt(mse))


# ─────────────────────────────────────────────────────────────────────────────
#  DARK THEME STYLE SHEET
# ─────────────────────────────────────────────────────────────────────────────
DARK_STYLE = """
QMainWindow {
    background-color: #0d1117;
}
QWidget {
    background-color: #0d1117;
    color: #c9d1d9;
    font-family: 'Segoe UI', 'Inter', sans-serif;
    font-size: 13px;
}
QMenuBar {
    background-color: #161b22;
    color: #c9d1d9;
    border-bottom: 1px solid #30363d;
    padding: 4px;
    font-size: 13px;
}
QMenuBar::item:selected {
    background-color: #1f6feb;
    border-radius: 4px;
}
QMenu {
    background-color: #161b22;
    color: #c9d1d9;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 4px;
}
QMenu::item:selected {
    background-color: #1f6feb;
    border-radius: 4px;
}
QToolBar {
    background-color: #161b22;
    border-bottom: 1px solid #30363d;
    padding: 4px 8px;
    spacing: 6px;
}
QPushButton {
    background-color: #21262d;
    color: #c9d1d9;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 8px 16px;
    font-weight: 500;
    min-height: 20px;
}
QPushButton:hover {
    background-color: #30363d;
    border-color: #8b949e;
}
QPushButton:pressed {
    background-color: #1f6feb;
    border-color: #1f6feb;
    color: white;
}
QPushButton#primary {
    background-color: #238636;
    border-color: #238636;
    color: white;
    font-weight: 600;
}
QPushButton#primary:hover {
    background-color: #2ea043;
}
QPushButton#danger {
    background-color: #da3633;
    border-color: #da3633;
    color: white;
}
QPushButton#danger:hover {
    background-color: #f85149;
}
QGroupBox {
    background-color: #161b22;
    border: 1px solid #30363d;
    border-radius: 8px;
    margin-top: 12px;
    padding: 16px 12px 12px 12px;
    font-weight: 600;
    font-size: 13px;
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    padding: 4px 12px;
    color: #58a6ff;
    background-color: #161b22;
    border-radius: 4px;
}
QSlider::groove:horizontal {
    background: #21262d;
    height: 6px;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #58a6ff;
    border: 2px solid #1f6feb;
    width: 16px;
    height: 16px;
    margin: -6px 0;
    border-radius: 9px;
}
QSlider::sub-page:horizontal {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 #1f6feb, stop:1 #58a6ff);
    border-radius: 3px;
}
QComboBox {
    background-color: #21262d;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 6px 12px;
    color: #c9d1d9;
    min-height: 20px;
}
QComboBox:hover {
    border-color: #58a6ff;
}
QComboBox::drop-down {
    border: none;
    padding-right: 8px;
}
QComboBox QAbstractItemView {
    background-color: #161b22;
    color: #c9d1d9;
    border: 1px solid #30363d;
    selection-background-color: #1f6feb;
    border-radius: 6px;
}
QSpinBox {
    background-color: #21262d;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 4px 8px;
    color: #c9d1d9;
}
QSpinBox:hover {
    border-color: #58a6ff;
}
QTabWidget::pane {
    background-color: #161b22;
    border: 1px solid #30363d;
    border-radius: 0 0 8px 8px;
    top: -1px;
}
QTabBar::tab {
    background-color: #0d1117;
    color: #8b949e;
    border: 1px solid #30363d;
    border-bottom: none;
    padding: 8px 20px;
    margin-right: 2px;
    border-radius: 6px 6px 0 0;
    font-weight: 500;
}
QTabBar::tab:selected {
    background-color: #161b22;
    color: #58a6ff;
    border-bottom: 2px solid #58a6ff;
    font-weight: 600;
}
QTabBar::tab:hover:!selected {
    background-color: #21262d;
    color: #c9d1d9;
}
QScrollArea {
    border: none;
    background: #0d1117;
}
QStatusBar {
    background-color: #161b22;
    color: #8b949e;
    border-top: 1px solid #30363d;
    font-size: 12px;
    padding: 4px;
}
QLabel#title {
    color: #58a6ff;
    font-size: 15px;
    font-weight: 700;
}
QLabel#subtitle {
    color: #8b949e;
    font-size: 11px;
}
QLabel#metric {
    color: #3fb950;
    font-size: 12px;
    font-weight: 600;
    background-color: #0d1117;
    border: 1px solid #238636;
    border-radius: 4px;
    padding: 4px 8px;
}
QCheckBox {
    color: #c9d1d9;
    spacing: 8px;
}
QCheckBox::indicator {
    width: 16px;
    height: 16px;
    border: 1px solid #30363d;
    border-radius: 4px;
    background-color: #21262d;
}
QCheckBox::indicator:checked {
    background-color: #1f6feb;
    border-color: #1f6feb;
}
QFrame#separator {
    background-color: #30363d;
    max-height: 1px;
}
"""


# ─────────────────────────────────────────────────────────────────────────────
#  ImageViewer — Etkileşimli görüntü gösterim widget'ı
# ─────────────────────────────────────────────────────────────────────────────
class ImageViewer(QLabel):
    """Görüntüyü merkeze hizalı, ölçekli olarak gösterir.
    Kırpma dikdörtgeni çizme ve fırça ile silme modlarını destekler."""

    # Modlar
    MODE_NONE = 0
    MODE_CROP = 1
    MODE_ERASE = 2

    def __init__(self, title="", parent=None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        self.setMinimumSize(200, 200)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setStyleSheet("""
            background-color: #0d1117;
            border: 1px solid #21262d;
            border-radius: 8px;
        """)
        self._title = title
        self._pixmap = None
        self._mode = self.MODE_NONE
        self._main_window = None  # PhotoshopApp referansı

        # Kırpma değişkenleri
        self._crop_start = None
        self._crop_end = None
        self._is_dragging = False

        # Silme değişkenleri
        self._brush_size = 20
        self._erase_color = (0, 0, 0)  # BGR siyah
        self._erase_mask = None  # Inpaint için mask
        self._erase_mode_type = "inpaint"  # "inpaint" veya "color"
        self._original_backup = None  # Silme öncesi yedek

        self.setMouseTracking(True)

        if title:
            self.setText(f"<span style='color:#8b949e; font-size:13px;'>{title}</span>")

    def set_main_window(self, mw):
        self._main_window = mw

    def set_mode(self, mode):
        self._mode = mode
        self._crop_start = None
        self._crop_end = None
        self._is_dragging = False
        if mode == self.MODE_CROP:
            self.setCursor(Qt.CrossCursor)
        elif mode == self.MODE_ERASE:
            self.setCursor(Qt.CrossCursor)
        else:
            self.setCursor(Qt.ArrowCursor)
        self._update_display()

    def set_image(self, pixmap_or_np):
        if isinstance(pixmap_or_np, np.ndarray):
            pixmap_or_np = np_to_qpixmap(pixmap_or_np)
        self._pixmap = pixmap_or_np
        self._update_display()

    def _get_image_rect(self):
        """Ölçeklenmiş görüntünün widget içindeki konumunu döndürür."""
        if self._pixmap is None or self._pixmap.isNull():
            return None
        scaled = self._pixmap.scaled(
            self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
        )
        x = (self.width() - scaled.width()) // 2
        y = (self.height() - scaled.height()) // 2
        return (x, y, scaled.width(), scaled.height())

    def _widget_to_image(self, pos):
        """Widget koordinatlarını orijinal görüntü koordinatlarına çevirir."""
        rect = self._get_image_rect()
        if rect is None or self._pixmap is None:
            return None
        ix, iy, iw, ih = rect
        # Ölçeklenmiş görüntü üzerindeki konum
        rx = pos.x() - ix
        ry = pos.y() - iy
        if rx < 0 or ry < 0 or rx >= iw or ry >= ih:
            return None
        # Orijinal boyutlara ölçekle
        orig_w = self._pixmap.width()
        orig_h = self._pixmap.height()
        ox = int(rx * orig_w / iw)
        oy = int(ry * orig_h / ih)
        return (max(0, min(ox, orig_w - 1)), max(0, min(oy, orig_h - 1)))

    def _update_display(self):
        if self._pixmap and not self._pixmap.isNull():
            scaled = self._pixmap.scaled(
                self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation
            )
            # Kırpma dikdörtgeni çiz
            if self._mode == self.MODE_CROP and self._crop_start and self._crop_end:
                display = scaled.copy()
                painter = QPainter(display)
                painter.setRenderHint(QPainter.Antialiasing)
                # Yarı saydam overlay
                pen = QPen(QColor("#58a6ff"), 2, Qt.DashLine)
                painter.setPen(pen)
                brush = QBrush(QColor(88, 166, 255, 40))
                painter.setBrush(brush)
                rect = self._get_image_rect()
                if rect:
                    ix, iy, iw, ih = rect
                    orig_w = self._pixmap.width()
                    orig_h = self._pixmap.height()
                    # Orijinal koordinatları ölçeklenmiş koordinatlara çevir
                    sx = int(self._crop_start[0] * iw / orig_w)
                    sy = int(self._crop_start[1] * ih / orig_h)
                    ex = int(self._crop_end[0] * iw / orig_w)
                    ey = int(self._crop_end[1] * ih / orig_h)
                    from PyQt5.QtCore import QRect as QR
                    painter.drawRect(QR(
                        min(sx, ex), min(sy, ey),
                        abs(ex - sx), abs(ey - sy)
                    ))
                painter.end()
                super().setPixmap(display)
            else:
                super().setPixmap(scaled)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._update_display()

    def mousePressEvent(self, event):
        if event.button() != Qt.LeftButton or self._pixmap is None:
            return
        pos = self._widget_to_image(event.pos())
        if pos is None:
            return

        if self._mode == self.MODE_CROP:
            self._crop_start = pos
            self._crop_end = pos
            self._is_dragging = True
        elif self._mode == self.MODE_ERASE:
            self._is_dragging = True
            self._erase_at(pos)

    def mouseMoveEvent(self, event):
        if not self._is_dragging or self._pixmap is None:
            return
        pos = self._widget_to_image(event.pos())
        if pos is None:
            return

        if self._mode == self.MODE_CROP:
            self._crop_end = pos
            self._update_display()
        elif self._mode == self.MODE_ERASE:
            self._erase_at(pos)

    def mouseReleaseEvent(self, event):
        if event.button() != Qt.LeftButton:
            return
        self._is_dragging = False

    def _erase_at(self, pos):
        """Verilen konumda fırça ile mask biriktir ve overlay göster."""
        if self._main_window is None or self._main_window.original is None:
            return
        img = self._main_window.original
        x, y = pos
        r = self._brush_size // 2
        h, w = img.shape[:2]

        # İlk kullanımda mask ve yedek oluştur
        if self._erase_mask is None:
            self._erase_mask = np.zeros((h, w), dtype=np.uint8)
            self._original_backup = img.copy()

        # Mask'ı güncelle (dairesel fırça)
        cv2.circle(self._erase_mask, (x, y), r, 255, -1)

        # Overlay ile işaretli görüntü göster
        overlay = img.copy()
        # Maskelenmiş bölgeleri kırmızı yarı saydam göster
        red_overlay = overlay.copy()
        if len(red_overlay.shape) == 3:
            red_overlay[self._erase_mask > 0] = (0, 0, 200)
        else:
            red_overlay[self._erase_mask > 0] = 200
        alpha = 0.5
        display = cv2.addWeighted(overlay, 1 - alpha, red_overlay, alpha, 0)
        # Sadece maskelenmiş bölgelerde overlay uygula
        mask_3ch = self._erase_mask > 0
        result = img.copy()
        if len(result.shape) == 3:
            result[mask_3ch] = display[mask_3ch]
        else:
            result[mask_3ch] = display[mask_3ch]
        self.set_image(result)

    def get_crop_rect(self):
        """Kırpma dikdörtgenini (x1, y1, x2, y2) olarak döndürür."""
        if self._crop_start and self._crop_end:
            x1 = min(self._crop_start[0], self._crop_end[0])
            y1 = min(self._crop_start[1], self._crop_end[1])
            x2 = max(self._crop_start[0], self._crop_end[0])
            y2 = max(self._crop_start[1], self._crop_end[1])
            if x2 - x1 > 5 and y2 - y1 > 5:
                return (x1, y1, x2, y2)
        return None

    def clear_image(self):
        self._pixmap = None
        self._crop_start = None
        self._crop_end = None
        if self._title:
            self.setText(f"<span style='color:#8b949e;'>{self._title}</span>")
        else:
            self.clear()


# ─────────────────────────────────────────────────────────────────────────────
#  Slider oluşturucu yardımcı
# ─────────────────────────────────────────────────────────────────────────────
def make_slider_row(label_text, min_val, max_val, default, callback,
                    suffix="", odd_only=False):
    """Etiket + Slider + Değer etiketi içeren bir satır oluşturur."""
    row = QHBoxLayout()
    lbl = QLabel(label_text)
    lbl.setFixedWidth(130)

    slider = QSlider(Qt.Horizontal)
    slider.setMinimum(min_val)
    slider.setMaximum(max_val)
    slider.setValue(default)
    slider.setFixedHeight(22)

    val_lbl = QLabel(f"{default}{suffix}")
    val_lbl.setFixedWidth(55)
    val_lbl.setAlignment(Qt.AlignCenter)
    val_lbl.setStyleSheet("color: #58a6ff; font-weight: 600;")

    def on_change(v):
        if odd_only and v % 2 == 0:
            v = v + 1
            slider.blockSignals(True)
            slider.setValue(v)
            slider.blockSignals(False)
        val_lbl.setText(f"{v}{suffix}")
        callback(v)

    slider.valueChanged.connect(on_change)
    row.addWidget(lbl)
    row.addWidget(slider)
    row.addWidget(val_lbl)
    return row, slider, val_lbl


# ─────────────────────────────────────────────────────────────────────────────
#  ANA PENCERE
# ─────────────────────────────────────────────────────────────────────────────
class PhotoshopApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Görüntü İşleme Stüdyosu")
        self.setMinimumSize(1280, 780)
        self.resize(1440, 860)

        self.original = None   # BGR numpy
        self.processed = None  # BGR veya Gray numpy
        self.gray = None       # Grayscale

        # Kamera değişkenleri
        self._cap = None
        self._camera_active = False
        self._live_process = False
        self._camera_timer = QTimer(self)
        self._camera_timer.timeout.connect(self._camera_tick)

        self._build_menu()
        self._build_toolbar()
        self._build_ui()
        self._build_statusbar()

        # Varsayılan olarak ornek.jpg'yi yükle
        default_path = os.path.join(os.path.dirname(__file__), "ornek.jpg")
        if os.path.isfile(default_path):
            self._load_image(default_path)

    # ── Menü ────────────────────────────────────────────────────────────────
    def _build_menu(self):
        menu = self.menuBar()

        file_menu = menu.addMenu("Dosya")
        act_open = QAction("Görüntü Aç", self)
        act_open.setShortcut("Ctrl+O")
        act_open.triggered.connect(self._open_file)
        file_menu.addAction(act_open)

        act_save = QAction("İşlenmiş Görüntüyü Kaydet", self)
        act_save.setShortcut("Ctrl+S")
        act_save.triggered.connect(self._save_file)
        file_menu.addAction(act_save)

        file_menu.addSeparator()
        act_exit = QAction("Çıkış", self)
        act_exit.setShortcut("Ctrl+Q")
        act_exit.triggered.connect(self.close)
        file_menu.addAction(act_exit)

    # ── Toolbar ─────────────────────────────────────────────────────────────
    def _build_toolbar(self):
        toolbar = QToolBar("Ana Araçlar")
        toolbar.setIconSize(QSize(20, 20))
        toolbar.setMovable(False)
        self.addToolBar(toolbar)

        btn_open = QPushButton("📂 Aç")
        btn_open.setObjectName("primary")
        btn_open.clicked.connect(self._open_file)
        toolbar.addWidget(btn_open)

        btn_save = QPushButton("💾 Kaydet")
        btn_save.clicked.connect(self._save_file)
        toolbar.addWidget(btn_save)

        btn_reset = QPushButton("🔄 Sıfırla")
        btn_reset.setObjectName("danger")
        btn_reset.clicked.connect(self._reset)
        toolbar.addWidget(btn_reset)

        # Ayırıcı
        sep = QFrame()
        sep.setFrameShape(QFrame.VLine)
        sep.setStyleSheet("color: #30363d;")
        toolbar.addWidget(sep)

        # Kamera butonları
        self.btn_camera = QPushButton("📷 Kamera Aç")
        self.btn_camera.setStyleSheet("""
            QPushButton {
                background-color: #1f6feb;
                color: white;
                border: 1px solid #388bfd;
                border-radius: 6px;
                padding: 8px 16px;
                font-weight: 600;
            }
            QPushButton:hover { background-color: #388bfd; }
        """)
        self.btn_camera.clicked.connect(self._toggle_camera)
        toolbar.addWidget(self.btn_camera)

        self.btn_capture = QPushButton("📸 Yakala")
        self.btn_capture.setStyleSheet("""
            QPushButton {
                background-color: #8957e5;
                color: white;
                border: 1px solid #a371f7;
                border-radius: 6px;
                padding: 8px 16px;
                font-weight: 600;
            }
            QPushButton:hover { background-color: #a371f7; }
        """)
        self.btn_capture.clicked.connect(self._capture_frame)
        self.btn_capture.setEnabled(False)
        toolbar.addWidget(self.btn_capture)

        self._chk_live = QCheckBox("Canlı İşlem")
        self._chk_live.setStyleSheet("color: #f0883e; font-weight: 600; padding: 0 8px;")
        self._chk_live.toggled.connect(self._toggle_live)
        self._chk_live.setEnabled(False)
        toolbar.addWidget(self._chk_live)

        # Toolbar'da boşluk bırak
        spacer = QWidget()
        spacer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        toolbar.addWidget(spacer)

        self.lbl_file = QLabel("Dosya yüklenmedi")
        self.lbl_file.setStyleSheet("color: #8b949e; padding-right: 12px;")
        toolbar.addWidget(self.lbl_file)

    # ── Status bar ──────────────────────────────────────────────────────────
    def _build_statusbar(self):
        self.status = QStatusBar()
        self.setStatusBar(self.status)
        self.status.showMessage("Bir görüntü açarak başlayın  (Ctrl+O)")

    # ── Ana UI ──────────────────────────────────────────────────────────────
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(8, 8, 8, 8)
        main_layout.setSpacing(8)

        # ─── SOL PANEL: Araçlar (Tablar) ────────────────────────────────────
        left_panel = QWidget()
        left_panel.setFixedWidth(340)
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(0, 0, 0, 0)

        self.tabs = QTabWidget()
        left_layout.addWidget(self.tabs)

        self._build_tab_sampling()
        self._build_tab_gaussian()
        self._build_tab_quantization()
        self._build_tab_enhancement()
        self._build_tab_edge()
        self._build_tab_morphology()
        self._build_tab_editing()

        # ─── SAĞ PANEL: Görüntüler + Grafikler ──────────────────────────────
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)

        # Üst: Görüntüler
        viewers_layout = QHBoxLayout()

        self.viewer_orig = ImageViewer("Orijinal Görüntü")
        self.viewer_orig.set_main_window(self)
        self.viewer_proc = ImageViewer("İşlenmiş Görüntü")

        viewers_layout.addWidget(self.viewer_orig)
        viewers_layout.addWidget(self.viewer_proc)

        right_layout.addLayout(viewers_layout, stretch=3)

        # Metrikler satırı
        metrics_row = QHBoxLayout()
        metrics_row.setSpacing(12)

        self.lbl_size = QLabel("Boyut: —")
        self.lbl_size.setObjectName("metric")

        self.lbl_psnr = QLabel("PSNR: —")
        self.lbl_psnr.setObjectName("metric")

        self.lbl_mse = QLabel("MSE: —")
        self.lbl_mse.setObjectName("metric")

        self.lbl_info = QLabel("İşlem: —")
        self.lbl_info.setObjectName("metric")

        metrics_row.addWidget(self.lbl_size)
        metrics_row.addWidget(self.lbl_psnr)
        metrics_row.addWidget(self.lbl_mse)
        metrics_row.addWidget(self.lbl_info)
        metrics_row.addStretch()

        right_layout.addLayout(metrics_row)

        # Alt: Matplotlib Grafikleri
        self._build_graph_panel(right_layout)

        main_layout.addWidget(left_panel)
        main_layout.addWidget(right_panel, stretch=1)

    # ── TAB 1 — Örnekleme (Sampling) ────────────────────────────────────────
    def _build_tab_sampling(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)

        grp = QGroupBox("📐 Örnekleme (Sampling)")
        grp_layout = QVBoxLayout(grp)

        desc = QLabel("Çözünürlüğü azaltıp tekrar büyütür.\nFaktör büyüdükçe pikselleşme artar.")
        desc.setObjectName("subtitle")
        desc.setWordWrap(True)
        grp_layout.addWidget(desc)

        self._sampling_factor = 2
        row, self._sl_sampling, _ = make_slider_row(
            "Faktör (1/n):", 1, 50, 2, self._on_sampling_change, suffix="x"
        )
        grp_layout.addLayout(row)

        lbl_interp = QLabel("İnterpolasyon:")
        self._cmb_interp = QComboBox()
        self._cmb_interp.addItems(["NEAREST", "LINEAR", "CUBIC", "AREA", "LANCZOS4"])
        self._cmb_interp.currentIndexChanged.connect(lambda: self._apply_sampling())
        interp_row = QHBoxLayout()
        interp_row.addWidget(lbl_interp)
        interp_row.addWidget(self._cmb_interp)
        grp_layout.addLayout(interp_row)

        btn = QPushButton("▶  Uygula")
        btn.setObjectName("primary")
        btn.clicked.connect(self._apply_sampling)
        grp_layout.addWidget(btn)

        layout.addWidget(grp)
        layout.addStretch()
        self.tabs.addTab(tab, "Sampling")

    def _on_sampling_change(self, v):
        self._sampling_factor = v

    def _apply_sampling(self):
        if self.original is None:
            return
        f = self._sampling_factor
        h, w = self.original.shape[:2]

        interp_map = {
            0: cv2.INTER_NEAREST,
            1: cv2.INTER_LINEAR,
            2: cv2.INTER_CUBIC,
            3: cv2.INTER_AREA,
            4: cv2.INTER_LANCZOS4,
        }
        interp = interp_map.get(self._cmb_interp.currentIndex(), cv2.INTER_NEAREST)

        small = cv2.resize(self.original, (max(1, w // f), max(1, h // f)),
                           interpolation=interp)
        big = cv2.resize(small, (w, h), interpolation=interp)
        self.processed = big
        self._update_views(f"Sampling 1/{f}  ({self._cmb_interp.currentText()})")

    # ── TAB 2 — Gaussian & Median Blur ──────────────────────────────────────
    def _build_tab_gaussian(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)

        grp = QGroupBox("🌫 Blur Filtreleri")
        grp_layout = QVBoxLayout(grp)

        desc = QLabel("Gaussian ve Median filtreleri.\nÇekirdek büyüdükçe bulanıklık artar.")
        desc.setObjectName("subtitle")
        desc.setWordWrap(True)
        grp_layout.addWidget(desc)

        # Filtre tipi seçimi
        lbl_type = QLabel("Filtre Tipi:")
        self._cmb_blur = QComboBox()
        self._cmb_blur.addItems(["Gaussian Blur", "Median Blur", "Bilateral Filtre"])
        self._cmb_blur.currentIndexChanged.connect(lambda: self._apply_blur())
        type_row = QHBoxLayout()
        type_row.addWidget(lbl_type)
        type_row.addWidget(self._cmb_blur)
        grp_layout.addLayout(type_row)

        self._blur_kernel = 5
        row, self._sl_blur, _ = make_slider_row(
            "Çekirdek (k×k):", 1, 55, 5, self._on_blur_change, suffix="", odd_only=True
        )
        grp_layout.addLayout(row)

        # Gürültü ekleme seçeneği
        self._chk_noise = QCheckBox("Yapay gürültü ekle (±30)")
        grp_layout.addWidget(self._chk_noise)

        btn = QPushButton("▶  Uygula")
        btn.setObjectName("primary")
        btn.clicked.connect(self._apply_blur)
        grp_layout.addWidget(btn)

        layout.addWidget(grp)
        layout.addStretch()
        self.tabs.addTab(tab, "Blur")

    def _on_blur_change(self, v):
        if v % 2 == 0:
            v += 1
        self._blur_kernel = v

    def _apply_blur(self):
        if self.original is None:
            return
        k = self._blur_kernel
        if k % 2 == 0:
            k += 1

        src = self.gray.copy() if self.gray is not None else cv2.cvtColor(self.original, cv2.COLOR_BGR2GRAY)

        if self._chk_noise.isChecked():
            rng = np.random.default_rng(42)
            noise = rng.integers(-30, 30, src.shape, dtype=np.int16)
            src = np.clip(src.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        idx = self._cmb_blur.currentIndex()
        if idx == 0:  # Gaussian
            result = cv2.GaussianBlur(src, (k, k), 0)
            name = f"Gaussian Blur {k}×{k}"
        elif idx == 1:  # Median
            result = cv2.medianBlur(src, k)
            name = f"Median Blur {k}×{k}"
        else:  # Bilateral
            result = cv2.bilateralFilter(src, k, 75, 75)
            name = f"Bilateral Filtre d={k}"

        self.processed = result
        self._update_views(name)

    # ── TAB 3 — Kuantalama (Quantization) ───────────────────────────────────
    def _build_tab_quantization(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)

        grp = QGroupBox("🎨 Kuantalama (Quantization)")
        grp_layout = QVBoxLayout(grp)

        desc = QLabel("Bit derinliğini azaltarak renk seviyesini düşürür.\nDüşük bit = posterize efekt.")
        desc.setObjectName("subtitle")
        desc.setWordWrap(True)
        grp_layout.addWidget(desc)

        self._quant_bits = 4
        row, self._sl_quant, _ = make_slider_row(
            "Bit Derinliği:", 1, 8, 4, self._on_quant_change, suffix=" bit"
        )
        grp_layout.addLayout(row)

        # Bilgi etiketi
        self._lbl_quant_info = QLabel("Seviye: 16  |  Adım: 16")
        self._lbl_quant_info.setStyleSheet("color: #f0883e; font-size: 12px;")
        grp_layout.addWidget(self._lbl_quant_info)

        self._chk_quant_color = QCheckBox("Renkli (RGB) kuantalama")
        grp_layout.addWidget(self._chk_quant_color)

        btn = QPushButton("▶  Uygula")
        btn.setObjectName("primary")
        btn.clicked.connect(self._apply_quantization)
        grp_layout.addWidget(btn)

        layout.addWidget(grp)
        layout.addStretch()
        self.tabs.addTab(tab, "Kuantalama")

    def _on_quant_change(self, v):
        self._quant_bits = v
        levels = 2 ** v
        step = 256 // levels
        self._lbl_quant_info.setText(f"Seviye: {levels}  |  Adım: {step}")

    def _apply_quantization(self):
        if self.original is None:
            return
        b = self._quant_bits
        levels = 2 ** b
        step = 256 // levels

        if self._chk_quant_color.isChecked():
            result = (self.original // step) * step
        else:
            result = (self.gray // step) * step

        self.processed = result
        self._update_views(f"Kuantalama {b}-bit  ({levels} seviye, adım={step})")

    # ── TAB 4 — Kontrast İyileştirme ────────────────────────────────────────
    def _build_tab_enhancement(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)

        grp = QGroupBox("✨ Kontrast İyileştirme")
        grp_layout = QVBoxLayout(grp)

        desc = QLabel("Histogram Eşitleme ve CLAHE.\nDüşük kontrastlı görüntüleri iyileştirir.")
        desc.setObjectName("subtitle")
        desc.setWordWrap(True)
        grp_layout.addWidget(desc)

        lbl_type = QLabel("Yöntem:")
        self._cmb_enhance = QComboBox()
        self._cmb_enhance.addItems([
            "Histogram Eşitleme (Global)",
            "CLAHE (Adaptif)",
        ])
        type_row = QHBoxLayout()
        type_row.addWidget(lbl_type)
        type_row.addWidget(self._cmb_enhance)
        grp_layout.addLayout(type_row)

        self._clahe_clip = 2.0
        row, self._sl_clahe, _ = make_slider_row(
            "CLAHE clipLimit:", 1, 40, 20, self._on_clahe_change, suffix=""
        )
        grp_layout.addLayout(row)

        self._lbl_clahe_val = QLabel("clipLimit: 2.0")
        self._lbl_clahe_val.setStyleSheet("color: #3fb950; font-size: 12px;")
        grp_layout.addWidget(self._lbl_clahe_val)

        btn = QPushButton("▶  Uygula")
        btn.setObjectName("primary")
        btn.clicked.connect(self._apply_enhancement)
        grp_layout.addWidget(btn)

        layout.addWidget(grp)
        layout.addStretch()
        self.tabs.addTab(tab, "Kontrast")

    def _on_clahe_change(self, v):
        self._clahe_clip = v / 10.0
        self._lbl_clahe_val.setText(f"clipLimit: {self._clahe_clip:.1f}")

    def _apply_enhancement(self):
        if self.gray is None:
            return
        idx = self._cmb_enhance.currentIndex()
        if idx == 0:
            result = cv2.equalizeHist(self.gray)
            name = "Histogram Eşitleme (Global)"
        else:
            clahe = cv2.createCLAHE(
                clipLimit=self._clahe_clip, tileGridSize=(8, 8)
            )
            result = clahe.apply(self.gray)
            name = f"CLAHE (clip={self._clahe_clip:.1f})"

        self.processed = result
        self._update_views(name)

    # ── TAB 5 — Kenar Algılama ──────────────────────────────────────────────
    def _build_tab_edge(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)

        grp = QGroupBox("🔲 Kenar Algılama")
        grp_layout = QVBoxLayout(grp)

        desc = QLabel("Canny, Sobel ve Laplacian kenar algılama.\nGörüntüdeki kenarları bulur.")
        desc.setObjectName("subtitle")
        desc.setWordWrap(True)
        grp_layout.addWidget(desc)

        lbl_type = QLabel("Algoritma:")
        self._cmb_edge = QComboBox()
        self._cmb_edge.addItems([
            "Canny", "Sobel X", "Sobel Y", "Sobel Birleşik", "Laplacian"
        ])
        type_row = QHBoxLayout()
        type_row.addWidget(lbl_type)
        type_row.addWidget(self._cmb_edge)
        grp_layout.addLayout(type_row)

        self._canny_low = 50
        self._canny_high = 150
        row1, self._sl_canny_low, _ = make_slider_row(
            "Canny Alt Eşik:", 0, 255, 50, self._on_canny_low, suffix=""
        )
        row2, self._sl_canny_high, _ = make_slider_row(
            "Canny Üst Eşik:", 0, 255, 150, self._on_canny_high, suffix=""
        )
        grp_layout.addLayout(row1)
        grp_layout.addLayout(row2)

        btn = QPushButton("▶  Uygula")
        btn.setObjectName("primary")
        btn.clicked.connect(self._apply_edge)
        grp_layout.addWidget(btn)

        layout.addWidget(grp)
        layout.addStretch()
        self.tabs.addTab(tab, "Kenar")

    def _on_canny_low(self, v):
        self._canny_low = v

    def _on_canny_high(self, v):
        self._canny_high = v

    def _apply_edge(self):
        if self.gray is None:
            return
        idx = self._cmb_edge.currentIndex()
        if idx == 0:  # Canny
            result = cv2.Canny(self.gray, self._canny_low, self._canny_high)
            name = f"Canny [{self._canny_low}–{self._canny_high}]"
        elif idx == 1:  # Sobel X
            sx = cv2.Sobel(self.gray, cv2.CV_64F, 1, 0, ksize=3)
            result = np.clip(np.abs(sx) / np.abs(sx).max() * 255, 0, 255).astype(np.uint8)
            name = "Sobel X (Yatay Kenarlar)"
        elif idx == 2:  # Sobel Y
            sy = cv2.Sobel(self.gray, cv2.CV_64F, 0, 1, ksize=3)
            result = np.clip(np.abs(sy) / np.abs(sy).max() * 255, 0, 255).astype(np.uint8)
            name = "Sobel Y (Dikey Kenarlar)"
        elif idx == 3:  # Sobel Combined
            sx = cv2.Sobel(self.gray, cv2.CV_64F, 1, 0, ksize=3)
            sy = cv2.Sobel(self.gray, cv2.CV_64F, 0, 1, ksize=3)
            mag = cv2.magnitude(sx, sy)
            result = np.clip(mag / mag.max() * 255, 0, 255).astype(np.uint8)
            name = "Sobel Birleşik √(Sx²+Sy²)"
        else:  # Laplacian
            lap = np.abs(cv2.Laplacian(self.gray, cv2.CV_64F))
            result = np.clip(lap / lap.max() * 255, 0, 255).astype(np.uint8)
            name = "Laplacian ∇²I"

        self.processed = result
        self._update_views(name)

    # ── TAB 6 — Morfolojik İşlemler ─────────────────────────────────────────
    def _build_tab_morphology(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)

        grp = QGroupBox("⬡ Morfolojik İşlemler")
        grp_layout = QVBoxLayout(grp)

        desc = QLabel("Dilation, Erosion, Opening, Closing.\nİkili görüntü üzerinde şekil işlemleri.")
        desc.setObjectName("subtitle")
        desc.setWordWrap(True)
        grp_layout.addWidget(desc)

        lbl_type = QLabel("İşlem:")
        self._cmb_morph = QComboBox()
        self._cmb_morph.addItems([
            "Dilation (Genişletme)",
            "Erosion (Aşındırma)",
            "Opening (Açma)",
            "Closing (Kapama)",
            "Gradient",
            "Top Hat",
            "Black Hat",
        ])
        type_row = QHBoxLayout()
        type_row.addWidget(lbl_type)
        type_row.addWidget(self._cmb_morph)
        grp_layout.addLayout(type_row)

        self._morph_kernel = 5
        row, self._sl_morph, _ = make_slider_row(
            "Çekirdek:", 1, 31, 5, self._on_morph_change, suffix="", odd_only=True
        )
        grp_layout.addLayout(row)

        lbl_shape = QLabel("Yapılandırma Elemanı:")
        self._cmb_morph_shape = QComboBox()
        self._cmb_morph_shape.addItems(["Dikdörtgen (RECT)", "Elips", "Çarpı (CROSS)"])
        shape_row = QHBoxLayout()
        shape_row.addWidget(lbl_shape)
        shape_row.addWidget(self._cmb_morph_shape)
        grp_layout.addLayout(shape_row)

        self._chk_morph_binary = QCheckBox("Otsu eşikleme uygula (ikili)")
        self._chk_morph_binary.setChecked(True)
        grp_layout.addWidget(self._chk_morph_binary)

        btn = QPushButton("▶  Uygula")
        btn.setObjectName("primary")
        btn.clicked.connect(self._apply_morphology)
        grp_layout.addWidget(btn)

        layout.addWidget(grp)
        layout.addStretch()
        self.tabs.addTab(tab, "Morfoloji")

    def _on_morph_change(self, v):
        if v % 2 == 0:
            v += 1
        self._morph_kernel = v

    def _apply_morphology(self):
        if self.gray is None:
            return
        k = self._morph_kernel
        if k % 2 == 0:
            k += 1

        shape_map = {0: cv2.MORPH_RECT, 1: cv2.MORPH_ELLIPSE, 2: cv2.MORPH_CROSS}
        se = cv2.getStructuringElement(
            shape_map.get(self._cmb_morph_shape.currentIndex(), cv2.MORPH_RECT),
            (k, k)
        )

        if self._chk_morph_binary.isChecked():
            _, src = cv2.threshold(self.gray, 0, 255,
                                   cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        else:
            src = self.gray.copy()

        morph_ops = {
            0: lambda: cv2.dilate(src, se),
            1: lambda: cv2.erode(src, se),
            2: lambda: cv2.morphologyEx(src, cv2.MORPH_OPEN, se),
            3: lambda: cv2.morphologyEx(src, cv2.MORPH_CLOSE, se),
            4: lambda: cv2.morphologyEx(src, cv2.MORPH_GRADIENT, se),
            5: lambda: cv2.morphologyEx(src, cv2.MORPH_TOPHAT, se),
            6: lambda: cv2.morphologyEx(src, cv2.MORPH_BLACKHAT, se),
        }
        idx = self._cmb_morph.currentIndex()
        result = morph_ops[idx]()
        name = f"{self._cmb_morph.currentText()} {k}×{k}"

        self.processed = result
        self._update_views(name)

    # ── TAB 7 — Düzenleme (Kırp / Sil / Döndür) ────────────────────────────
    def _build_tab_editing(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)

        # ── Kırpma ──────────────────────────────────────────────────────────
        grp_crop = QGroupBox("✂ Kırpma (Crop)")
        crop_layout = QVBoxLayout(grp_crop)

        desc_crop = QLabel("Orijinal görüntü üzerinde fare ile\ndikdörtgen çizerek kırpın.")
        desc_crop.setObjectName("subtitle")
        desc_crop.setWordWrap(True)
        crop_layout.addWidget(desc_crop)

        self._lbl_crop_info = QLabel("Seçim: —")
        self._lbl_crop_info.setStyleSheet("color: #58a6ff; font-size: 11px;")
        crop_layout.addWidget(self._lbl_crop_info)

        crop_btns = QHBoxLayout()
        btn_crop_start = QPushButton("🔲 Seçim Başlat")
        btn_crop_start.setStyleSheet("""
            QPushButton {
                background-color: #1f6feb; color: white;
                border: 1px solid #388bfd; border-radius: 6px;
                padding: 6px 12px; font-weight: 600;
            }
            QPushButton:hover { background-color: #388bfd; }
        """)
        btn_crop_start.clicked.connect(self._start_crop_mode)
        crop_btns.addWidget(btn_crop_start)

        btn_crop_apply = QPushButton("✂ Kırp")
        btn_crop_apply.setObjectName("primary")
        btn_crop_apply.clicked.connect(self._apply_crop)
        crop_btns.addWidget(btn_crop_apply)

        btn_crop_cancel = QPushButton("✕ İptal")
        btn_crop_cancel.clicked.connect(self._cancel_crop)
        crop_btns.addWidget(btn_crop_cancel)

        crop_layout.addLayout(crop_btns)
        layout.addWidget(grp_crop)

        # ── Silme ──────────────────────────────────────────────────────────
        grp_erase = QGroupBox("🧹 Silme (Erase)")
        erase_layout = QVBoxLayout(grp_erase)

        desc_erase = QLabel("Fareyle bölge işaretleyin, sonra\n'Uygula' ile doldurun veya silin.")
        desc_erase.setObjectName("subtitle")
        desc_erase.setWordWrap(True)
        erase_layout.addWidget(desc_erase)

        # Doldurma yöntemi
        lbl_method = QLabel("Doldurma Yöntemi:")
        self._cmb_erase_method = QComboBox()
        self._cmb_erase_method.addItems([
            "🧠 Akıllı Doldur (Inpaint)",
            "🖤 Siyah ile Doldur",
            "🤍 Beyaz ile Doldur",
            "Gri ile Doldur",
        ])
        method_row = QHBoxLayout()
        method_row.addWidget(lbl_method)
        method_row.addWidget(self._cmb_erase_method)
        erase_layout.addLayout(method_row)

        self._erase_brush = 20
        row_brush, self._sl_erase_brush, _ = make_slider_row(
            "Fırça Boyutu:", 2, 100, 20, self._on_erase_brush_change, suffix=" px"
        )
        erase_layout.addLayout(row_brush)

        # Inpaint yarıçapı
        self._inpaint_radius = 5
        row_inp, self._sl_inpaint, _ = make_slider_row(
            "Inpaint Yarıçap:", 1, 20, 5, self._on_inpaint_radius_change, suffix=" px"
        )
        erase_layout.addLayout(row_inp)

        erase_btns = QHBoxLayout()
        btn_erase_start = QPushButton("🖌 İşaretle")
        btn_erase_start.setStyleSheet("""
            QPushButton {
                background-color: #da3633; color: white;
                border: 1px solid #f85149; border-radius: 6px;
                padding: 6px 12px; font-weight: 600;
            }
            QPushButton:hover { background-color: #f85149; }
        """)
        btn_erase_start.clicked.connect(self._start_erase_mode)
        erase_btns.addWidget(btn_erase_start)

        btn_erase_apply = QPushButton("✔ Uygula")
        btn_erase_apply.setObjectName("primary")
        btn_erase_apply.clicked.connect(self._apply_erase)
        erase_btns.addWidget(btn_erase_apply)

        btn_erase_cancel = QPushButton("✕ İptal")
        btn_erase_cancel.clicked.connect(self._cancel_erase)
        erase_btns.addWidget(btn_erase_cancel)

        erase_layout.addLayout(erase_btns)
        layout.addWidget(grp_erase)

        # ── Döndür & Çevir ──────────────────────────────────────────────────
        grp_rotate = QGroupBox("🔄 Döndür & Çevir")
        rotate_layout = QVBoxLayout(grp_rotate)

        rot_btns = QGridLayout()

        btn_rot90 = QPushButton("↻ 90° Sağa")
        btn_rot90.clicked.connect(lambda: self._rotate_image(cv2.ROTATE_90_CLOCKWISE))
        rot_btns.addWidget(btn_rot90, 0, 0)

        btn_rot270 = QPushButton("↺ 90° Sola")
        btn_rot270.clicked.connect(lambda: self._rotate_image(cv2.ROTATE_90_COUNTERCLOCKWISE))
        rot_btns.addWidget(btn_rot270, 0, 1)

        btn_rot180 = QPushButton("⇅ 180°")
        btn_rot180.clicked.connect(lambda: self._rotate_image(cv2.ROTATE_180))
        rot_btns.addWidget(btn_rot180, 1, 0)

        btn_flip_h = QPushButton("↔ Yatay Çevir")
        btn_flip_h.clicked.connect(lambda: self._flip_image(1))
        rot_btns.addWidget(btn_flip_h, 1, 1)

        btn_flip_v = QPushButton("↕ Dikey Çevir")
        btn_flip_v.clicked.connect(lambda: self._flip_image(0))
        rot_btns.addWidget(btn_flip_v, 2, 0)

        btn_flip_both = QPushButton("⤡ İkisi Birden")
        btn_flip_both.clicked.connect(lambda: self._flip_image(-1))
        rot_btns.addWidget(btn_flip_both, 2, 1)

        rotate_layout.addLayout(rot_btns)
        layout.addWidget(grp_rotate)

        layout.addStretch()
        self.tabs.addTab(tab, "Düzenleme")

    # ── Kırpma fonksiyonları ────────────────────────────────────────────────
    def _start_crop_mode(self):
        if self.original is None:
            return
        self.viewer_orig.set_mode(ImageViewer.MODE_CROP)
        self._lbl_crop_info.setText("Seçim: Fare ile dikdörtgen çizin...")
        self.status.showMessage("KIRPMA MODU — Sol görüntü üzerinde dikdörtgen çizin")

    def _apply_crop(self):
        rect = self.viewer_orig.get_crop_rect()
        if rect is None:
            QMessageBox.information(self, "Bilgi", "Önce kırpılacak alan seçin.\n'Seçim Başlat'a tıklayıp fare ile dikdörtgen çizin.")
            return

        x1, y1, x2, y2 = rect
        cropped = self.original[y1:y2, x1:x2].copy()

        self.original = cropped
        self.gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY) if len(cropped.shape) == 3 else cropped.copy()
        self.processed = None

        self.viewer_orig.set_mode(ImageViewer.MODE_NONE)
        self.viewer_orig.set_image(cropped)
        self.viewer_proc.clear_image()

        h, w = cropped.shape[:2]
        self._lbl_crop_info.setText(f"Kırpıldı: {w}×{h}")
        self.lbl_size.setText(f"Boyut: {w}×{h}")
        self.status.showMessage(f"Görüntü kırpıldı → {w}×{h} piksel")

    def _cancel_crop(self):
        self.viewer_orig.set_mode(ImageViewer.MODE_NONE)
        self._lbl_crop_info.setText("Seçim: İptal edildi")
        self.status.showMessage("Kırpma iptal edildi")
        if self.original is not None:
            self.viewer_orig.set_image(self.original)

    # ── Silme fonksiyonları ─────────────────────────────────────────────────
    def _on_erase_brush_change(self, v):
        self._erase_brush = v
        self.viewer_orig._brush_size = v

    def _on_inpaint_radius_change(self, v):
        self._inpaint_radius = v

    def _start_erase_mode(self):
        if self.original is None:
            return
        # Mask sıfırla
        self.viewer_orig._erase_mask = None
        self.viewer_orig._original_backup = None
        self.viewer_orig._brush_size = self._erase_brush
        self.viewer_orig.set_mode(ImageViewer.MODE_ERASE)
        self.status.showMessage("SİLME MODU — Fareyle bölge işaretleyin, sonra 'Uygula' tıklayın")

    def _apply_erase(self):
        """Maskelenmiş bölgeyi seçilen yöntemle doldur."""
        viewer = self.viewer_orig
        if viewer._erase_mask is None or viewer._original_backup is None:
            QMessageBox.information(self, "Bilgi", "Önce silmek istediğiniz bölgeyi\nfare ile işaretleyin.")
            return

        mask = viewer._erase_mask
        original = viewer._original_backup
        method = self._cmb_erase_method.currentIndex()

        if method == 0:  # Inpaint (Akıllı Doldur)
            result = cv2.inpaint(original, mask, self._inpaint_radius, cv2.INPAINT_TELEA)
        elif method == 1:  # Siyah
            result = original.copy()
            if len(result.shape) == 3:
                result[mask > 0] = (0, 0, 0)
            else:
                result[mask > 0] = 0
        elif method == 2:  # Beyaz
            result = original.copy()
            if len(result.shape) == 3:
                result[mask > 0] = (255, 255, 255)
            else:
                result[mask > 0] = 255
        else:  # Gri
            result = original.copy()
            if len(result.shape) == 3:
                result[mask > 0] = (128, 128, 128)
            else:
                result[mask > 0] = 128

        self.original = result
        self.gray = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY) if len(result.shape) == 3 else result.copy()

        viewer._erase_mask = None
        viewer._original_backup = None
        viewer.set_mode(ImageViewer.MODE_NONE)
        viewer.set_image(result)

        method_names = ["Inpaint (Akıllı)", "Siyah", "Beyaz", "Gri"]
        self.status.showMessage(f"Silme uygulandı — {method_names[method]} doldurma")

    def _cancel_erase(self):
        """Silme işlemini iptal et ve orijinale dön."""
        viewer = self.viewer_orig
        if viewer._original_backup is not None:
            self.original = viewer._original_backup.copy()
            self.gray = cv2.cvtColor(self.original, cv2.COLOR_BGR2GRAY) if len(self.original.shape) == 3 else self.original.copy()
        viewer._erase_mask = None
        viewer._original_backup = None
        viewer.set_mode(ImageViewer.MODE_NONE)
        if self.original is not None:
            viewer.set_image(self.original)
        self.status.showMessage("Silme iptal edildi")

    def _stop_edit_mode(self):
        self.viewer_orig.set_mode(ImageViewer.MODE_NONE)
        self.viewer_orig._erase_mask = None
        self.viewer_orig._original_backup = None
        self.status.showMessage("Düzenleme modu kapatıldı")
        if self.original is not None:
            self.viewer_orig.set_image(self.original)

    # ── Döndürme & Çevirme ──────────────────────────────────────────────────
    def _rotate_image(self, rotate_code):
        if self.original is None:
            return
        self.original = cv2.rotate(self.original, rotate_code)
        self.gray = cv2.cvtColor(self.original, cv2.COLOR_BGR2GRAY) if len(self.original.shape) == 3 else self.original.copy()
        self.processed = None

        self.viewer_orig.set_image(self.original)
        self.viewer_proc.clear_image()

        h, w = self.original.shape[:2]
        self.lbl_size.setText(f"Boyut: {w}×{h}")
        self.status.showMessage(f"Görüntü döndürüldü → {w}×{h}")

    def _flip_image(self, flip_code):
        if self.original is None:
            return
        self.original = cv2.flip(self.original, flip_code)
        self.gray = cv2.cvtColor(self.original, cv2.COLOR_BGR2GRAY) if len(self.original.shape) == 3 else self.original.copy()
        self.processed = None

        self.viewer_orig.set_image(self.original)
        self.viewer_proc.clear_image()

        h, w = self.original.shape[:2]
        self.status.showMessage(f"Görüntü çevrildi → {w}×{h}")

    # ── Dosya İşlemleri ─────────────────────────────────────────────────────
    def _open_file(self):
        # Kamera açıksa kapat
        if self._camera_active:
            self._stop_camera()
        path, _ = QFileDialog.getOpenFileName(
            self, "Görüntü Dosyası Seçin", "",
            "Görüntüler (*.png *.jpg *.jpeg *.bmp *.tiff *.webp);;Tümü (*)"
        )
        if path:
            self._load_image(path)

    def _load_image(self, path):
        img = cv2.imread(path)
        if img is None:
            QMessageBox.warning(self, "Hata", f"Dosya okunamadı:\n{path}")
            return

        self.original = img
        self.gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        self.processed = None

        self.viewer_orig.set_image(img)
        self.viewer_proc.clear_image()

        h, w = img.shape[:2]
        fname = os.path.basename(path)
        self.lbl_file.setText(f"📄 {fname}")
        self.lbl_size.setText(f"Boyut: {w}×{h}")
        self.lbl_psnr.setText("PSNR: —")
        self.lbl_mse.setText("MSE: —")
        self.lbl_info.setText("İşlem: —")
        self.status.showMessage(f"Yüklendi: {path}  ({w}×{h}, {img.dtype})")

    # ── Kamera İşlemleri ─────────────────────────────────────────────────────
    def _toggle_camera(self):
        if self._camera_active:
            self._stop_camera()
        else:
            self._start_camera()

    def _start_camera(self):
        self._cap = cv2.VideoCapture(0)
        if not self._cap.isOpened():
            QMessageBox.warning(self, "Hata", "Kamera açılamadı!\nBir kamera bağlı olduğundan emin olun.")
            self._cap = None
            return

        self._camera_active = True
        self.btn_camera.setText("🔴 Kamera Kapat")
        self.btn_camera.setStyleSheet("""
            QPushButton {
                background-color: #da3633;
                color: white;
                border: 1px solid #f85149;
                border-radius: 6px;
                padding: 8px 16px;
                font-weight: 600;
            }
            QPushButton:hover { background-color: #f85149; }
        """)
        self.btn_capture.setEnabled(True)
        self._chk_live.setEnabled(True)
        self.lbl_file.setText("📷 Kamera Aktif")
        self.status.showMessage("Kamera açıldı — canlı görüntü aktarılıyor")

        # ~30 FPS timer
        self._camera_timer.start(33)

    def _stop_camera(self):
        self._camera_timer.stop()
        self._camera_active = False
        self._live_process = False
        self._chk_live.setChecked(False)
        self._chk_live.setEnabled(False)
        self.btn_capture.setEnabled(False)

        if self._cap is not None:
            self._cap.release()
            self._cap = None

        self.btn_camera.setText("📷 Kamera Aç")
        self.btn_camera.setStyleSheet("""
            QPushButton {
                background-color: #1f6feb;
                color: white;
                border: 1px solid #388bfd;
                border-radius: 6px;
                padding: 8px 16px;
                font-weight: 600;
            }
            QPushButton:hover { background-color: #388bfd; }
        """)
        self.lbl_file.setText("Kamera kapatıldı")
        self.status.showMessage("Kamera kapatıldı")

    def _camera_tick(self):
        """Timer'dan çağrılır — kameradan kare yakala ve göster."""
        if self._cap is None or not self._cap.isOpened():
            return

        ret, frame = self._cap.read()
        if not ret:
            return

        self.original = frame
        self.gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.viewer_orig.set_image(frame)

        h, w = frame.shape[:2]
        self.lbl_size.setText(f"Boyut: {w}×{h}")

        # Canlı işlem aktifse, son uygulanan işlemi tekrar uygula
        if self._live_process:
            self._apply_current_tab()

    def _capture_frame(self):
        """Kameradan anlık bir kare yakala ve dondur."""
        if self._cap is None or not self._cap.isOpened():
            return

        ret, frame = self._cap.read()
        if not ret:
            return

        # Kamerayı durdur, yakalanan kareyi tut
        self._stop_camera()

        self.original = frame
        self.gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self.processed = None

        self.viewer_orig.set_image(frame)
        self.viewer_proc.clear_image()

        h, w = frame.shape[:2]
        self.lbl_file.setText("📸 Yakalanan Kare")
        self.lbl_size.setText(f"Boyut: {w}×{h}")
        self.lbl_psnr.setText("PSNR: —")
        self.lbl_mse.setText("MSE: —")
        self.lbl_info.setText("İşlem: —")
        self.status.showMessage(f"Kare yakalandı ({w}×{h}) — şimdi filtre uygulayabilirsiniz")

    def _toggle_live(self, checked):
        self._live_process = checked
        if checked:
            self.status.showMessage("Canlı işlem AÇIK — filtreler anlık uygulanıyor")
        else:
            self.status.showMessage("Canlı işlem KAPALI")

    def _apply_current_tab(self):
        """Aktif sekmedeki işlemi uygula (canlı mod için)."""
        idx = self.tabs.currentIndex()
        apply_funcs = {
            0: self._apply_sampling,
            1: self._apply_blur,
            2: self._apply_quantization,
            3: self._apply_enhancement,
            4: self._apply_edge,
            5: self._apply_morphology,
        }
        func = apply_funcs.get(idx)
        if func:
            func()

    def closeEvent(self, event):
        """Pencere kapatılırken kamerayı serbest bırak."""
        if self._cap is not None:
            self._cap.release()
        event.accept()

    def _save_file(self):
        if self.processed is None:
            QMessageBox.information(self, "Bilgi", "Kaydedilecek işlenmiş görüntü yok.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Kaydet", "islenmis.png",
            "PNG (*.png);;JPEG (*.jpg *.jpeg);;Tümü (*)"
        )
        if path:
            cv2.imwrite(path, self.processed)
            self.status.showMessage(f"Kaydedildi: {path}")

    def _reset(self):
        if self.original is not None:
            self.processed = None
            self.viewer_proc.clear_image()
            self.lbl_psnr.setText("PSNR: —")
            self.lbl_mse.setText("MSE: —")
            self.lbl_info.setText("İşlem: —")
            self._draw_placeholder()
            self.canvas.draw()
            self.status.showMessage("Sıfırlandı — orijinal görüntüye dönüldü")

    # ── Grafik paneli ────────────────────────────────────────────────────────
    def _build_graph_panel(self, parent_layout):
        """Matplotlib grafiklerini barındıran panel."""
        self.fig = Figure(figsize=(12, 3), dpi=90)
        self.fig.patch.set_facecolor("#0d1117")
        self.canvas = FigureCanvas(self.fig)
        self.canvas.setMinimumHeight(200)
        self.canvas.setMaximumHeight(280)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        # 3 alt grafik: Histogram, Hata Haritası, Fark Profili
        self.ax_hist = self.fig.add_subplot(1, 3, 1)
        self.ax_error = self.fig.add_subplot(1, 3, 2)
        self.ax_profile = self.fig.add_subplot(1, 3, 3)

        self._style_axes()
        self._draw_placeholder()
        self.fig.tight_layout(pad=2.0)
        self.canvas.draw()

        parent_layout.addWidget(self.canvas, stretch=2)

    def _style_axes(self):
        """Grafik eksenlerini koyu tema ile biçimlendir."""
        for ax in [self.ax_hist, self.ax_error, self.ax_profile]:
            ax.set_facecolor("#161b22")
            ax.tick_params(colors="#8b949e", labelsize=8)
            ax.xaxis.label.set_color("#8b949e")
            ax.yaxis.label.set_color("#8b949e")
            ax.title.set_color("#c9d1d9")
            for spine in ax.spines.values():
                spine.set_edgecolor("#30363d")

    def _draw_placeholder(self):
        """Boş grafiklere başlangıç metni koy."""
        for ax, txt in [(self.ax_hist, "Histogram"),
                        (self.ax_error, "Hata Haritası"),
                        (self.ax_profile, "Fark Profili")]:
            ax.clear()
            ax.set_facecolor("#161b22")
            ax.text(0.5, 0.5, txt + "\n(İşlem uygulayın)",
                    ha="center", va="center", fontsize=11,
                    color="#8b949e", transform=ax.transAxes)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor("#30363d")

    def _update_graphs(self, ref_gray, proc_gray, info_text):
        """Histogramları, hata haritasını ve fark profilini güncelle."""
        # ── 1) Histogram Karşılaştırması ─────────────────────────────────────
        self.ax_hist.clear()
        self.ax_hist.set_facecolor("#161b22")

        x = np.arange(256)
        hist_orig = cv2.calcHist([ref_gray], [0], None, [256], [0, 256]).flatten()
        hist_proc = cv2.calcHist([proc_gray], [0], None, [256], [0, 256]).flatten()

        self.ax_hist.fill_between(x, hist_orig, alpha=0.4, color="#58a6ff", label="Orijinal")
        self.ax_hist.fill_between(x, hist_proc, alpha=0.6, color="#f0883e", label="İşlenmiş")
        self.ax_hist.plot(x, hist_orig, color="#58a6ff", linewidth=0.8, alpha=0.6)
        self.ax_hist.plot(x, hist_proc, color="#f0883e", linewidth=0.8, alpha=0.8)
        self.ax_hist.set_title("Histogram Karşılaştırması", fontsize=10, fontweight="bold",
                               color="#c9d1d9", pad=6)
        self.ax_hist.set_xlabel("Piksel Değeri (0–255)", fontsize=8)
        self.ax_hist.set_ylabel("Piksel Sayısı", fontsize=8)
        self.ax_hist.set_xlim(0, 255)
        self.ax_hist.legend(fontsize=7, facecolor="#161b22", labelcolor="white",
                            edgecolor="#30363d", loc="upper right")
        self.ax_hist.tick_params(colors="#8b949e", labelsize=7)
        for spine in self.ax_hist.spines.values():
            spine.set_edgecolor("#30363d")

        # ── 2) Hata Haritası (Error Map) ─────────────────────────────────────
        self.ax_error.clear()
        self.ax_error.set_facecolor("#161b22")

        diff = np.abs(ref_gray.astype(np.float32) - proc_gray.astype(np.float32))
        vmax = max(diff.max(), 1)
        im = self.ax_error.imshow(diff, cmap="hot", vmin=0, vmax=vmax, aspect="auto")
        self.ax_error.set_title("Hata Haritası (|Orijinal − İşlenmiş|)", fontsize=10,
                                 fontweight="bold", color="#c9d1d9", pad=6)
        self.ax_error.set_xticks([])
        self.ax_error.set_yticks([])

        # Colorbar varsa kaldır, yenisini oluştur
        if hasattr(self, "_cbar") and self._cbar is not None:
            try:
                self._cbar.remove()
            except Exception:
                pass
        self._cbar = self.fig.colorbar(im, ax=self.ax_error, fraction=0.046, pad=0.04)
        self._cbar.ax.tick_params(colors="#8b949e", labelsize=7)
        self._cbar.outline.set_edgecolor("#30363d")
        for spine in self.ax_error.spines.values():
            spine.set_edgecolor("#30363d")

        # ── 3) Fark Profili (Orta satır karşılaştırması) ─────────────────────
        self.ax_profile.clear()
        self.ax_profile.set_facecolor("#161b22")

        mid_row = ref_gray.shape[0] // 2
        orig_line = ref_gray[mid_row, :].astype(np.float32)
        proc_line = proc_gray[mid_row, :].astype(np.float32)

        self.ax_profile.plot(orig_line, color="#58a6ff", linewidth=1.0,
                             alpha=0.7, label="Orijinal")
        self.ax_profile.plot(proc_line, color="#3fb950", linewidth=1.0,
                             alpha=0.9, label="İşlenmiş")
        self.ax_profile.fill_between(range(len(orig_line)),
                                     orig_line, proc_line,
                                     alpha=0.15, color="#f85149")
        self.ax_profile.set_title(f"Piksel Profili (Satır {mid_row})", fontsize=10,
                                   fontweight="bold", color="#c9d1d9", pad=6)
        self.ax_profile.set_xlabel("Sütun", fontsize=8)
        self.ax_profile.set_ylabel("Parlaklık", fontsize=8)
        self.ax_profile.set_xlim(0, len(orig_line))
        self.ax_profile.set_ylim(0, 260)
        self.ax_profile.legend(fontsize=7, facecolor="#161b22", labelcolor="white",
                               edgecolor="#30363d", loc="upper right")
        self.ax_profile.tick_params(colors="#8b949e", labelsize=7)
        for spine in self.ax_profile.spines.values():
            spine.set_edgecolor("#30363d")

        self.fig.tight_layout(pad=2.0)
        self.canvas.draw()

    # ── Görüntü güncelle ────────────────────────────────────────────────────
    def _update_views(self, info_text=""):
        if self.processed is None:
            return

        self.viewer_proc.set_image(self.processed)

        # Metrikler hesapla
        ref = self.gray
        proc = self.processed
        if len(proc.shape) == 3:
            proc_gray = cv2.cvtColor(proc, cv2.COLOR_BGR2GRAY)
        else:
            proc_gray = proc

        # Boyut uyumsuzluğu kontrolü
        if ref.shape == proc_gray.shape:
            mse_val = np.mean(
                (ref.astype(np.float32) - proc_gray.astype(np.float32)) ** 2
            )
            psnr_val = psnr(ref, proc_gray)
            self.lbl_psnr.setText(f"PSNR: {psnr_val:.1f} dB")
            self.lbl_mse.setText(f"MSE: {mse_val:.1f}")

            # Grafikleri güncelle
            self._update_graphs(ref, proc_gray, info_text)

        self.lbl_info.setText(f"İşlem: {info_text}")
        self.status.showMessage(f"Uygulandı: {info_text}")


# ─────────────────────────────────────────────────────────────────────────────
#  Ana giriş
# ─────────────────────────────────────────────────────────────────────────────
def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    app.setStyleSheet(DARK_STYLE)

    # Genel font
    font = QFont("Segoe UI", 10)
    app.setFont(font)

    window = PhotoshopApp()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
