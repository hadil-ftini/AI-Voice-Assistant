import os
import re
import sys
import time
import tempfile
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytesseract
from google import genai
from google.genai import types

from PySide6.QtCore import Qt, QThread, Signal, QTimer, QUrl, QRect
from PySide6.QtGui import (
    QFont, QImage, QPixmap, QShortcut, QKeySequence, QPainter, QColor,
    QLinearGradient, QPainterPath,
)
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtWidgets import (
    QApplication, QWidget, QLabel, QPushButton, QTextEdit, QFrame,
    QVBoxLayout, QHBoxLayout, QSizePolicy, QProgressBar,
    QFileDialog, QMessageBox,
)


# ----------------------------- CONFIGURATION -----------------------------

API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
PIPER_MODEL = os.getenv("PIPER_MODEL", "en_US-lessac-medium").strip()
PIPER_LENGTH_SCALE = os.getenv("PIPER_LENGTH_SCALE", "0.95").strip()
TESSERACT_LANG = os.getenv("TESSERACT_LANG", "eng+fra").strip()
CAMERA_INDEX = int(os.getenv("CAMERA_INDEX", "0"))
COMPACT_WIDTH, COMPACT_HEIGHT = 800, 480

if os.getenv("TESSERACT_CMD"):
    pytesseract.pytesseract.tesseract_cmd = os.environ["TESSERACT_CMD"]

client = genai.Client(api_key=API_KEY) if API_KEY else None


def clean_text_for_speech(text: str) -> str:
    text = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    text = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"(?m)^\s{0,3}#{1,6}\s*", "", text)
    text = re.sub(r"(?m)^\s*>\s?", "", text)
    text = re.sub(r"(?m)^\s*(?:[-+*]|\d+[.)])\s+", "", text)
    text = text.replace("|", ", ")
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"(\*\*|__|~~)(.*?)\1", r"\2", text, flags=re.DOTALL)
    text = re.sub(r"(?<!\w)([*_])(.+?)\1(?!\w)", r"\2", text, flags=re.DOTALL)
    text = re.sub(r"[*#~]", "", text)
    return re.sub(r"[ \t]+", " ", text).strip()


def image_mime_type(path: str) -> str:
    return {
        ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
        ".png": "image/png", ".webp": "image/webp",
        ".bmp": "image/bmp",
    }.get(Path(path).suffix.lower(), "image/jpeg")


# ----------------------------- BACKEND WORKERS ----------------------------

class GeminiWorker(QThread):
    answer_ready = Signal(str)
    error_occurred = Signal(str)
    status_changed = Signal(str)

    def __init__(self, prompt, image_data=None, mime_type=None):
        super().__init__()
        self.prompt = prompt
        self.image_data = image_data
        self.mime_type = mime_type

    def run(self):
        if client is None:
            self.error_occurred.emit(
                "Gemini API key is missing. Set GEMINI_API_KEY and restart the application."
            )
            return

        contents = [self.prompt]
        if self.image_data and self.mime_type:
            contents.append(types.Part.from_bytes(
                data=self.image_data, mime_type=self.mime_type
            ))

        for attempt in range(3):
            try:
                self.status_changed.emit("Connecting to Gemini...")
                response = client.models.generate_content(
                    model=MODEL_NAME, contents=contents
                )
                answer = (getattr(response, "text", None) or "").strip()
                if not answer:
                    raise RuntimeError("Gemini returned an empty response.")
                self.answer_ready.emit(answer)
                return
            except Exception as exc:
                message = str(exc)
                upper = message.upper()
                temporary = any(token in upper for token in (
                    "503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED",
                    "500", "INTERNAL", "504", "DEADLINE_EXCEEDED",
                ))
                if temporary and attempt < 2:
                    delay = 2 ** (attempt + 1)
                    self.status_changed.emit(
                        f"Gemini is temporarily busy. Retrying in {delay} seconds..."
                    )
                    time.sleep(delay)
                else:
                    self.error_occurred.emit(f"Gemini request failed:\n{message}")
                    return


class OCRWorker(QThread):
    text_ready = Signal(str)
    error_occurred = Signal(str)
    status_changed = Signal(str)

    def __init__(self, frame):
        super().__init__()
        self.frame = frame.copy() if frame is not None else None

    def run(self):
        try:
            self.status_changed.emit("Reading text from the image...")
            if self.frame is None or self.frame.size == 0:
                raise RuntimeError("No image is available for OCR.")
            gray = cv2.cvtColor(self.frame, cv2.COLOR_BGR2GRAY)
            h, w = gray.shape
            if max(h, w) < 1600:
                gray = cv2.resize(gray, None, fx=2, fy=2,
                                  interpolation=cv2.INTER_CUBIC)
            gray = cv2.GaussianBlur(gray, (3, 3), 0)
            processed = cv2.threshold(
                gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
            )[1]
            try:
                extracted = pytesseract.image_to_string(
                    processed, lang=TESSERACT_LANG, config="--psm 6"
                ).strip()
            except pytesseract.TesseractError:
                extracted = pytesseract.image_to_string(
                    processed, config="--psm 6"
                ).strip()
            if len(extracted) < 3:
                try:
                    extracted = pytesseract.image_to_string(
                        processed, lang=TESSERACT_LANG, config="--psm 11"
                    ).strip()
                except pytesseract.TesseractError:
                    extracted = pytesseract.image_to_string(
                        processed, config="--psm 11"
                    ).strip()
            extracted = re.sub(r"[ \t]+", " ", extracted)
            extracted = re.sub(r"\n{3,}", "\n\n", extracted).strip()
            self.text_ready.emit(extracted)
        except Exception as exc:
            self.error_occurred.emit(
                "OCR failed. Check that Tesseract is installed and configured.\n" + str(exc)
            )


class PiperWorker(QThread):
    audio_ready = Signal(str)
    error_occurred = Signal(str)
    status_changed = Signal(str)

    def __init__(self, text, output_path):
        super().__init__()
        self.text = text
        self.output_path = output_path

    def run(self):
        try:
            self.status_changed.emit("Generating speech with Piper...")
            command = [
                sys.executable, "-m", "piper",
                "--model", PIPER_MODEL,
                "--output_file", self.output_path,
                "--length_scale", PIPER_LENGTH_SCALE,
            ]
            result = subprocess.run(
                command, input=self.text, capture_output=True,
                text=True, timeout=180, check=False,
            )
            if result.returncode != 0:
                details = (result.stderr or result.stdout or "Unknown Piper error").strip()
                raise RuntimeError(
                    "Piper could not generate speech. Verify piper-tts and the voice model.\n"
                    + details
                )
            if not os.path.isfile(self.output_path) or os.path.getsize(self.output_path) < 44:
                raise RuntimeError("Piper did not create a valid WAV file.")
            self.audio_ready.emit(self.output_path)
        except subprocess.TimeoutExpired:
            self.error_occurred.emit("Piper took too long to generate the audio.")
        except Exception as exc:
            self.error_occurred.emit(str(exc))


# ----------------------------- ACCESSIBLE UI -----------------------------

def compact_screen() -> bool:
    if os.getenv("COMPACT_UI") == "1":
        return True
    screen = QApplication.primaryScreen()
    if screen is None:
        return False
    size = screen.geometry().size()
    return size.width() == COMPACT_WIDTH and size.height() == COMPACT_HEIGHT


class HeroHeader(QWidget):
    """Banner that always shows both artworks, at any window width.

    The background image is very wide, so a normal crop would cut off both
    sides. The left and right artworks are drawn separately and anchored to
    the edges, with the centre of the image stretched between them.
    """

    # Source regions as fractions of the image: (x, width).
    LEFT_PART = (0.0, 0.235)
    RIGHT_PART = (0.735, 0.265)
    CENTRE_PART = (0.30, 0.40)

    def __init__(self, pixmap):
        super().__init__()
        self.pixmap = pixmap

    def source_rect(self, part):
        x, w = part
        return QRect(round(x * self.pixmap.width()), 0,
                     round(w * self.pixmap.width()), self.pixmap.height())

    def art_width(self, part):
        source = self.source_rect(part)
        return round(self.height() * source.width() / source.height())

    def faded_art(self, part, fade_right):
        source = self.source_rect(part)
        ratio = self.devicePixelRatioF()
        width, height = self.art_width(part), self.height()
        art = QPixmap(round(width * ratio), round(height * ratio))
        art.setDevicePixelRatio(ratio)
        art.fill(Qt.GlobalColor.transparent)
        painter = QPainter(art)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.drawPixmap(QRect(0, 0, width, height), self.pixmap, source)
        # Soften the inner edge so it blends into the centre.
        start, end = (width * 0.72, width) if fade_right else (width * 0.28, 0)
        fade = QLinearGradient(start, 0, end, 0)
        fade.setColorAt(0, QColor(0, 0, 0, 255))
        fade.setColorAt(1, QColor(0, 0, 0, 0))
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_DestinationIn)
        painter.fillRect(QRect(0, 0, width, height), fade)
        painter.end()
        return art

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        clip = QPainterPath()
        clip.addRoundedRect(self.rect(), 16, 16)
        painter.setClipPath(clip)
        painter.drawPixmap(self.rect(), self.pixmap, self.source_rect(self.CENTRE_PART))
        painter.drawPixmap(0, 0, self.faded_art(self.LEFT_PART, True))
        painter.drawPixmap(self.width() - self.art_width(self.RIGHT_PART), 0,
                           self.faded_art(self.RIGHT_PART, False))


class AIVisionAssistant(QWidget):
    FONT_FAMILY = "'Segoe UI', 'DejaVu Sans', 'Noto Sans', sans-serif"

    # Dark glass: the background stays visible through the panels.
    DARK_STYLE = """
        QWidget { color: #F3F8FF; font-family: %(font)s; font-size: 15px; }
        QDialog, QMessageBox, QFileDialog { background: #0C1830; }
        QFrame#panel { background: rgba(5, 14, 38, 150); border: 1px solid rgba(90, 175, 255, 120); border-radius: 18px; }
        QLabel { background: transparent; }
        QLabel#appTitle { color: #FFFFFF; font-size: 40px; font-weight: 800; }
        QLabel#subTitle { color: #CFE6FF; font-size: 14px; }
        QLabel#section { color: #7CCBFF; font-size: 17px; font-weight: 700; }
        QLabel#status { color: #E3F2FF; font-weight: 600; background: rgba(30, 100, 190, 120);
            border-radius: 10px; padding: 7px 10px; }
        QLabel#preview { background: rgba(2, 8, 24, 175); color: #FFFFFF;
            border: 1px dashed rgba(124, 203, 255, 150); border-radius: 14px; }
        QPushButton { background: rgba(35, 70, 120, 210); color: #FFFFFF; border: 2px solid rgba(110, 170, 235, 150);
            border-radius: 13px; padding: 10px; min-height: 44px; font-size: 15px; font-weight: 700; }
        QPushButton#themeButton { min-height: 28px; padding: 3px 8px; border-radius: 11px; font-size: 13px; }
        QPushButton:hover { background: rgba(50, 100, 170, 235); border-color: #7CCBFF; }
        QPushButton:pressed { background: #1B4C86; }
        QPushButton#modeButton, QPushButton#primary { color: #FFFFFF; border: 2px solid #59B7FF;
            background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #0B62C4, stop:1 #3B3FC4); }
        QPushButton#modeButton { min-height: 70px; }
        QPushButton#modeButton:hover, QPushButton#primary:hover {
            background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #0F74E0, stop:1 #4E52DB); }
        QPushButton:focus { border: 3px solid #FFC247; }
        QPushButton:disabled { background: rgba(40, 52, 72, 190); color: #A3B0C2; border-color: #3D4D66; }
        QTextEdit { background: rgba(3, 11, 30, 215); color: #FFFFFF; border: 2px solid rgba(110, 170, 235, 130);
            border-radius: 11px; padding: 10px; font-size: 16px; }
        QTextEdit:focus { border-color: #FFC247; }
        QProgressBar { background: rgba(60, 90, 130, 170); border: none; border-radius: 4px; min-height: 7px; max-height: 7px; }
        QProgressBar::chunk { background: #5CC4FF; border-radius: 4px; }
    """

    # Frosted light glass, applied on top of the dark rules.
    LIGHT_STYLE = DARK_STYLE + """
        QWidget { color: #0F2342; }
        QDialog, QMessageBox, QFileDialog { background: #F3F7FD; }
        QFrame#panel { background: rgba(240, 247, 255, 205); border-color: #FFFFFF; }
        QLabel#section { color: #0B4B8C; }
        QLabel#status { color: #0F3A66; background: rgba(255, 255, 255, 220); }
        QPushButton { background: rgba(255, 255, 255, 225); color: #0F3157; border-color: #9DC0E3; }
        QPushButton:hover { background: #E1F0FF; border-color: #2878C0; }
        QPushButton:pressed { background: #C8E2FA; }
        QPushButton#modeButton, QPushButton#primary { color: #FFFFFF; }
        QPushButton:focus { border: 3px solid #B86E00; }
        QPushButton:disabled { background: rgba(225, 231, 240, 220); color: #5F6C7D; border-color: #C5CFDC; }
        QTextEdit { background: rgba(255, 255, 255, 235); color: #0F2342; border-color: #AFCBE6; }
    """

    # Extra rules appended on small (800x480) touch screens.
    COMPACT_STYLE = """
        QLabel#appTitle { font-size: 22px; }
        QLabel#section { font-size: 14px; }
        QLabel#status { font-size: 13px; padding: 4px 8px; }
        QPushButton { min-height: 34px; padding: 4px; font-size: 13px; border-radius: 10px; }
        QPushButton#modeButton { min-height: 48px; font-size: 13px; }
        QTextEdit { font-size: 14px; padding: 6px; }
        QFrame#panel { border-radius: 12px; }
    """

    def __init__(self):
        super().__init__()
        self.compact = compact_screen()
        self.dark = True
        self._narrow_layout = None

        self.camera = None
        self.camera_running = False
        self.camera_timer = QTimer(self)
        self.camera_timer.timeout.connect(self.update_camera)
        self.preview_pixmap = None
        self.selected_image = None
        self.selected_mime = None
        self.last_frame = None

        self.ocr_worker = None
        self.gemini_worker = None
        self.piper_worker = None
        self.current_audio_path = None

        self.player = QMediaPlayer(self)
        self.audio_output = QAudioOutput(self)
        self.player.setAudioOutput(self.audio_output)
        self.audio_output.setVolume(0.9)
        self.player.playbackStateChanged.connect(self.playback_state_changed)

        self.setWindowTitle("VISTA")
        if self.compact:
            self.setFixedSize(COMPACT_WIDTH, COMPACT_HEIGHT)
        else:
            self.resize(1100, 740)
            self.setMinimumSize(780, 600)

        self.background_pixmap = QPixmap(
            str(Path(__file__).resolve().with_name("VISTA_app_background.png"))
        )
        if self.background_pixmap.isNull():
            raise FileNotFoundError("Could not load the VISTA background image.")

        self.build_ui()
        self.update_responsive_layout()
        self.apply_theme()
        QShortcut(QKeySequence("Ctrl+Return"), self, activated=self.ask_gemini)
        QShortcut(QKeySequence("F11"), self, activated=self.toggle_fullscreen)
        QShortcut(QKeySequence("Ctrl+Q"), self, activated=self.close)

    @staticmethod
    def panel(compact=False):
        frame = QFrame()
        frame.setObjectName("panel")
        layout = QVBoxLayout(frame)
        if compact:
            layout.setContentsMargins(8, 6, 8, 6)
            layout.setSpacing(5)
        else:
            layout.setContentsMargins(16, 14, 16, 14)
            layout.setSpacing(10)
        return frame, layout

    @staticmethod
    def section_label(text):
        label = QLabel(text)
        label.setObjectName("section")
        return label

    @staticmethod
    def mode_button(text, accessible_name):
        button = QPushButton(text)
        button.setObjectName("modeButton")
        button.setAccessibleName(accessible_name)
        button.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        return button

    def build_ui(self):
        c = self.compact

        outer = QVBoxLayout(self)
        outer.setContentsMargins(*((8, 6, 8, 6) if c else (14, 12, 14, 12)))
        outer.setSpacing(6 if c else 10)

        # ---- Hero banner header ----
        self.hero = HeroHeader(self.background_pixmap)
        self.hero.setFixedHeight(76 if c else 180)
        header = QVBoxLayout(self.hero)
        header.setSpacing(0 if c else 2)

        top = QHBoxLayout()
        top.addStretch()
        logo = QLabel()
        logo.setAccessibleName("Polytech Monastir logo")
        logo_pixmap = QPixmap(str(Path(__file__).resolve().with_name("logo.png")))
        if not logo_pixmap.isNull():
            logo.setPixmap(logo_pixmap.scaled(
                36 if c else 56, 36 if c else 56,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            ))
            top.addWidget(logo)
        self.theme_button = QPushButton()
        self.theme_button.setObjectName("themeButton")
        self.theme_button.setMaximumWidth(96 if c else 112)
        self.theme_button.clicked.connect(self.toggle_theme)
        top.addWidget(self.theme_button)

        # The title stays white in both themes because the banner is always dark.
        title = QLabel("VISTA")
        title.setObjectName("appTitle")
        title.setStyleSheet("color: #FFFFFF;")
        title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.subtitle = None
        if c:
            row = QHBoxLayout()
            row.addStretch()
            row.addWidget(title)
            row.addLayout(top, 1)
            header.addLayout(row)
        else:
            header.addLayout(top)
            header.addStretch()
            header.addWidget(title)
            subtitle = QLabel("Intelligent Vision & Accessibility Assistant")
            subtitle.setObjectName("subTitle")
            subtitle.setStyleSheet("color: #CFE6FF;")
            subtitle.setAlignment(Qt.AlignmentFlag.AlignCenter)
            subtitle.setWordWrap(True)
            header.addWidget(subtitle)
            header.addStretch()
            self.subtitle = subtitle
        outer.addWidget(self.hero)

        # ---- Body: camera/image on the left, response on the right ----
        body = QHBoxLayout()
        body.setSpacing(8 if c else 12)
        self.body_layout = body
        outer.addLayout(body, 1)

        # Left panel: visual input
        left_panel, left = self.panel(c)
        left.addWidget(self.section_label("Camera and images"))

        self.preview = QLabel("Camera is off\nStart the camera or open an image")
        self.preview.setObjectName("preview")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.setMinimumSize(*((300, 150) if c else (420, 180)))
        self.preview.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)
        left.addWidget(self.preview, 1)

        self.describe_button = self.mode_button("👁\nDESCRIBE", "Describe the scene or image")
        self.document_button = self.mode_button("📄\nOPEN IMAGE", "Open an image file")
        self.describe_button.clicked.connect(self.describe_scene)
        self.document_button.clicked.connect(self.open_image)

        modes = QHBoxLayout()
        modes.setSpacing(6 if c else 10)
        modes.addWidget(self.describe_button)
        modes.addWidget(self.document_button)
        left.addLayout(modes)

        self.camera_button = QPushButton("Start camera")
        self.camera_button.clicked.connect(self.toggle_camera)
        left.addWidget(self.camera_button)
        body.addWidget(left_panel, 3)

        # Right panel: question and response
        right_panel, right = self.panel(c)
        self.right_panel = right_panel
        right.addWidget(self.section_label("Assistant response"))

        self.status = QLabel("Ready. Choose Describe, open an image, or type a question.")
        self.status.setObjectName("status")
        self.status.setWordWrap(True)
        right.addWidget(self.status)

        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.hide()
        right.addWidget(self.progress)

        self.answer = QTextEdit()
        self.answer.setReadOnly(True)
        self.answer.setPlaceholderText("Your detected text or assistant response will appear here.")
        right.addWidget(self.answer, 1)

        question_row = QHBoxLayout()
        question_row.setSpacing(6 if c else 8)
        self.question = QTextEdit()
        self.question.setPlaceholderText("Type your question here...")
        self.question.setFixedHeight(54 if c else 80)
        question_row.addWidget(self.question, 1)
        self.ask_button = QPushButton("Ask")
        self.ask_button.setObjectName("primary")
        self.ask_button.setMinimumWidth(80 if c else 110)
        self.ask_button.setFixedHeight(54 if c else 80)
        self.ask_button.clicked.connect(self.ask_gemini)
        question_row.addWidget(self.ask_button)
        right.addLayout(question_row)

        audio_row = QHBoxLayout()
        audio_row.setSpacing(6 if c else 8)
        self.listen_button = QPushButton("🔊 Read aloud")
        self.listen_button.clicked.connect(self.speak_answer)
        self.listen_button.setEnabled(False)
        self.stop_button = QPushButton("■ Stop")
        self.stop_button.clicked.connect(self.stop_audio)
        self.stop_button.setEnabled(False)
        self.clear_button = QPushButton("✕ Clear")
        self.clear_button.clicked.connect(self.clear_response)
        audio_row.addWidget(self.listen_button, 2)
        audio_row.addWidget(self.stop_button, 1)
        audio_row.addWidget(self.clear_button, 1)
        right.addLayout(audio_row)
        right_panel.setMinimumWidth(300 if c else 340)
        body.addWidget(right_panel, 2)

        # ---- Footer hint (hidden on small screens to save space) ----
        self.footer_hint = None
        if not c:
            hint = QLabel("Camera + OCR  •  Gemini AI  •  Offline Piper voice output")
            hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
            hint.setObjectName("footer")
            outer.addWidget(hint)
            self.footer_hint = hint

        for button in self.findChildren(QPushButton):
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def apply_theme(self):
        style = (self.DARK_STYLE if self.dark else self.LIGHT_STYLE) % {"font": self.FONT_FAMILY}
        if self.compact:
            style += self.COMPACT_STYLE
        style += "QLabel#footer { color: %s; font-size: 13px; }" % (
            "#CFE6FF" if self.dark else "#FFFFFF")
        self.setStyleSheet(style)
        self.update()
        self.theme_button.setText("☀  Light" if self.dark else "☾  Dark")

    def toggle_theme(self):
        self.dark = not self.dark
        self.apply_theme()

    def toggle_fullscreen(self):
        self.showNormal() if self.isFullScreen() else self.showFullScreen()

    # ----------------------------- CAMERA / IMAGE -----------------------------

    def toggle_camera(self):
        self.stop_camera() if self.camera_running else self.start_camera()

    def start_camera(self):
        self.camera = cv2.VideoCapture(CAMERA_INDEX)
        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280 if not self.compact else 640)
        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720 if not self.compact else 480)
        if not self.camera.isOpened():
            self.camera.release()
            self.camera = None
            self.say_status("Camera unavailable. Check the camera connection or CAMERA_INDEX.")
            return
        self.camera_running = True
        self.camera_button.setText("Stop camera")
        self.camera_timer.start(40)
        self.say_status("Camera is ready.")

    def stop_camera(self):
        self.camera_timer.stop()
        if self.camera is not None:
            self.camera.release()
            self.camera = None
        self.camera_running = False
        self.camera_button.setText("Start camera")
        self.preview.clear()
        self.preview.setText("Camera is off")
        self.preview_pixmap = None

    def update_camera(self):
        if self.camera is None:
            return
        ok, frame = self.camera.read()
        if not ok:
            return
        self.last_frame = frame.copy()
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, channels = rgb.shape
        qimg = QImage(rgb.data, w, h, channels * w, QImage.Format.Format_RGB888)
        self.preview_pixmap = QPixmap.fromImage(qimg.copy())
        self.refresh_preview()

    def refresh_preview(self):
        if self.preview_pixmap is not None:
            self.preview.setPixmap(self.preview_pixmap.scaled(
                self.preview.size(), Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            ))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.refresh_preview()
        self.update_responsive_layout()
        self.update_hero_margins()

    def update_responsive_layout(self):
        narrow = not self.compact and self.width() < 1050
        if narrow == self._narrow_layout:
            return
        self._narrow_layout = narrow
        self.body_layout.setStretch(0, 1 if narrow else 3)
        self.body_layout.setStretch(1, 1 if narrow else 2)
        self.preview.setMinimumSize(
            300 if narrow or self.compact else 420,
            150 if self.compact else 180,
        )
        self.right_panel.setMinimumWidth(300 if narrow or self.compact else 340)
        if self.footer_hint is not None:
            self.footer_hint.setVisible(not narrow)

    def update_hero_margins(self):
        # Keep the title and buttons from covering the face and the AI artwork.
        hero = getattr(self, "hero", None)
        if hero is None:
            return
        side = round(hero.art_width(hero.RIGHT_PART) * 0.80)
        if self.compact:
            hero.layout().setContentsMargins(side, 4, 8, 4)
        else:
            hero.layout().setContentsMargins(side, 8, side, 8)

    def showEvent(self, event):
        super().showEvent(event)
        self.update_hero_margins()

    def paintEvent(self, event):
        # Full-window background: the calm centre of the image, never distorted.
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        image = self.background_pixmap
        scale = max(self.width() / image.width(), self.height() / image.height())
        w, h = round(self.width() / scale), round(self.height() / scale)
        source = QRect((image.width() - w) // 2, (image.height() - h) // 2, w, h)
        painter.drawPixmap(self.rect(), image, source)
        if not self.dark:
            painter.fillRect(self.rect(), QColor(255, 255, 255, 35))

    def open_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Choose a document or image", "",
            "Images (*.png *.jpg *.jpeg *.webp *.bmp)"
        )
        if not path:
            return
        pixmap = QPixmap(path)
        if pixmap.isNull():
            self.say_status("The selected file is not a valid image.")
            return
        try:
            self.selected_image = Path(path).read_bytes()
        except OSError as exc:
            self.say_status(f"Could not read image: {exc}")
            return
        self.selected_mime = image_mime_type(path)
        # An opened image replaces the live camera view.
        if self.camera_running:
            self.stop_camera()
        self.preview_pixmap = pixmap
        self.refresh_preview()
        self.say_status("Image loaded. Choose Describe.")

    def start_read_text(self):
        if self.ocr_worker is not None and self.ocr_worker.isRunning():
            return
        frame = None
        if self.camera is not None:
            ok, frame = self.camera.read()
            if not ok:
                frame = None
        elif self.selected_image:
            frame = cv2.imdecode(np.frombuffer(self.selected_image, dtype=np.uint8), cv2.IMREAD_COLOR)
        else:
            self.say_status("Start the camera or open a document image first.")
            return
        self.set_busy(True, "Reading the text...")
        self.ocr_worker = OCRWorker(frame)
        self.ocr_worker.text_ready.connect(self.ocr_ready)
        self.ocr_worker.error_occurred.connect(self.show_error)
        self.ocr_worker.status_changed.connect(self.say_status)
        self.ocr_worker.finished.connect(self.ocr_finished)
        self.ocr_worker.start()

    def ocr_ready(self, text):
        if text.strip():
            self.show_result(text, "Text detected. Reading it aloud.")
        else:
            self.show_result(
                "No readable text was detected. Move the camera closer, improve the lighting, and keep the page steady.",
                "No text detected."
            )

    def ocr_finished(self):
        self.ocr_worker = self._cleanup_worker(self.ocr_worker)
        if self.gemini_worker is None or not self.gemini_worker.isRunning():
            if self.piper_worker is None or not self.piper_worker.isRunning():
                self.set_busy(False)

    def describe_scene(self):
        if self.gemini_worker is not None and self.gemini_worker.isRunning():
            return
        image_data, mime = self.selected_image, self.selected_mime
        if self.camera is not None:
            ok, frame = self.camera.read()
            if ok:
                ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                if ok:
                    image_data, mime = encoded.tobytes(), "image/jpeg"
        if not image_data:
            self.say_status("Start the camera or open an image first.")
            return
        prompt = (
            "You are an accessibility assistant for a blind or visually impaired person. "
            "Describe the visible scene clearly and briefly. Start with the most important "
            "information. Mention objects, their approximate positions, visible text and "
            "relevant details. Do not guess. If something is uncertain, say so. "
            "Do not claim that the path is safe or that an object is harmless."
        )
        self.run_gemini(prompt, image_data, mime)

    # ----------------------------- GEMINI -----------------------------

    def ask_gemini(self):
        prompt = self.question.toPlainText().strip()
        if not prompt:
            self.say_status("Please type a question first.")
            return
        self.run_gemini(
            "You are a helpful accessibility assistant for a blind or visually impaired user. "
            "Use clear, concise language. Give practical descriptions, avoid unsupported guesses, "
            "and never present image interpretation as a safety guarantee.\n\n" + prompt,
            self.selected_image, self.selected_mime,
        )

    def run_gemini(self, prompt, image_data=None, mime=None):
        if self.gemini_worker is not None and self.gemini_worker.isRunning():
            return
        self.stop_audio()
        self.set_busy(True, "Gemini is preparing your answer...")
        self.answer.clear()
        self.gemini_worker = GeminiWorker(prompt, image_data, mime)
        self.gemini_worker.answer_ready.connect(
            lambda answer: self.show_result(answer, "Answer ready. Reading it aloud.")
        )
        self.gemini_worker.error_occurred.connect(self.show_error)
        self.gemini_worker.status_changed.connect(self.say_status)
        self.gemini_worker.finished.connect(self.gemini_finished)
        self.gemini_worker.start()

    def gemini_finished(self):
        self.gemini_worker = self._cleanup_worker(self.gemini_worker)
        if self.piper_worker is None or not self.piper_worker.isRunning():
            self.set_busy(False)

    # ----------------------------- PIPER OUTPUT -----------------------------

    def show_result(self, text, status):
        self.answer.setPlainText(text)
        self.listen_button.setEnabled(bool(text.strip()))
        self.say_status(status)
        self.speak_answer()

    def speak_answer(self):
        text = clean_text_for_speech(self.answer.toPlainText())
        if not text:
            self.say_status("There is no response to read.")
            return
        if self.piper_worker is not None and self.piper_worker.isRunning():
            return
        self.stop_audio()
        self.delete_old_audio()
        fd, path = tempfile.mkstemp(prefix="ai_vision_", suffix=".wav")
        os.close(fd)
        self.current_audio_path = path
        self.listen_button.setEnabled(False)
        self.set_busy(True, "Generating speech with Piper...")
        self.piper_worker = PiperWorker(text, path)
        self.piper_worker.audio_ready.connect(self.play_audio)
        self.piper_worker.error_occurred.connect(self.show_error)
        self.piper_worker.status_changed.connect(self.say_status)
        self.piper_worker.finished.connect(self.piper_finished)
        self.piper_worker.start()

    def play_audio(self, path):
        self.player.setSource(QUrl.fromLocalFile(os.path.abspath(path)))
        self.player.play()
        self.stop_button.setEnabled(True)
        self.say_status("Playing the response.")

    def piper_finished(self):
        self.piper_worker = self._cleanup_worker(self.piper_worker)
        self.listen_button.setEnabled(bool(self.answer.toPlainText().strip()))
        if self.gemini_worker is None or not self.gemini_worker.isRunning():
            self.set_busy(False)

    def playback_state_changed(self, state):
        if state == QMediaPlayer.PlaybackState.StoppedState:
            self.stop_button.setEnabled(False)

    def stop_audio(self):
        self.player.stop()
        self.stop_button.setEnabled(False)

    def delete_old_audio(self):
        if self.current_audio_path and os.path.exists(self.current_audio_path):
            try:
                os.remove(self.current_audio_path)
            except OSError:
                pass
        self.current_audio_path = None

    # ----------------------------- COMMON HELPERS -----------------------------

    @staticmethod
    def _cleanup_worker(worker):
        if worker is not None:
            worker.deleteLater()
        return None

    def set_busy(self, busy, message=None):
        if message:
            self.say_status(message)
        self.progress.setVisible(busy)
        self.describe_button.setEnabled(not busy)
        self.document_button.setEnabled(not busy)
        self.ask_button.setEnabled(not busy)
        self.camera_button.setEnabled(not busy)

    def say_status(self, message):
        self.status.setText(message)

    def show_error(self, message):
        self.answer.setPlainText(message)
        self.say_status("An operation failed. Check the error message.")
        self.listen_button.setEnabled(False)

    def clear_response(self):
        self.stop_audio()
        self.answer.clear()
        self.question.clear()
        self.listen_button.setEnabled(False)
        self.say_status("Ready. Choose an action.")

    def closeEvent(self, event):
        self.camera_timer.stop()
        if self.camera is not None:
            self.camera.release()
            self.camera = None
        self.player.stop()

        workers = [self.ocr_worker, self.gemini_worker, self.piper_worker]
        active = [worker for worker in workers if worker is not None and worker.isRunning()]
        if active:
            QMessageBox.information(
                self, "Please wait",
                "The application is still processing a request. Wait for it to finish, then close."
            )
            event.ignore()
            return
        self.delete_old_audio()
        event.accept()


# ----------------------------- APPLICATION ENTRY POINT -----------------------------

if __name__ == "__main__":
    app = QApplication(sys.argv)
    font = QFont()
    font.setFamilies(["Segoe UI", "DejaVu Sans", "Noto Sans", "Sans Serif"])
    font.setPointSize(11)
    app.setFont(font)
    window = AIVisionAssistant()
    if window.compact:
        window.showFullScreen()
    else:
        window.show()
    sys.exit(app.exec())