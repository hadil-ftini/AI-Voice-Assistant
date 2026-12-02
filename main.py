import importlib.util
import os
import re
import shutil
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

APP_DIR = Path(__file__).resolve().parent

API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
PIPER_MODEL = os.getenv("PIPER_MODEL", "en_US-lessac-medium").strip()
PIPER_LENGTH_SCALE = os.getenv("PIPER_LENGTH_SCALE", "0.95").strip()
ESPEAK_VOICE = os.getenv("ESPEAK_VOICE", "en").strip()
TESSERACT_LANG = os.getenv("TESSERACT_LANG", "eng+fra").strip()
CAMERA_INDEX = int(os.getenv("CAMERA_INDEX", "0"))
COMPACT_WIDTH, COMPACT_HEIGHT = 800, 480
# Set LOGOUT_SESSION=1 to also end the Raspberry Pi desktop session on logout.
LOGOUT_SESSION = os.getenv("LOGOUT_SESSION", "0").strip() == "1"

if os.getenv("TESSERACT_CMD"):
    pytesseract.pytesseract.tesseract_cmd = os.environ["TESSERACT_CMD"]

client = genai.Client(api_key=API_KEY) if API_KEY else None

SPEECH_SETUP_HELP = (
    "To fix speech on the Raspberry Pi, run these commands in the project folder:\n"
    "  python3 -m pip install --break-system-packages piper-tts\n"
    "  python3 -m piper.download_voices en_US-lessac-medium\n"
    "  sudo apt install -y espeak-ng alsa-utils   (backup voice)\n"
    "Then restart the application."
)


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


def find_piper_command():
    """Return the command that starts Piper, or None if Piper is not installed.

    The app may be started with /usr/bin/python3 while Piper lives in a virtual
    environment (or the other way round), so several places are checked.
    """
    # 1. A piper executable next to the running Python, in a project venv, or in ~/.local/bin
    executables = [
        Path(sys.executable).parent / "piper",
        APP_DIR / ".venv" / "bin" / "piper",
        APP_DIR / "venv" / "bin" / "piper",
        Path.home() / ".local" / "bin" / "piper",
    ]
    for exe in executables:
        if exe.is_file() and os.access(exe, os.X_OK):
            return [str(exe)]
    # 2. A piper executable on PATH
    on_path = shutil.which("piper")
    if on_path:
        return [on_path]
    # 3. The piper module inside the Python that runs this app
    if importlib.util.find_spec("piper") is not None:
        return [sys.executable, "-m", "piper"]
    # 4. The piper module inside a project virtual environment
    for python in (APP_DIR / ".venv" / "bin" / "python", APP_DIR / "venv" / "bin" / "python"):
        if python.is_file():
            try:
                probe = subprocess.run(
                    [str(python), "-c", "import piper"],
                    capture_output=True, timeout=30, check=False,
                )
            except (OSError, subprocess.TimeoutExpired):
                continue
            if probe.returncode == 0:
                return [str(python), "-m", "piper"]
    return None


def find_voice_model():
    """Return the path of the Piper .onnx voice file, or None."""
    raw = Path(PIPER_MODEL).expanduser()
    if raw.is_file():
        return raw
    file_name = raw.name if raw.suffix == ".onnx" else raw.name + ".onnx"
    folders = [
        APP_DIR, APP_DIR / "voices", APP_DIR / "models", APP_DIR / "piper",
        Path.cwd(), Path.home(), Path.home() / "piper", Path.home() / "voices",
        Path.home() / ".local" / "share" / "piper",
    ]
    if raw.parent != Path("."):
        folders.insert(0, raw.parent)
    for folder in folders:
        candidate = folder / file_name
        if candidate.is_file():
            return candidate
    return None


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
                    "TIMED OUT", "TIMEOUT", "CONNECTION",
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
    """Text to speech: Piper first, espeak-ng as an automatic backup."""

    audio_ready = Signal(str)
    error_occurred = Signal(str)
    status_changed = Signal(str)

    def __init__(self, text, output_path):
        super().__init__()
        self.text = text
        self.output_path = output_path

    def wav_is_valid(self):
        return os.path.isfile(self.output_path) and os.path.getsize(self.output_path) > 44

    def run_piper(self, command, model, text):
        """Return (success, error message)."""
        config = Path(str(model) + ".json")
        if not config.is_file():
            return False, (
                f"The voice config file is missing: {config}\n"
                "Download the voice again so that both the .onnx and .onnx.json files exist."
            )
        full_command = command + [
            "--model", str(model),
            "--output_file", self.output_path,
            "--length_scale", PIPER_LENGTH_SCALE,
        ]
        try:
            result = subprocess.run(
                full_command, input=text, capture_output=True,
                text=True, timeout=300, check=False,
            )
        except subprocess.TimeoutExpired:
            return False, "Piper took too long to generate the audio."
        except OSError as exc:
            return False, f"Piper could not be started: {exc}"
        if result.returncode != 0:
            details = (result.stderr or result.stdout or "Unknown Piper error").strip()
            return False, "Piper failed:\n" + details[-600:]
        if not self.wav_is_valid():
            return False, "Piper did not create a valid WAV file."
        return True, ""

    def run_espeak(self, espeak, text):
        """Return (success, error message)."""
        try:
            result = subprocess.run(
                [espeak, "-v", ESPEAK_VOICE, "-s", "155", "-w", self.output_path],
                input=text, capture_output=True, text=True, timeout=120, check=False,
            )
        except subprocess.TimeoutExpired:
            return False, "espeak-ng took too long to generate the audio."
        except OSError as exc:
            return False, f"espeak-ng could not be started: {exc}"
        if result.returncode != 0:
            details = (result.stderr or result.stdout or "Unknown espeak-ng error").strip()
            return False, "espeak-ng failed:\n" + details[-300:]
        if not self.wav_is_valid():
            return False, "espeak-ng did not create a valid WAV file."
        return True, ""

    def run(self):
        try:
            self.status_changed.emit("Generating speech with Piper...")
            # Piper treats every line as a separate sentence; keep it as one text.
            text = re.sub(r"\s*\n\s*", " ", self.text).strip()
            if not text:
                raise RuntimeError("There is no text to read.")

            problems = []
            command = find_piper_command()
            model = find_voice_model()

            if command is None:
                problems.append(
                    "Piper is not installed for the Python that runs this app "
                    f"({sys.executable})."
                )
            elif model is None:
                problems.append(
                    f"The Piper voice '{PIPER_MODEL}' was not found. Put the .onnx and "
                    ".onnx.json files next to main.py or set PIPER_MODEL to the full path."
                )
            else:
                ok, error = self.run_piper(command, model, text)
                if ok:
                    self.audio_ready.emit(self.output_path)
                    return
                problems.append(error)

            # Backup voice so the app can still speak.
            espeak = shutil.which("espeak-ng") or shutil.which("espeak")
            if espeak:
                self.status_changed.emit("Piper unavailable. Using the backup voice...")
                ok, error = self.run_espeak(espeak, text)
                if ok:
                    self.audio_ready.emit(self.output_path)
                    return
                problems.append(error)
            else:
                problems.append("No backup voice (espeak-ng) is installed.")

            raise RuntimeError("\n".join(problems) + "\n\n" + SPEECH_SETUP_HELP)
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
        QPushButton#logoutButton { min-height: 28px; padding: 3px 8px; border-radius: 11px; font-size: 13px;
            background: rgba(170, 40, 50, 220); border: 2px solid rgba(255, 130, 140, 170); color: #FFFFFF; }
        QPushButton#logoutButton:hover { background: rgba(205, 55, 68, 240); border-color: #FFB3BA; }
        QPushButton#logoutButton:pressed { background: #8E1F2A; }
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
        QPushButton#logoutButton { background: rgba(190, 45, 58, 235); color: #FFFFFF; border-color: #E8828C; }
        QPushButton#logoutButton:hover { background: #D63A4A; border-color: #FFB3BA; }
        QPushButton#logoutButton:pressed { background: #8E1F2A; }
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
        QPushButton#themeButton, QPushButton#logoutButton { min-height: 28px; padding: 3px 6px; }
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
        self.player.errorOccurred.connect(self.player_error)

        # Backup playback with "aplay" if Qt Multimedia cannot play the WAV on the Pi.
        self.aplay_process = None
        self.aplay_timer = QTimer(self)
        self.aplay_timer.timeout.connect(self.check_aplay)

        self.setWindowTitle("VISTA")
        if self.compact:
            self.setFixedSize(COMPACT_WIDTH, COMPACT_HEIGHT)
        else:
            self.resize(1100, 740)
            self.setMinimumSize(780, 600)

        self.background_pixmap = QPixmap(
            str(APP_DIR / "VISTA_app_background.png")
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
        logo_pixmap = QPixmap(str(APP_DIR / "logo.png"))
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

        # Logout button: closes the app cleanly (useful in fullscreen on the Pi).
        self.logout_button = QPushButton("⏻  Logout")
        self.logout_button.setObjectName("logoutButton")
        self.logout_button.setAccessibleName("Log out and close the application")
        self.logout_button.setMaximumWidth(96 if c else 112)
        self.logout_button.clicked.connect(self.logout)
        top.addWidget(self.logout_button)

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

    # ----------------------------- LOGOUT -----------------------------

    def logout(self):
        answer = QMessageBox.question(
            self, "Logout", "Close VISTA and log out?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        self.stop_audio()
        # closeEvent releases the camera, deletes the temp audio, and refuses
        # to close while Gemini / OCR / Piper is still running.
        self.close()
        if LOGOUT_SESSION and not self.isVisible():
            try:
                subprocess.Popen(
                    ["loginctl", "terminate-user", os.environ.get("USER", "pi")]
                )
            except OSError:
                pass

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

    # ----------------------------- SPEECH OUTPUT -----------------------------

    def show_result(self, text, status):
        self.answer.setPlainText(text)
        self.listen_button.setEnabled(bool(text.strip()))
        self.say_status(status)
        self.speak_answer()

    def show_speech_error(self, message):
        # The Gemini answer stays on screen; only the status explains the voice problem.
        self.say_status("Speech failed. The written answer is still available.")
        self.listen_button.setEnabled(bool(self.answer.toPlainText().strip()))
        details = QMessageBox(self)
        details.setIcon(QMessageBox.Icon.Warning)
        details.setWindowTitle("Voice output problem")
        details.setText("The answer could not be read aloud.")
        details.setDetailedText(message)
        details.setInformativeText(message.split("\n\n")[0][:300])
        details.exec()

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
        self.piper_worker.error_occurred.connect(self.show_speech_error)
        self.piper_worker.status_changed.connect(self.say_status)
        self.piper_worker.finished.connect(self.piper_finished)
        self.piper_worker.start()

    def play_audio(self, path):
        self.player.setSource(QUrl.fromLocalFile(os.path.abspath(path)))
        self.player.play()
        self.stop_button.setEnabled(True)
        self.say_status("Playing the response.")

    def player_error(self, error, message):
        # Qt Multimedia failed (common on a fresh Raspberry Pi): use aplay instead.
        if self.current_audio_path and os.path.isfile(self.current_audio_path):
            self.play_with_aplay(self.current_audio_path, message)

    def play_with_aplay(self, path, reason=""):
        if self.aplay_process is not None and self.aplay_process.poll() is None:
            return
        aplay = shutil.which("aplay")
        if aplay is None:
            self.say_status(
                "Audio playback failed. Install it with: sudo apt install alsa-utils. " + reason
            )
            return
        try:
            self.aplay_process = subprocess.Popen(
                [aplay, "-q", path],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
        except OSError as exc:
            self.say_status(f"Audio playback failed: {exc}")
            return
        self.stop_button.setEnabled(True)
        self.say_status("Playing the response.")
        self.aplay_timer.start(400)

    def check_aplay(self):
        if self.aplay_process is None or self.aplay_process.poll() is not None:
            self.aplay_timer.stop()
            self.aplay_process = None
            self.stop_button.setEnabled(False)

    def piper_finished(self):
        self.piper_worker = self._cleanup_worker(self.piper_worker)
        self.listen_button.setEnabled(bool(self.answer.toPlainText().strip()))
        if self.gemini_worker is None or not self.gemini_worker.isRunning():
            self.set_busy(False)

    def playback_state_changed(self, state):
        aplay_running = self.aplay_process is not None and self.aplay_process.poll() is None
        if state == QMediaPlayer.PlaybackState.StoppedState and not aplay_running:
            self.stop_button.setEnabled(False)

    def stop_audio(self):
        self.player.stop()
        self.aplay_timer.stop()
        if self.aplay_process is not None:
            if self.aplay_process.poll() is None:
                self.aplay_process.terminate()
            self.aplay_process = None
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
        workers = [self.ocr_worker, self.gemini_worker, self.piper_worker]
        active = [worker for worker in workers if worker is not None and worker.isRunning()]
        if active:
            QMessageBox.information(
                self, "Please wait",
                "The application is still processing a request. Wait for it to finish, then close."
            )
            event.ignore()
            return
        self.camera_timer.stop()
        if self.camera is not None:
            self.camera.release()
            self.camera = None
        self.stop_audio()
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
