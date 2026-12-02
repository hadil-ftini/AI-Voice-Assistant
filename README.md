# VISTA – Intelligent Vision & Accessibility Assistant

\<p align="center">   \<img src="logo.png" width="110" alt="VISTA Logo"> \</p>

\<h3 align="center">   An AI-powered vision and voice assistant combining Gemini Vision, OCR and neural Text-to-Speech. \</h3>

\<p align="center">   \<img src="[https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white](https://img.shields.io/badge/Python-3.x-3776AB?logo=python\&logoColor=white)">   \<img src="[https://img.shields.io/badge/GUI-PySide6-41CD52?logo=qt&logoColor=white](https://img.shields.io/badge/GUI-PySide6-41CD52?logo=qt\&logoColor=white)">   \<img src="[https://img.shields.io/badge/AI-Google%20Gemini-4285F4?logo=google](https://img.shields.io/badge/AI-Google%20Gemini-4285F4?logo=google)">   \<img src="[https://img.shields.io/badge/OCR-Tesseract-7B61A8](https://img.shields.io/badge/OCR-Tesseract-7B61A8)">   \<img src="[https://img.shields.io/badge/TTS-Piper-8A2BE2](https://img.shields.io/badge/TTS-Piper-8A2BE2)">   \<img src="[https://img.shields.io/badge/Architecture-VITS-orange](https://img.shields.io/badge/Architecture-VITS-orange)">   \<img src="[https://img.shields.io/badge/Platform-Windows%20%7C%20Linux-lightgrey](https://img.shields.io/badge/Platform-Windows%20%7C%20Linux-lightgrey)"> \</p>

---

## 1. Project Overview

**VISTA (Vision & Intelligent Speech Technology Assistant)** is a Python-based desktop application designed to combine computer vision, artificial intelligence, Optical Character Recognition (OCR), and neural speech synthesis in an accessible graphical interface.

The application helps users interact with visual information through camera input, image analysis, text extraction, and spoken AI-generated responses.

It integrates Google's Gemini multimodal AI model with local Piper Text-to-Speech (TTS), creating a system that can interpret visual content and communicate the results through synthesized speech.

VISTA provides three main interaction capabilities:

- **Scene Understanding:** Analyze camera images or uploaded pictures and generate natural-language descriptions using Gemini.
- **Text Recognition:** Extract printed text from images using OpenCV and Tesseract OCR.
- **AI Interaction:** Ask questions about visual content or submit general questions and receive spoken responses.

The project combines cloud-based multimodal intelligence with local neural speech synthesis, making it a practical example of an AI-powered accessibility application.

## 2. Key Features

### AI-Powered Vision

- Real-time camera preview.
- Load images from the computer.
- Analyze visual scenes using Gemini Vision.
- Identify visible objects and their approximate positions.
- Describe visual information in natural language.
- Ask questions about an uploaded or camera-captured image.

### Optical Character Recognition

- Extract printed text from images.
- Capture images directly from the camera.
- Image preprocessing using OpenCV.
- Grayscale conversion and image resizing.
- Gaussian blur and Otsu thresholding.
- OCR using Tesseract.
- English and French language configuration.

### Neural Text-to-Speech

- Convert AI-generated responses into speech.
- Local speech synthesis using Piper.
- Pretrained VITS-based voice models.
- Generate WAV audio files.
- Automatic playback through Qt Multimedia.
- Stop audio playback.
- Read extracted OCR text aloud.

### Desktop Application

- Modern PySide6 graphical interface.
- Dark and light themes.
- Responsive interface layout.
- Compact 800 × 480 display support.
- Background processing with QThread.
- Loading indicators and status messages.
- Keyboard shortcuts.

## 3. System Architecture

VISTA follows a hybrid AI architecture, combining cloud-based visual intelligence with local OCR and speech synthesis.

### Overall Architecture

```mermaid
flowchart TD
    A["User"] --> B["PySide6 Interface"]

    B --> C["Camera Input"]
    B --> D["Image Upload"]
    B --> E["Text Question"]

    C --> F["Image Processing"]
    D --> F

    F --> G["Gemini Vision API"]
    E --> G

    F --> H["OpenCV Preprocessing"]
    H --> I["Tesseract OCR"]

    G --> J["AI-Generated Response"]
    I --> K["Extracted Text"]

    J --> L["Text Preprocessing"]
    K --> L

    L --> M["Piper TTS"]
    M --> N["VITS-Based Voice Model"]
    N --> O["WAV Audio"]
    O --> P["Qt Multimedia"]
    P --> Q["Speaker Output"]
```

### Processing Pipeline

**Step 1 – Visual Input**

The user starts the camera or selects an image from the computer.

**Step 2 – Visual Understanding**

The image is sent to Gemini through the Google GenAI SDK. Gemini generates a description based on the visual content.

**Step 3 – OCR Processing**

For text extraction, OpenCV prepares the image and Tesseract performs optical character recognition.

**Step 4 – Text Generation**

The AI-generated description, answer, or extracted text is displayed in the interface.

**Step 5 – Text Preprocessing**

The application removes Markdown formatting and unnecessary symbols to prepare readable speech.

**Step 6 – Speech Synthesis**

Piper processes the text using a pretrained neural voice model.

**Step 7 – Audio Output**

A WAV file is generated and played through Qt Multimedia.

## 4. AI and Speech Technologies

### 4.1 Gemini Multimodal AI

VISTA uses Google's Gemini API for intelligent question answering and visual understanding.

The application sends text prompts and, when applicable, image data to Gemini using the Google GenAI Python SDK.

The model can be used to:

- Describe objects and scenes.
- Identify visible information.
- Interpret uploaded images.
- Answer questions about visual content.
- Generate natural-language explanations.

The Gemini model is configurable through an environment variable.

Documentation: [https://ai.google.dev/gemini-api/docs](https://ai.google.dev/gemini-api/docs)

### 4.2 Computer Vision and OCR

OpenCV is used to acquire and preprocess images before text extraction.

The OCR processing pipeline includes:

1. Image acquisition.
2. BGR-to-grayscale conversion.
3. Image resizing when required.
4. Gaussian blur.
5. Otsu binary thresholding.
6. Tesseract text extraction.

Tesseract uses configurable language settings. The default configuration is `eng+fra`.

The application also retries OCR with a different page segmentation mode when the initial extraction produces insufficient text.

Technologies:

- OpenCV
- NumPy
- PyTesseract
- Tesseract OCR Engine

### 4.3 Neural Text-to-Speech: Piper and VITS

VISTA uses Piper for local neural Text-to-Speech.

Piper is a lightweight speech synthesis engine that supports pretrained ONNX voice models.

The voice models used by Piper are based on neural speech synthesis architectures, including VITS.

#### What is VITS?

VITS stands for:

**Variational Inference with adversarial learning for end-to-end Text-to-Speech.**

It is an end-to-end neural TTS architecture introduced by Jaehyeon Kim, Jungil Kong, and Juhee Son in 2021.

VITS combines several techniques:

- Conditional Variational Autoencoders (VAE).
- Normalizing Flows.
- Stochastic Duration Prediction.
- Adversarial Training.
- Neural Waveform Generation.

Its objective is to generate natural speech directly from text while modeling pronunciation, rhythm, and variations in speech duration.

#### Main VITS Components

| Component                     | Function                                                   |
| ----------------------------- | ---------------------------------------------------------- |
| Text Encoder                  | Encodes phoneme sequences into linguistic representations. |
| Posterior Encoder             | Learns latent speech representations during training.      |
| Prior Distribution            | Models latent representations conditioned on text.         |
| Stochastic Duration Predictor | Models phoneme durations and speaking rhythm.              |
| Normalizing Flows             | Transforms latent distributions.                           |
| Waveform Decoder              | Generates the audio waveform.                              |
| Discriminator                 | Evaluates speech realism during adversarial training.      |

#### VITS Inference Architecture

During inference, the trained voice model generates speech without repeating the training process.

```mermaid
flowchart TD
    A["Input Text"] --> B["Text Normalization"]
    B --> C["Phonemization"]
    C --> D["Text Encoder"]
    D --> E["Duration Prediction"]
    E --> F["Latent Representation"]
    F --> G["Normalizing Flow"]
    G --> H["Waveform Decoder"]
    H --> I["Generated Audio"]
```

The posterior encoder and discriminator are principally training components. They are not separate stages of the ordinary Piper inference pipeline.

#### Voice Model Format

A Piper voice normally requires two matching files:

```text
voice_model.onnx
voice_model.onnx.json
```

- `.onnx`: Trained neural network model.
- `.onnx.json`: Voice configuration and phoneme-related metadata.

#### Default and Custom Voice Models

The current application uses the following default configuration:

```python
PIPER_MODEL = os.getenv(
    "PIPER_MODEL",
    "en_US-lessac-medium"
)
```

A custom-trained voice can also be configured:

```text
models/
├── hadil_ljspeech.onnx
└── hadil_ljspeech.onnx.json
```

To use this custom model, configure `PIPER_MODEL` with the path to its ONNX file.

**Note:** The custom LJ Speech model is an optional voice configuration. It is not automatically included or selected by the current repository.

## 5. Technologies and Tools

| Technology        | Role                                 |
| ----------------- | ------------------------------------ |
| Python            | Main development language            |
| PySide6           | Desktop graphical interface          |
| Google Gemini API | Multimodal AI and question answering |
| Google GenAI SDK  | Communication with Gemini            |
| OpenCV            | Image acquisition and preprocessing  |
| NumPy             | Image data processing                |
| Tesseract OCR     | Optical character recognition        |
| PyTesseract       | Python interface for Tesseract       |
| Piper TTS         | Local neural speech synthesis        |
| VITS              | Neural TTS architecture              |
| ONNX              | Voice model inference format         |
| Qt Multimedia     | WAV playback                         |
| QThread           | Asynchronous background processing   |

## 6. Repository Structure

```text
AI-Voice-Assistant/
│
├── main.py
├── test.py
│
├── VISTA_app_background.png
├── logo.png
│
├── README.md
├── requirements.txt
├── .env.example
├── .gitignore
│
├── models/
│   ├── hadil_ljspeech.onnx
│   └── hadil_ljspeech.onnx.json
│
├── assets/
│   └── screenshots/
│       ├── main-interface.png
│       ├── dark-theme.png
│       └── light-theme.png
│
└── docs/
    ├── ARCHITECTURE.md
    └── VITS.md
```

The `models/`, `assets/screenshots/`, and `docs/` directories are suggested additions. They do not all exist in the current repository.

The current application also requires `VISTA_app_background.png` and optionally uses `logo.png`, which must remain beside `main.py`.

## 7. Installation and Setup

### Prerequisites

Before installing the application, ensure that you have:

- Python installed.
- pip package manager.
- A working camera (optional).
- Internet access for Gemini API requests.
- A valid Google Gemini API key.
- Tesseract OCR installed separately.

### Step 1 – Clone the Repository

```bash
git clone https://github.com/hadil-ftini/AI-Voice-Assistant.git

cd AI-Voice-Assistant
```

### Step 2 – Create a Virtual Environment

**Windows:**

```powershell
python -m venv venv
venv\Scripts\activate
```

**Linux:**

```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3 – Install Python Dependencies

```bash
pip install -r requirements.txt
```

### Step 4 – Install Tesseract OCR

Tesseract is a separate system application and is not installed by PyTesseract.

**Windows:**

Download and install Tesseract OCR:

[https://github.com/UB-Mannheim/tesseract/wiki](https://github.com/UB-Mannheim/tesseract/wiki)

Make sure the English and French language data are installed.

If Tesseract is not automatically detected, configure its executable path using `TESSERACT_CMD`.

**Linux (Ubuntu/Debian):**

```bash
sudo apt update

sudo apt install tesseract-ocr tesseract-ocr-eng tesseract-ocr-fra
```

Verify installation:

```bash
tesseract --version
```

### Step 5 – Configure Gemini API

Obtain your API key:

[https://aistudio.google.com/apikey](https://aistudio.google.com/apikey)

The application reads the key from the `GEMINI_API_KEY` environment variable.

**Windows PowerShell:**

```powershell
$env:GEMINI_API_KEY="YOUR_API_KEY"
```

**Linux:**

```bash
export GEMINI_API_KEY="YOUR_API_KEY"
```

Do not publish your API key.

### Step 6 – Configure the Application

The application supports the following environment variables:

| Variable             | Description                             | Default                 |
| -------------------- | --------------------------------------- | ----------------------- |
| `GEMINI_API_KEY`     | Gemini API key                          | Required                |
| `GEMINI_MODEL`       | Gemini model identifier                 | `gemini-3.5-flash-lite` |
| `PIPER_MODEL`        | Piper voice model                       | `en_US-lessac-medium`   |
| `PIPER_LENGTH_SCALE` | Speech duration scaling                 | `0.95`                  |
| `TESSERACT_LANG`     | OCR languages                           | `eng+fra`               |
| `TESSERACT_CMD`      | Tesseract executable path               | System PATH             |
| `CAMERA_INDEX`       | Camera device index                     | `0`                     |
| `COMPACT_UI`         | Force compact interface when set to `1` | Automatic               |

The default Gemini model must be available for your API account. You can override it with a supported model:

```powershell
$env:GEMINI_MODEL="YOUR_AVAILABLE_MODEL"
```

To use a custom voice:

```powershell
$env:PIPER_MODEL="C:\path\to\hadil_ljspeech.onnx"
```

The matching `.onnx.json` file must be beside the ONNX model.

### Step 7 – Launch VISTA

```bash
python main.py
```

The graphical interface should open automatically.

## 8. User Guide

### A. Describe a Scene

1. Launch the application.
2. Click **Start camera** or use **OPEN IMAGE**.
3. Select **DESCRIBE**.
4. Wait for Gemini to analyze the image.
5. Read the generated description or listen to it through Piper.

### B. Extract Text from an Image

1. Start the camera or open an image.
2. Use the text-reading action available in the application.
3. OpenCV preprocesses the captured image.
4. Tesseract extracts the visible text.
5. The recognized text is displayed and can be read aloud.

### C. Ask a Question

1. Enter a question in the question field.
2. Optionally load an image or capture a camera frame.
3. Click **Ask**.
4. Gemini generates a response.
5. The response is displayed and automatically converted into speech.

### D. Audio Controls

- **Read aloud:** Generate speech from the displayed response.
- **Stop:** Stop audio playback.
- **Clear:** Clear the current question and response.
- **Theme:** Switch between light and dark modes.

### Keyboard Shortcuts

| Shortcut       | Action            |
| -------------- | ----------------- |
| `Ctrl + Enter` | Submit question   |
| `F11`          | Toggle fullscreen |
| `Ctrl + Q`     | Close application |

## 9. Configuration and Implementation Details

### Background Processing

VISTA uses PySide6 `QThread` workers to keep time-consuming tasks outside the main graphical interface.

The current implementation includes:

- `GeminiWorker`: Handles Gemini API requests.
- `OCRWorker`: Performs image preprocessing and text extraction.
- `PiperWorker`: Generates WAV speech using Piper.

This design improves interface responsiveness while AI requests, OCR, and speech synthesis are running.

### Audio Generation

Piper is executed as a Python module through a subprocess:

```bash
python -m piper
```

The application passes the selected voice model, speech duration setting, and output WAV path to Piper.

Temporary WAV files are created locally and cleaned up by the application.

### Image Processing

The application uses OpenCV to acquire frames from the camera and process images for OCR.

Supported uploaded image formats include JPEG, PNG, WebP, and BMP.

## 10. Privacy and Limitations

- Gemini requests require an internet connection.
- Images sent for visual analysis are transmitted to Google's Gemini API.
- Text questions and image content may be processed by Google's services according to the applicable API terms and privacy settings.
- OCR is performed locally using Tesseract.
- Piper speech synthesis is performed locally.
- A microphone-based speech input system is not currently implemented.
- The application does not guarantee the safety of objects, people, or walking paths based on visual analysis.
- Camera availability depends on the device and operating system.
- Recognition accuracy depends on image quality, lighting, text orientation, and language data.

**Accessibility notice:** VISTA is an assistive information tool, not a substitute for a mobility aid, professional assistance, or independent safety assessment.

## 11. Troubleshooting

| Problem                  | Possible Solution                                                      |
| ------------------------ | ---------------------------------------------------------------------- |
| Gemini API key missing   | Configure `GEMINI_API_KEY` and restart the application.                |
| Gemini 429 error         | Check API quotas and usage limits.                                     |
| Gemini 503 error         | Wait and retry or choose an available model.                           |
| Camera unavailable       | Check the camera connection and `CAMERA_INDEX`.                        |
| Tesseract not found      | Install Tesseract and configure `TESSERACT_CMD`.                       |
| OCR returns no text      | Improve lighting, focus, image quality, or OCR language configuration. |
| Piper model not found    | Check the voice model name and matching configuration file.            |
| Audio not playing        | Check system audio output and Qt Multimedia support.                   |
| Background image missing | Keep `VISTA_app_background.png` beside `main.py`.                      |

## 12. Future Improvements

Potential future developments include:

- Voice input using Speech-to-Text.
- Real-time conversational voice interaction.
- Multilingual speech synthesis.
- Custom-trained VITS voice integration.
- User-selectable voices and speaking speed.
- Raspberry Pi deployment.
- Optimized edge AI inference.
- Conversation history.
- More advanced document understanding.
- Offline language model integration.

## 13. References

**Research Paper**

Kim, J., Kong, J., & Son, J. (2021).

*Conditional Variational Autoencoder with Adversarial Learning for End-to-End Text-to-Speech.*

International Conference on Machine Learning (ICML).

[https://proceedings.mlr.press/v139/kim21f.html](https://proceedings.mlr.press/v139/kim21f.html)

**Technical Documentation**

- Google Gemini API: [https://ai.google.dev/gemini-api/docs](https://ai.google.dev/gemini-api/docs)
- Piper TTS: [https://github.com/OHF-Voice/piper1-gpl](https://github.com/OHF-Voice/piper1-gpl)
- PySide6: [https://doc.qt.io/qtforpython-6/](https://doc.qt.io/qtforpython-6/)
- OpenCV: [https://docs.opencv.org/](https://docs.opencv.org/)
- Tesseract OCR: [https://github.com/tesseract-ocr/tesseract](https://github.com/tesseract-ocr/tesseract)

## 14. Author

**Hadil Ftini**

Electrical Engineering Student | Embedded Systems | AI Vision | Robotics

- GitHub: [https://github.com/hadil-ftini](https://github.com/hadil-ftini)
- LinkedIn: [https://www.linkedin.com/in/ftini-hadil/](https://www.linkedin.com/in/ftini-hadil/)
- Portfolio: [https://hadil-ftini.github.io/](https://hadil-ftini.github.io/)

---

## License

No project license is currently specified. Add a `LICENSE` file before granting others permission to reuse, modify, or redistribute the project.

Check the licenses of the third-party libraries, Piper software, and individual voice models separately.
