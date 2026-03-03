# Criminal Activity Detection System

Real-time detection and analysis of weapons and criminal activities in video streams using YOLOv8 object detection.

## 🎯 Overview

This project provides an intelligent video analysis system that automatically detects weapons and criminal activities in video footage. It leverages state-of-the-art YOLOv8 object detection model to identify people and weapons, combined with advanced tracking, annotation, and relationship analysis.

**Key Features:**

- ⚡ Real-time weapon and person detection
- 👥 Multi-object tracking across frames
- 🔄 Relationship and interaction analysis
- 🎨 Visual annotation with bounding boxes
- 🌐 Web-based interface for video uploads and processing
- 💻 Command-line interface for batch processing
- 📊 Detailed detection reports and statistics

## 📋 System Architecture

```
┌─────────────────┐
│  Video Input    │
└────────┬────────┘
         │
    ┌────▼──────────┐
    │   Detector    │  (YOLOv8 Model)
    │ (Weapons/     │
    │  People)      │
    └────┬──────────┘
         │
    ┌────▼──────────┐
    │   Tracker     │  (Multi-object tracking)
    └────┬──────────┘
         │
    ┌────▼──────────┐
    │ Relations &   │  (Interaction analysis)
    │ Roles         │
    └────┬──────────┘
         │
    ┌────▼──────────┐
    │  Annotator    │  (Visual output)
    └────┬──────────┘
         │
    ┌────▼──────────┐
    │  Output       │  (Video/Reports)
    └───────────────┘
```

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- CUDA 11.8+ (for GPU acceleration, recommended)
- PyTorch
- 4GB+ disk space for model weights

### Installation

1. **Clone the repository**

   ```bash
   git clone <repository-url>
   cd qriocity
   ```

2. **Create a virtual environment** (recommended)

   ```bash
   python -m venv venv
   # Windows
   venv\Scripts\activate
   # Linux/Mac
   source venv/bin/activate
   ```

3. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

4. **Verify model weights**
   - Ensure `weights/best.pt` is in the project root
   - The pre-trained YOLOv8 model (~100MB) will be automatically loaded on first run

## 📖 Usage

### Web Interface (Recommended)

Start the Flask web server:

```bash
python run.py
```

Then open your browser and navigate to:

```
http://localhost:5001
```

**Features:**

- Upload video files via web interface
- Real-time processing status
- Download annotated video
- View detection statistics and reports

### Command Line Interface

Process a video file from the command line:

```bash
python run.py --cli --video path/to/video.mp4 --output outputs/
```

**Options:**

- `--video`: Path to input video file (required)
- `--output`: Output directory for results (default: `outputs/`)
- `--confidence`: Detection confidence threshold (default: 0.25, range: 0-1)

Example:

```bash
python run.py --cli --video surveillance.mp4 --confidence 0.5
```

## 📁 Project Structure

```
qriocity/
├── app/                    # Flask web application
│   ├── app.py             # Main Flask app and routes
│   ├── __init__.py
│   ├── static/            # CSS, JavaScript
│   │   └── style.css
│   └── templates/         # HTML templates
│       ├── index.html     # Home page
│       ├── processing.html # Processing status
│       └── result.html    # Results page
├── src/                   # Core processing modules
│   ├── detector.py        # YOLOv8 weapon detection
│   ├── annotator.py       # Video frame annotation
│   ├── tracker.py         # Multi-object tracking
│   ├── pipeline.py        # Processing pipeline
│   ├── relations.py       # Interaction analysis
│   ├── roles.py           # Role classification
│   └── __init__.py
├── weights/               # Pre-trained models
│   └── best.pt           # YOLOv8 model weights
├── uploads/               # Temporary upload storage
├── outputs/               # Processing results
├── run.py                # Entry point
├── requirements.txt      # Python dependencies
└── README.md
```

## 🔧 Configuration

### Model Configuration

The detector is optimized for RTX 3050 (6GB VRAM) but works with other GPUs. Adjust parameters in `src/detector.py`:

```python
# Default settings
confidence_threshold = 0.25
inference_size = 640
device = 'cuda' if torch.cuda.is_available() else 'cpu'
```

### Flask Configuration

Modify in `app/app.py`:

```python
MAX_CONTENT_LENGTH = 500 * 1024 * 1024  # 500MB max upload
app.config['MAX_VIDEO_DURATION'] = 600  # 10 minutes max
```

## 📦 Dependencies

### Core ML

- **torch**: Deep learning framework
- **torchvision**: Computer vision utilities
- **ultralytics**: YOLOv8 implementation

### Video Processing

- **opencv-python**: Video/image processing
- **numpy**: Numerical computing

### Web Framework

- **flask**: Web server
- **werkzeug**: WSGI utilities

### Utilities

- **tqdm**: Progress bars
- **pyyaml**: Configuration files

## 🎓 How It Works

### 1. Detection (YOLOv8)

- Detects two classes: **person** and **weapon**
- Confidence threshold: 0.25 (adjustable)
- Inference size: 640×640 pixels
- GPU-accelerated inference

### 2. Tracking

- Maintains consistent IDs across frames
- Tracks person and weapon positions over time
- Handles appearance/disappearance of objects

### 3. Relationship Analysis

- Analyzes spatial relationships between people and weapons
- Detects proximity alerts
- Classifies interaction types

### 4. Annotation

- Draws bounding boxes around detected objects
- Labels with class names and confidence scores
- Color-coded: Red for weapons, Green for people
- Adds tracking IDs for each detected object

### 5. Output

- Annotated video with detections
- JSON report with detailed statistics
- CSV export of frame-by-frame detections

## 📊 Output Format

### Video Output

- Annotated MP4 file with detected objects highlighted
- Original resolution maintained
- Processing timestamp included

### Report Files

**detection_report.json**

```json
{
  "filename": "video.mp4",
  "total_frames": 1500,
  "fps": 30,
  "detections": {
    "person": 245,
    "weapon": 12,
    "confidence_avg": 0.87
  }
}
```

## 🛠️ Troubleshooting

### CUDA/GPU Issues

```bash
# Check if CUDA is available
python -c "import torch; print(torch.cuda.is_available())"

# Force CPU mode (slower but works)
# Edit src/detector.py and change: device = 'cpu'
```

### Out of Memory Error

- Reduce inference batch size
- Process shorter video clips
- Use CPU mode for small videos

### Model Not Found

- Ensure `weights/best.pt` exists in project root
- Model will auto-download on first run if missing (300MB download)

## 🔐 Security Considerations

- Uploaded files are temporary and cleaned up after processing
- No external API calls; fully local processing
- HTTPS recommended for production deployment
- User authentication should be implemented for production use

## 📈 Performance

**Tested on RTX 3050 (6GB VRAM):**

- Single frame inference: ~50ms
- Full HD video (1080p @ 30fps): ~25 seconds per minute of video
- Memory usage: ~3.5GB during processing

## 🤝 Contributing

Contributions are welcome! Areas for improvement:

- Additional threat detection categories
- Improved tracking algorithms
- Performance optimization
- Enhanced UI/UX
- Multi-GPU support

## 📝 License

[Add your license here]

## 👨‍💻 Author

Created for criminal activity detection and surveillance applications.

## ⚠️ Disclaimer

This system is designed for authorized surveillance and security purposes only. Ensure compliance with local privacy laws and regulations when deploying this system. Unauthorized surveillance may be illegal in your jurisdiction.

## 📞 Support

For issues, feature requests, or questions:

1. Check existing issues on GitHub
2. Review troubleshooting section above
3. Create a detailed issue report with:
   - System specifications
   - Error messages
   - Steps to reproduce
   - Sample video (if possible)
