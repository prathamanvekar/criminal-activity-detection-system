# app/app.py
"""
Flask Web Application for Criminal Activity Detection
"""

import os
import sys
import uuid
import threading
from pathlib import Path
from datetime import datetime
from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    send_file,
    jsonify,
    flash
)
from werkzeug.utils import secure_filename
import logging

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.pipeline import ProcessingPipeline

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)
app.secret_key = 'criminal-activity-detection-secret-key-2024'

# Configuration
BASE_DIR = Path(__file__).parent.parent
UPLOAD_FOLDER = BASE_DIR / 'uploads'
OUTPUT_FOLDER = BASE_DIR / 'outputs'
WEIGHTS_PATH = BASE_DIR / 'weights' / 'best.pt'

ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv', 'wmv'}
MAX_CONTENT_LENGTH = 500 * 1024 * 1024  # 500MB max

app.config['UPLOAD_FOLDER'] = str(UPLOAD_FOLDER)
app.config['OUTPUT_FOLDER'] = str(OUTPUT_FOLDER)
app.config['MAX_CONTENT_LENGTH'] = MAX_CONTENT_LENGTH

# Create directories
UPLOAD_FOLDER.mkdir(exist_ok=True)
OUTPUT_FOLDER.mkdir(exist_ok=True)

# Global state for tracking processing jobs
processing_jobs = {}
pipeline = None


def get_pipeline():
    """Lazy initialization of processing pipeline"""
    global pipeline
    if pipeline is None:
        logger.info("Initializing processing pipeline...")
        pipeline = ProcessingPipeline(
            model_path=str(WEIGHTS_PATH),
            confidence_threshold=0.25,
            use_half=True
        )
    return pipeline


def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def generate_job_id():
    """Generate unique job ID"""
    return str(uuid.uuid4())[:8]


def process_video_task(job_id, video_path, output_dir):
    """Background task for video processing"""
    try:
        processing_jobs[job_id]['status'] = 'processing'
        processing_jobs[job_id]['progress'] = 0

        def progress_callback(current, total):
            progress = int((current / total) * 100)
            processing_jobs[job_id]['progress'] = progress

        # Get pipeline and process
        pipe = get_pipeline()
        results = pipe.process_video(
            video_path,
            output_dir,
            progress_callback=progress_callback
        )

        processing_jobs[job_id]['status'] = 'completed'
        processing_jobs[job_id]['progress'] = 100
        processing_jobs[job_id]['results'] = results

        logger.info(f"Job {job_id} completed successfully")

    except Exception as e:
        logger.error(f"Job {job_id} failed: {str(e)}")
        processing_jobs[job_id]['status'] = 'failed'
        processing_jobs[job_id]['error'] = str(e)

    finally:
        # Clean up uploaded file
        try:
            if os.path.exists(video_path):
                os.remove(video_path)
                logger.info(f"Cleaned up uploaded file: {video_path}")
        except Exception as e:
            logger.warning(f"Failed to clean up file: {e}")


@app.route('/')
def index():
    """Home page with upload form"""
    return render_template('index.html')


@app.route('/upload', methods=['POST'])
def upload_video():
    """Handle video upload and start processing"""

    # Check if file was uploaded
    if 'video' not in request.files:
        flash('No video file uploaded', 'error')
        return redirect(url_for('index'))

    file = request.files['video']

    if file.filename == '':
        flash('No file selected', 'error')
        return redirect(url_for('index'))

    if not allowed_file(file.filename):
        flash(f'Invalid file type. Allowed: {", ".join(ALLOWED_EXTENSIONS)}', 'error')
        return redirect(url_for('index'))

    # Check if weights exist
    if not WEIGHTS_PATH.exists():
        flash('Model weights not found. Please add best.pt to weights folder.', 'error')
        return redirect(url_for('index'))

    try:
        # Generate job ID and save file
        job_id = generate_job_id()
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        saved_filename = f"{job_id}_{timestamp}_{filename}"
        video_path = os.path.join(app.config['UPLOAD_FOLDER'], saved_filename)

        file.save(video_path)
        logger.info(f"Video saved: {video_path}")

        # Create job output directory
        job_output_dir = os.path.join(app.config['OUTPUT_FOLDER'], job_id)
        os.makedirs(job_output_dir, exist_ok=True)

        # Initialize job status
        processing_jobs[job_id] = {
            'status': 'queued',
            'progress': 0,
            'filename': filename,
            'created_at': datetime.now().isoformat(),
            'results': None,
            'error': None
        }

        # Start processing in background thread
        thread = threading.Thread(
            target=process_video_task,
            args=(job_id, video_path, job_output_dir)
        )
        thread.daemon = True
        thread.start()

        logger.info(f"Started processing job: {job_id}")

        return redirect(url_for('processing', job_id=job_id))

    except Exception as e:
        logger.error(f"Upload failed: {str(e)}")
        flash(f'Upload failed: {str(e)}', 'error')
        return redirect(url_for('index'))


@app.route('/processing/<job_id>')
def processing(job_id):
    """Processing status page"""
    if job_id not in processing_jobs:
        flash('Job not found', 'error')
        return redirect(url_for('index'))

    job = processing_jobs[job_id]

    # If completed, redirect to results
    if job['status'] == 'completed':
        return redirect(url_for('results', job_id=job_id))

    # If failed, show error
    if job['status'] == 'failed':
        flash(f'Processing failed: {job.get("error", "Unknown error")}', 'error')
        return redirect(url_for('index'))

    return render_template('processing.html', job_id=job_id, job=job)


@app.route('/status/<job_id>')
def job_status(job_id):
    """API endpoint for job status (used by AJAX polling)"""
    if job_id not in processing_jobs:
        return jsonify({'error': 'Job not found'}), 404

    job = processing_jobs[job_id]
    return jsonify({
        'status': job['status'],
        'progress': job['progress'],
        'filename': job['filename']
    })


@app.route('/results/<job_id>')
def results(job_id):
    """Results page with download links"""
    if job_id not in processing_jobs:
        flash('Job not found', 'error')
        return redirect(url_for('index'))

    job = processing_jobs[job_id]

    if job['status'] != 'completed':
        return redirect(url_for('processing', job_id=job_id))

    return render_template('result.html', job_id=job_id, job=job)


@app.route('/download/<job_id>/<file_type>')
def download_file(job_id, file_type):
    """Download result files"""
    if job_id not in processing_jobs:
        flash('Job not found', 'error')
        return redirect(url_for('index'))

    job = processing_jobs[job_id]

    if job['status'] != 'completed' or job['results'] is None:
        flash('Results not ready', 'error')
        return redirect(url_for('index'))

    results = job['results']

    if file_type == 'video':
        file_path = results.get('video')
        download_name = f"annotated_{job['filename']}"
    elif file_type == 'roles':
        file_path = results.get('roles')
        download_name = f"roles_{job['filename']}.txt"
    elif file_type == 'relations':
        file_path = results.get('relations')
        download_name = f"relations_{job['filename']}.txt"
    else:
        flash('Invalid file type', 'error')
        return redirect(url_for('results', job_id=job_id))

    if file_path and os.path.exists(file_path):
        return send_file(
            file_path,
            as_attachment=True,
            download_name=download_name
        )
    else:
        flash('File not found', 'error')
        return redirect(url_for('results', job_id=job_id))


@app.route('/preview/<job_id>')
def preview_video(job_id):
    """Video preview is disabled; use download endpoint instead."""
    return "Video preview is disabled. Please download the video from results.", 404


@app.route('/health')
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'weights_loaded': WEIGHTS_PATH.exists(),
        'active_jobs': len([j for j in processing_jobs.values() if j['status'] == 'processing'])
    })


@app.errorhandler(413)
def too_large(e):
    """Handle file too large error"""
    flash('File is too large. Maximum size is 500MB.', 'error')
    return redirect(url_for('index'))


@app.errorhandler(500)
def internal_error(e):
    """Handle internal server error"""
    logger.error(f"Internal error: {str(e)}")
    flash('An internal error occurred. Please try again.', 'error')
    return redirect(url_for('index'))


# Cleanup old jobs periodically (optional)
def cleanup_old_jobs(max_age_hours=24):
    """Remove jobs older than max_age_hours"""
    from datetime import datetime, timedelta

    cutoff = datetime.now() - timedelta(hours=max_age_hours)

    jobs_to_remove = []
    for job_id, job in processing_jobs.items():
        created = datetime.fromisoformat(job['created_at'])
        if created < cutoff:
            jobs_to_remove.append(job_id)

    for job_id in jobs_to_remove:
        # Clean up output files
        job = processing_jobs[job_id]
        if job.get('results'):
            for file_path in job['results'].values():
                try:
                    if os.path.exists(file_path):
                        os.remove(file_path)
                except:
                    pass

        del processing_jobs[job_id]
        logger.info(f"Cleaned up old job: {job_id}")


if __name__ == '__main__':
    print("=" * 50)
    print("Criminal Activity Detection - Web Interface")
    print("=" * 50)
    print(f"\nUpload folder: {UPLOAD_FOLDER}")
    print(f"Output folder: {OUTPUT_FOLDER}")
    print(f"Weights path: {WEIGHTS_PATH}")
    print(f"Weights exists: {WEIGHTS_PATH.exists()}")
    print("\nStarting server...")
    print("Open http://localhost:5000 in your browser\n")

    app.run(
        host='0.0.0.0',
        port=5000,
        debug=False,
        threaded=True
    )
