# run.py
"""
Main entry point for Criminal Activity Detection
"""

import argparse
import os
import sys

def run_flask_app():
    """Run the Flask web application"""
    from app.app import app

    print("=" * 50)
    print("Criminal Activity Detection - Web Interface")
    print("=" * 50)
    print("\nStarting Flask server...")
    print("Open http://localhost:5001 in your browser\n")

    app.run(
        host='0.0.0.0',
        port=5001,
        debug=False,
        threaded=True
    )


def run_cli(video_path: str, output_dir: str = 'outputs'):
    """Run processing from command line"""
    from src.pipeline import ProcessingPipeline

    if not os.path.exists(video_path):
        print(f"Error: Video not found: {video_path}")
        sys.exit(1)

    print("=" * 50)
    print("Criminal Activity Detection - CLI Mode")
    print("=" * 50)

    pipeline = ProcessingPipeline(
        model_path='weights/best.pt',
        confidence_threshold=0.25
    )

    results = pipeline.process_video(video_path, output_dir)

    print("\n" + "=" * 50)
    print("Processing Complete!")
    print("=" * 50)
    print("\nOutput files:")
    for key, path in results.items():
        print(f"  {key}: {path}")


def main():
    parser = argparse.ArgumentParser(
        description='Criminal Activity Detection System'
    )

    parser.add_argument(
        '--mode',
        choices=['web', 'cli'],
        default='web',
        help='Run mode: web (Flask app) or cli (command line)'
    )

    parser.add_argument(
        '--video',
        type=str,
        help='Video path for CLI mode'
    )

    parser.add_argument(
        '--output',
        type=str,
        default='outputs',
        help='Output directory (default: outputs)'
    )

    args = parser.parse_args()

    if args.mode == 'cli':
        if not args.video:
            print("Error: --video required for CLI mode")
            sys.exit(1)
        run_cli(args.video, args.output)
    else:
        run_flask_app()


if __name__ == "__main__":
    main()
