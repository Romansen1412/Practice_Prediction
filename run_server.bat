@echo off
cd /d %~dp0
echo Starting Flask server on port 5000...
echo Open http://localhost:5000 in your browser
echo Press Ctrl+C to stop
python app.py
