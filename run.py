"""
run.py
------
Local development entry point.

    python run.py

Opens the app at http://127.0.0.1:5000
"""

from src.server import create_app

app = create_app()

if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=5000)
