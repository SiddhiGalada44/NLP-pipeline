"""
app.py — Flask application factory.
"""

import os

from dotenv import load_dotenv
from flask import Flask
from flask_cors import CORS
from sqlalchemy import create_engine

load_dotenv()


def create_app() -> Flask:
    app = Flask(__name__)
    CORS(app)

    # Build DB engine and attach to app
    db_url = (
        f"postgresql+psycopg2://"
        f"{os.environ['POSTGRES_USER']}:{os.environ['POSTGRES_PASSWORD']}"
        f"@{os.environ['POSTGRES_HOST']}:{os.environ.get('POSTGRES_PORT', 5432)}"
        f"/{os.environ['POSTGRES_DB']}"
    )
    app.config["ENGINE"] = create_engine(db_url, pool_pre_ping=True)

    from routes import bp
    app.register_blueprint(bp)

    return app


if __name__ == "__main__":
    app = create_app()
    app.run(host="0.0.0.0", port=5000, debug=False)
