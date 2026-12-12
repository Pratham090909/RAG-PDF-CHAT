"""Entry point for a production WSGI server, configured from the environment:

    gunicorn --workers 1 --threads 16 --worker-class gthread rag_pdf.web.wsgi:app

Run ONE worker process: conversations, document indexes and rate limits live in that
process's memory, and the models are loaded once per process. Threads give concurrency.
"""

from ..config import Config
from ..logging_utils import setup_logging
from .app import create_app
from .settings import WebSettings

config = Config()
setup_logging(config.log_level, config.log_format)
app = create_app(config, WebSettings())
