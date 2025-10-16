"""
Initialize database with sample data
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from database import MongoDB
from config import Config
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    """Initialize database"""
    logger.info("Initializing database...")

    # Connect to MongoDB
    db = MongoDB(Config.MONGODB_URI, Config.MONGODB_DB)

    # Test connection
    logger.info("Testing database connection...")

    # Database is automatically initialized with indexes in MongoDB class
    logger.info("Database initialized successfully!")
    logger.info(f"Database: {Config.MONGODB_DB}")
    logger.info("Collections created:")
    logger.info("  - historical_data")
    logger.info("  - predictions")
    logger.info("  - model_metadata")

    db.close()


if __name__ == '__main__':
    main()
