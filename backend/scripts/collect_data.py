"""
Collect initial historical data for all instruments
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from database import MongoDB
from services import DataService
from config import Config
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def main():
    """Collect data for all instruments"""
    logger.info("Starting data collection...")

    # Connect to database
    db = MongoDB(Config.MONGODB_URI, Config.MONGODB_DB)
    data_service = DataService(db)

    # Get all instruments
    all_symbols = []
    for category, symbols in Config.INSTRUMENTS.items():
        all_symbols.extend(symbols)

    logger.info(f"Collecting data for {len(all_symbols)} instruments")

    # Collect data
    for symbol in all_symbols:
        try:
            logger.info(f"Collecting data for {symbol}...")

            # Collect 90 days of hourly data
            df = data_service.collect_data(symbol, period='90d', interval='1h')

            if not df.empty:
                # Save to database
                count = data_service.save_to_db(symbol, df, interval='1h')
                logger.info(f"Saved {count} records for {symbol}")
            else:
                logger.warning(f"No data collected for {symbol}")

        except Exception as e:
            logger.error(f"Error collecting data for {symbol}: {e}")
            continue

    logger.info("Data collection completed!")
    db.close()


if __name__ == '__main__':
    main()
