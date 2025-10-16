"""
MongoDB database connection and operations
"""
from pymongo import MongoClient, ASCENDING, DESCENDING
from datetime import datetime, timedelta
from typing import List, Dict, Optional
import logging

logger = logging.getLogger(__name__)


class MongoDB:
    """MongoDB database handler"""

    def __init__(self, uri: str, db_name: str):
        """
        Initialize MongoDB connection

        Args:
            uri: MongoDB connection URI
            db_name: Database name
        """
        self.client = MongoClient(uri)
        self.db = self.client[db_name]
        self._create_indexes()

    def _create_indexes(self):
        """Create indexes for better query performance"""
        # Historical data indexes
        self.db.historical_data.create_index([
            ('symbol', ASCENDING),
            ('timestamp', DESCENDING)
        ])
        self.db.historical_data.create_index([
            ('symbol', ASCENDING),
            ('interval', ASCENDING),
            ('timestamp', DESCENDING)
        ])

        # Predictions indexes
        self.db.predictions.create_index([
            ('symbol', ASCENDING),
            ('model', ASCENDING),
            ('forecast_horizon', ASCENDING),
            ('prediction_time', DESCENDING)
        ])

        # Model metadata indexes
        self.db.model_metadata.create_index([
            ('model_name', ASCENDING),
            ('symbol', ASCENDING),
            ('training_date', DESCENDING)
        ])

    # Historical Data Operations
    def insert_historical_data(self, data: List[Dict]) -> int:
        """
        Insert historical price data

        Args:
            data: List of price records

        Returns:
            Number of inserted records
        """
        if not data:
            return 0

        try:
            result = self.db.historical_data.insert_many(data, ordered=False)
            return len(result.inserted_ids)
        except Exception as e:
            logger.error(f"Error inserting historical data: {e}")
            return 0

    def get_historical_data(
        self,
        symbol: str,
        start_date: datetime,
        end_date: datetime,
        interval: str = '1h'
    ) -> List[Dict]:
        """
        Retrieve historical data for a symbol

        Args:
            symbol: Trading symbol
            start_date: Start datetime
            end_date: End datetime
            interval: Time interval (1h, 1d, etc.)

        Returns:
            List of historical records
        """
        query = {
            'symbol': symbol,
            'interval': interval,
            'timestamp': {
                '$gte': start_date,
                '$lte': end_date
            }
        }

        cursor = self.db.historical_data.find(query).sort('timestamp', ASCENDING)
        return list(cursor)

    def get_latest_timestamp(self, symbol: str, interval: str = '1h') -> Optional[datetime]:
        """
        Get the latest timestamp for a symbol

        Args:
            symbol: Trading symbol
            interval: Time interval

        Returns:
            Latest timestamp or None
        """
        result = self.db.historical_data.find_one(
            {'symbol': symbol, 'interval': interval},
            sort=[('timestamp', DESCENDING)]
        )
        return result['timestamp'] if result else None

    def delete_old_data(self, days: int = 365):
        """
        Delete data older than specified days

        Args:
            days: Number of days to retain
        """
        cutoff_date = datetime.now() - timedelta(days=days)
        result = self.db.historical_data.delete_many({
            'timestamp': {'$lt': cutoff_date}
        })
        logger.info(f"Deleted {result.deleted_count} old records")

    # Prediction Operations
    def insert_prediction(self, prediction: Dict) -> str:
        """
        Insert a prediction record

        Args:
            prediction: Prediction data

        Returns:
            Inserted record ID
        """
        result = self.db.predictions.insert_one(prediction)
        return str(result.inserted_id)

    def get_latest_prediction(
        self,
        symbol: str,
        model: str,
        forecast_horizon: str
    ) -> Optional[Dict]:
        """
        Get the latest prediction for given parameters

        Args:
            symbol: Trading symbol
            model: Model name
            forecast_horizon: Forecast horizon (e.g., '24h')

        Returns:
            Latest prediction record or None
        """
        query = {
            'symbol': symbol,
            'model': model,
            'forecast_horizon': forecast_horizon
        }

        result = self.db.predictions.find_one(
            query,
            sort=[('prediction_time', DESCENDING)]
        )
        return result

    def get_predictions_by_symbol(
        self,
        symbol: str,
        limit: int = 10
    ) -> List[Dict]:
        """
        Get recent predictions for a symbol

        Args:
            symbol: Trading symbol
            limit: Maximum number of records

        Returns:
            List of prediction records
        """
        cursor = self.db.predictions.find(
            {'symbol': symbol}
        ).sort('prediction_time', DESCENDING).limit(limit)

        return list(cursor)

    # Model Metadata Operations
    def insert_model_metadata(self, metadata: Dict) -> str:
        """
        Insert model metadata

        Args:
            metadata: Model metadata

        Returns:
            Inserted record ID
        """
        result = self.db.model_metadata.insert_one(metadata)
        return str(result.inserted_id)

    def get_model_metadata(
        self,
        model_name: str,
        symbol: str
    ) -> Optional[Dict]:
        """
        Get latest model metadata

        Args:
            model_name: Name of the model
            symbol: Trading symbol

        Returns:
            Model metadata or None
        """
        query = {
            'model_name': model_name,
            'symbol': symbol
        }

        result = self.db.model_metadata.find_one(
            query,
            sort=[('training_date', DESCENDING)]
        )
        return result

    def get_all_model_performance(self, symbol: str) -> List[Dict]:
        """
        Get performance metrics for all models

        Args:
            symbol: Trading symbol

        Returns:
            List of model performance records
        """
        pipeline = [
            {'$match': {'symbol': symbol}},
            {'$sort': {'training_date': -1}},
            {'$group': {
                '_id': '$model_name',
                'latest': {'$first': '$$ROOT'}
            }},
            {'$replaceRoot': {'newRoot': '$latest'}}
        ]

        return list(self.db.model_metadata.aggregate(pipeline))

    def close(self):
        """Close database connection"""
        self.client.close()
