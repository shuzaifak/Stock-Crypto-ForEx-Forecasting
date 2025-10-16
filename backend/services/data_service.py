"""
Data collection and curation service
"""
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import List, Dict, Tuple
import logging
from ta import add_all_ta_features
from ta.utils import dropna

logger = logging.getLogger(__name__)


class DataService:
    """Service for collecting and curating financial data"""

    def __init__(self, db):
        """
        Initialize data service

        Args:
            db: MongoDB database instance
        """
        self.db = db

    def collect_data(
        self,
        symbol: str,
        period: str = '90d',
        interval: str = '1h'
    ) -> pd.DataFrame:
        """
        Collect data from Yahoo Finance

        Args:
            symbol: Trading symbol
            period: Data period (e.g., '90d', '1y')
            interval: Data interval (e.g., '1h', '1d')

        Returns:
            DataFrame with OHLCV data
        """
        try:
            logger.info(f"Collecting data for {symbol} - period: {period}, interval: {interval}")
            ticker = yf.Ticker(symbol)
            df = ticker.history(period=period, interval=interval)

            if df.empty:
                logger.warning(f"No data collected for {symbol}")
                return pd.DataFrame()

            # Reset index to get timestamp as column
            df.reset_index(inplace=True)

            # Rename columns to lowercase
            df.columns = [col.lower() for col in df.columns]

            # Handle different timestamp column names
            if 'datetime' in df.columns:
                df.rename(columns={'datetime': 'timestamp'}, inplace=True)
            elif 'date' in df.columns:
                df.rename(columns={'date': 'timestamp'}, inplace=True)

            logger.info(f"Collected {len(df)} records for {symbol}")
            return df

        except Exception as e:
            logger.error(f"Error collecting data for {symbol}: {e}")
            return pd.DataFrame()

    def curate_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Curate and clean data, add technical indicators

        Args:
            df: Raw DataFrame

        Returns:
            Curated DataFrame with features
        """
        if df.empty:
            return df

        try:
            # Remove rows with missing values
            df = dropna(df)

            # Add technical indicators
            df = add_all_ta_features(
                df,
                open="open",
                high="high",
                low="low",
                close="close",
                volume="volume",
                fillna=True
            )

            # Add additional features
            df['returns'] = df['close'].pct_change()
            df['log_returns'] = np.log(df['close'] / df['close'].shift(1))

            # Time-based features
            if 'timestamp' in df.columns:
                df['hour'] = df['timestamp'].dt.hour
                df['day_of_week'] = df['timestamp'].dt.dayofweek
                df['month'] = df['timestamp'].dt.month

            # Remove NaN values created by feature engineering
            df.fillna(method='bfill', inplace=True)
            df.fillna(method='ffill', inplace=True)

            logger.info(f"Curated data with {len(df.columns)} features")
            return df

        except Exception as e:
            logger.error(f"Error curating data: {e}")
            return df

    def save_to_db(self, symbol: str, df: pd.DataFrame, interval: str = '1h') -> int:
        """
        Save data to database

        Args:
            symbol: Trading symbol
            df: DataFrame to save
            interval: Time interval

        Returns:
            Number of records saved
        """
        if df.empty:
            return 0

        try:
            # Convert DataFrame to list of dicts
            records = []
            for _, row in df.iterrows():
                record = {
                    'symbol': symbol,
                    'timestamp': row['timestamp'],
                    'open': float(row['open']),
                    'high': float(row['high']),
                    'low': float(row['low']),
                    'close': float(row['close']),
                    'volume': int(row['volume']),
                    'interval': interval
                }
                records.append(record)

            # Insert into database
            count = self.db.insert_historical_data(records)
            logger.info(f"Saved {count} records for {symbol}")
            return count

        except Exception as e:
            logger.error(f"Error saving data to DB: {e}")
            return 0

    def get_training_data(
        self,
        symbol: str,
        days: int = 90,
        interval: str = '1h'
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Get training data from database

        Args:
            symbol: Trading symbol
            days: Number of days of historical data
            interval: Time interval

        Returns:
            Tuple of (full_dataframe, curated_dataframe)
        """
        try:
            end_date = datetime.now()
            start_date = end_date - timedelta(days=days)

            # Get data from database
            records = self.db.get_historical_data(symbol, start_date, end_date, interval)

            if not records:
                logger.warning(f"No data found in DB for {symbol}")
                # Collect fresh data
                df = self.collect_data(symbol, period=f'{days}d', interval=interval)
                if not df.empty:
                    self.save_to_db(symbol, df, interval)
                    curated_df = self.curate_data(df.copy())
                    return df, curated_df
                return pd.DataFrame(), pd.DataFrame()

            # Convert to DataFrame
            df = pd.DataFrame(records)
            df.drop('_id', axis=1, errors='ignore', inplace=True)

            # Curate data
            curated_df = self.curate_data(df.copy())

            logger.info(f"Retrieved {len(df)} records for training")
            return df, curated_df

        except Exception as e:
            logger.error(f"Error getting training data: {e}")
            return pd.DataFrame(), pd.DataFrame()

    def update_data(self, symbols: List[str], interval: str = '1h'):
        """
        Update data for multiple symbols

        Args:
            symbols: List of trading symbols
            interval: Time interval
        """
        for symbol in symbols:
            try:
                # Get last timestamp from DB
                last_timestamp = self.db.get_latest_timestamp(symbol, interval)

                if last_timestamp:
                    # Calculate days since last update
                    days_diff = (datetime.now() - last_timestamp).days + 1
                    period = f'{max(days_diff, 1)}d'
                else:
                    period = '90d'

                # Collect new data
                df = self.collect_data(symbol, period=period, interval=interval)

                if not df.empty:
                    # Filter out data we already have
                    if last_timestamp:
                        df = df[df['timestamp'] > last_timestamp]

                    if not df.empty:
                        self.save_to_db(symbol, df, interval)
                        logger.info(f"Updated {len(df)} records for {symbol}")

            except Exception as e:
                logger.error(f"Error updating data for {symbol}: {e}")

    def prepare_sequences(
        self,
        data: np.ndarray,
        sequence_length: int,
        target_col_idx: int = 0
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare sequences for time series forecasting

        Args:
            data: Input data array
            sequence_length: Length of input sequences
            target_col_idx: Index of target column

        Returns:
            Tuple of (X, y) arrays
        """
        X, y = [], []

        for i in range(len(data) - sequence_length):
            X.append(data[i:i + sequence_length])
            y.append(data[i + sequence_length, target_col_idx])

        return np.array(X), np.array(y)

    def normalize_data(
        self,
        data: pd.DataFrame,
        fit: bool = True,
        scaler=None
    ) -> Tuple[np.ndarray, object]:
        """
        Normalize data using StandardScaler

        Args:
            data: Input DataFrame
            fit: Whether to fit the scaler
            scaler: Existing scaler (if fit=False)

        Returns:
            Tuple of (normalized_data, scaler)
        """
        from sklearn.preprocessing import StandardScaler

        if fit:
            scaler = StandardScaler()
            normalized = scaler.fit_transform(data)
        else:
            if scaler is None:
                raise ValueError("Scaler must be provided when fit=False")
            normalized = scaler.transform(data)

        return normalized, scaler
