/**
 * Main Application Component
 */
import React, { useState, useEffect } from 'react';
import {
  Container,
  Box,
  Typography,
  Button,
  Alert,
  CircularProgress,
  Grid,
  Card,
  CardContent,
} from '@mui/material';
import { createTheme, ThemeProvider } from '@mui/material/styles';
import CssBaseline from '@mui/material/CssBaseline';
import TrendingUpIcon from '@mui/icons-material/TrendingUp';
import RefreshIcon from '@mui/icons-material/Refresh';

import CandlestickChart from './components/CandlestickChart';
import InstrumentSelector from './components/InstrumentSelector';
import apiService from './services/api';

const theme = createTheme({
  palette: {
    mode: 'light',
    primary: {
      main: '#1976d2',
    },
    secondary: {
      main: '#dc004e',
    },
  },
});

function App() {
  const [instruments, setInstruments] = useState(null);
  const [selectedSymbol, setSelectedSymbol] = useState('BTC-USD');
  const [selectedHorizon, setSelectedHorizon] = useState('24hrs');
  const [historicalData, setHistoricalData] = useState([]);
  const [forecastData, setForecastData] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [modelPerformance, setModelPerformance] = useState(null);

  // Load instruments on mount
  useEffect(() => {
    loadInstruments();
  }, []);

  // Load data when symbol changes
  useEffect(() => {
    if (selectedSymbol) {
      loadHistoricalData();
      loadModelPerformance();
    }
  }, [selectedSymbol]);

  const loadInstruments = async () => {
    try {
      const data = await apiService.getInstruments();
      setInstruments(data.instruments);
    } catch (err) {
      setError('Failed to load instruments: ' + err.message);
    }
  };

  const loadHistoricalData = async () => {
    try {
      setLoading(true);
      setError(null);

      const data = await apiService.getHistoricalData(selectedSymbol, 30, '1h');

      if (data.success) {
        setHistoricalData(data.data);
      } else {
        setError('Failed to load historical data');
      }
    } catch (err) {
      setError('Error loading data: ' + err.message);
    } finally {
      setLoading(false);
    }
  };

  const loadModelPerformance = async () => {
    try {
      const data = await apiService.getModelPerformance(selectedSymbol);
      if (data.success) {
        setModelPerformance(data.models);
      }
    } catch (err) {
      console.error('Failed to load model performance:', err);
    }
  };

  const handleGenerateForecast = async () => {
    try {
      setLoading(true);
      setError(null);

      const data = await apiService.generateForecast(
        selectedSymbol,
        selectedHorizon,
        'ensemble'
      );

      if (data.success && data.forecast.predictions) {
        setForecastData(data.forecast.predictions);
      } else {
        setError('No forecast data available. Please train models first.');
      }
    } catch (err) {
      setError('Error generating forecast: ' + err.message);
    } finally {
      setLoading(false);
    }
  };

  const handleRefresh = () => {
    loadHistoricalData();
    setForecastData([]);
  };

  return (
    <ThemeProvider theme={theme}>
      <CssBaseline />
      <Box sx={{ bgcolor: 'background.default', minHeight: '100vh', py: 4 }}>
        <Container maxWidth="xl">
          {/* Header */}
          <Box sx={{ mb: 4, textAlign: 'center' }}>
            <Typography variant="h3" component="h1" gutterBottom>
              <TrendingUpIcon sx={{ fontSize: 40, mr: 1, verticalAlign: 'middle' }} />
              Financial Forecasting Application
            </Typography>
            <Typography variant="subtitle1" color="text.secondary">
              AI-Powered Stock, Crypto, and Forex Predictions
            </Typography>
          </Box>

          {/* Error Alert */}
          {error && (
            <Alert severity="error" sx={{ mb: 3 }} onClose={() => setError(null)}>
              {error}
            </Alert>
          )}

          {/* Instrument Selector */}
          <InstrumentSelector
            instruments={instruments}
            selectedSymbol={selectedSymbol}
            selectedHorizon={selectedHorizon}
            onSymbolChange={setSelectedSymbol}
            onHorizonChange={setSelectedHorizon}
          />

          {/* Action Buttons */}
          <Box sx={{ mb: 3, display: 'flex', gap: 2 }}>
            <Button
              variant="contained"
              color="primary"
              size="large"
              onClick={handleGenerateForecast}
              disabled={loading || !selectedSymbol}
            >
              {loading ? <CircularProgress size={24} /> : 'Generate Forecast'}
            </Button>
            <Button
              variant="outlined"
              color="secondary"
              size="large"
              onClick={handleRefresh}
              disabled={loading}
              startIcon={<RefreshIcon />}
            >
              Refresh Data
            </Button>
          </Box>

          {/* Chart */}
          <CandlestickChart
            historicalData={historicalData}
            forecastData={forecastData}
            loading={loading}
            symbol={selectedSymbol}
          />

          {/* Model Performance */}
          {modelPerformance && modelPerformance.length > 0 && (
            <Box sx={{ mt: 4 }}>
              <Typography variant="h5" gutterBottom>
                Model Performance Metrics
              </Typography>
              <Grid container spacing={2}>
                {modelPerformance.map((model) => (
                  <Grid item xs={12} sm={6} md={4} key={model.model_name}>
                    <Card>
<CardContent>
                        <Typography variant="h6" color="primary">
                          {model.model_name.toUpperCase()}
                        </Typography>
                        {model.performance.weights ? (
                          <>
                            <Typography variant="body2" sx={{ mb: 1, fontWeight: 'bold' }}>
                              Ensemble Weights:
                            </Typography>
                            {Object.entries(model.performance.weights).map(([name, weight]) => (
                              <Typography key={name} variant="caption" display="block">
                                {name}: {(weight * 100).toFixed(1)}%
                              </Typography>
                            ))}
                          </>
                        ) : (
                          <>
                            <Typography variant="body2">
                              RMSE: {model.performance.rmse?.toFixed(4) || 'N/A'}
                            </Typography>
                            <Typography variant="body2">
                              MAE: {model.performance.mae?.toFixed(4) || 'N/A'}
                            </Typography>
                            <Typography variant="body2">
                              MAPE: {model.performance.mape?.toFixed(2) || 'N/A'}%
                            </Typography>
                          </>
                        )}
                        <Typography variant="caption" color="text.secondary" sx={{ mt: 1, display: 'block' }}>
                          Updated: {new Date(model.training_date).toLocaleDateString()}
                        </Typography>
                      </CardContent>
                    </Card>
                  </Grid>
                ))}
              </Grid>
            </Box>
          )}

          {/* Footer */}
          <Box sx={{ mt: 6, textAlign: 'center', color: 'text.secondary' }}>
            <Typography variant="body2">
              NLP Assignment 02 - Student ID: i222699
            </Typography>
            <Typography variant="caption">
              Hybrid Forecasting System: ARIMA + Moving Averages + VAR + LSTM + GRU + Transformer
            </Typography>
          </Box>
        </Container>
      </Box>
    </ThemeProvider>
  );
}

export default App;
