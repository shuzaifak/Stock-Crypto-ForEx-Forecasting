/**
 * API service for communicating with backend
 */
import axios from 'axios';

const API_BASE_URL = process.env.REACT_APP_API_URL || 'http://localhost:5000';

const api = axios.create({
  baseURL: `${API_BASE_URL}/api`,
  headers: {
    'Content-Type': 'application/json',
  },
});

export const apiService = {
  // Get available instruments
  getInstruments: async () => {
    const response = await api.get('/instruments');
    return response.data;
  },

  // Get historical data
  getHistoricalData: async (symbol, days = 30, interval = '1h') => {
    const response = await api.get(`/historical/${symbol}`, {
      params: { days, interval },
    });
    return response.data;
  },

  // Generate forecast
  generateForecast: async (symbol, horizon, model = 'ensemble') => {
    const response = await api.post('/forecast', {
      symbol,
      horizon,
      model,
    });
    return response.data;
  },

  // Get model performance
  getModelPerformance: async (symbol) => {
    const response = await api.get('/models', {
      params: { symbol },
    });
    return response.data;
  },

  // Train models
  trainModels: async (symbol) => {
    const response = await api.post('/train', { symbol });
    return response.data;
  },

  // Update data
  updateData: async (symbols, interval = '1h') => {
    const response = await api.post('/update-data', {
      symbols,
      interval,
    });
    return response.data;
  },

  // Health check
  healthCheck: async () => {
    const response = await api.get('/health');
    return response.data;
  },
};

export default apiService;
