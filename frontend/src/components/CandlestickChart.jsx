/**
 * Candlestick Chart Component
 * Displays historical OHLC data and forecasts
 */
import React from 'react';
import Plot from 'react-plotly.js';
import { Box, CircularProgress, Typography } from '@mui/material';

const CandlestickChart = ({ historicalData, forecastData, loading, symbol }) => {
  if (loading) {
    return (
      <Box display="flex" justifyContent="center" alignItems="center" height={500}>
        <CircularProgress />
      </Box>
    );
  }

  if (!historicalData || historicalData.length === 0) {
    return (
      <Box display="flex" justifyContent="center" alignItems="center" height={500}>
        <Typography>No data available</Typography>
      </Box>
    );
  }

  // Prepare historical data for candlestick
  const historicalTrace = {
    x: historicalData.map((d) => d.timestamp),
    open: historicalData.map((d) => d.open),
    high: historicalData.map((d) => d.high),
    low: historicalData.map((d) => d.low),
    close: historicalData.map((d) => d.close),
    type: 'candlestick',
    name: 'Historical',
    increasing: { line: { color: '#26a69a' } },
    decreasing: { line: { color: '#ef5350' } },
  };

  const traces = [historicalTrace];

  // Add forecast data if available
  if (forecastData && forecastData.length > 0) {
    const forecastTrace = {
      x: forecastData.map((d) => d.timestamp),
      y: forecastData.map((d) => d.predicted_close),
      type: 'scatter',
      mode: 'lines+markers',
      name: 'Forecast',
      line: { color: '#2196f3', width: 2, dash: 'dash' },
      marker: { size: 6 },
    };
    traces.push(forecastTrace);

    // Add confidence intervals if available
    if (forecastData[0].confidence_lower && forecastData[0].confidence_upper) {
      const confidenceTrace = {
        x: [...forecastData.map((d) => d.timestamp), ...forecastData.map((d) => d.timestamp).reverse()],
        y: [
          ...forecastData.map((d) => d.confidence_upper),
          ...forecastData.map((d) => d.confidence_lower).reverse(),
        ],
        fill: 'toself',
        fillcolor: 'rgba(33, 150, 243, 0.2)',
        line: { color: 'transparent' },
        name: '95% Confidence',
        showlegend: true,
        type: 'scatter',
      };
      traces.splice(1, 0, confidenceTrace);
    }
  }

  const layout = {
    title: `${symbol} - Price Forecast`,
    xaxis: {
      title: 'Date',
      rangeslider: { visible: false },
      type: 'date',
    },
    yaxis: {
      title: 'Price (USD)',
      side: 'right',
    },
    legend: {
      orientation: 'h',
      y: -0.2,
    },
    height: 500,
    margin: { l: 50, r: 50, t: 50, b: 100 },
  };

  const config = {
    responsive: true,
    displayModeBar: true,
    displaylogo: false,
    modeBarButtonsToRemove: ['lasso2d', 'select2d'],
  };

  return (
    <Box sx={{ width: '100%', bgcolor: 'background.paper', p: 2, borderRadius: 1 }}>
      <Plot data={traces} layout={layout} config={config} style={{ width: '100%' }} />
    </Box>
  );
};

export default CandlestickChart;
