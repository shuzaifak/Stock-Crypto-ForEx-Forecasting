/**
 * Instrument Selector Component
 * Allows users to select financial instruments and forecast horizons
 */
import React from 'react';
import {
  Box,
  FormControl,
  InputLabel,
  Select,
  MenuItem,
  Chip,
  Typography,
  Paper,
} from '@mui/material';

const InstrumentSelector = ({
  instruments,
  selectedSymbol,
  selectedHorizon,
  onSymbolChange,
  onHorizonChange,
}) => {
  const horizons = ['1hr', '3hrs', '24hrs', '72hrs'];

  const getCategoryLabel = (category) => {
    const labels = {
      stocks: '📈 Stocks',
      crypto: '₿ Cryptocurrency',
      forex: '💱 Foreign Exchange',
    };
    return labels[category] || category;
  };

  return (
    <Paper elevation={2} sx={{ p: 3, mb: 3 }}>
      <Typography variant="h6" gutterBottom>
        Select Instrument and Forecast Horizon
      </Typography>

      <Box sx={{ display: 'flex', gap: 2, flexWrap: 'wrap', mt: 2 }}>
        {/* Instrument Selector */}
        <FormControl sx={{ minWidth: 300 }}>
          <InputLabel>Financial Instrument</InputLabel>
          <Select
            value={selectedSymbol}
            onChange={(e) => onSymbolChange(e.target.value)}
            label="Financial Instrument"
          >
            {instruments &&
              Object.entries(instruments).map(([category, symbols]) => [
                <MenuItem key={category} disabled>
                  <Typography variant="subtitle2" color="primary">
                    {getCategoryLabel(category)}
                  </Typography>
                </MenuItem>,
                ...symbols.map((symbol) => (
                  <MenuItem key={symbol} value={symbol}>
                    {symbol}
                  </MenuItem>
                )),
              ])}
          </Select>
        </FormControl>

        {/* Horizon Selector */}
        <FormControl sx={{ minWidth: 200 }}>
          <InputLabel>Forecast Horizon</InputLabel>
          <Select
            value={selectedHorizon}
            onChange={(e) => onHorizonChange(e.target.value)}
            label="Forecast Horizon"
          >
            {horizons.map((horizon) => (
              <MenuItem key={horizon} value={horizon}>
                {horizon}
              </MenuItem>
            ))}
          </Select>
        </FormControl>
      </Box>

      {/* Display selected values */}
      <Box sx={{ mt: 2, display: 'flex', gap: 1 }}>
        {selectedSymbol && (
          <Chip
            label={`Symbol: ${selectedSymbol}`}
            color="primary"
            variant="outlined"
          />
        )}
        {selectedHorizon && (
          <Chip
            label={`Horizon: ${selectedHorizon}`}
            color="secondary"
            variant="outlined"
          />
        )}
      </Box>
    </Paper>
  );
};

export default InstrumentSelector;
