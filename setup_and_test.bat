@echo off
echo ============================================
echo Financial Forecasting App - Setup and Test
echo ============================================
echo.

echo Step 1: Installing Python dependencies...
cd backend
pip install pymongo dnspython python-dotenv
if %errorlevel% neq 0 (
    echo ERROR: Failed to install dependencies
    pause
    exit /b 1
)

echo.
echo Step 2: Testing MongoDB Atlas connection...
python scripts\init_db.py
if %errorlevel% neq 0 (
    echo ERROR: MongoDB connection failed
    pause
    exit /b 1
)

echo.
echo ============================================
echo SUCCESS! MongoDB Atlas connected
echo ============================================
echo.
echo Next steps:
echo 1. Install all dependencies: pip install -r requirements.txt
echo 2. Collect data: python scripts\collect_data.py
echo 3. Start backend: python app.py
echo.
echo In another terminal:
echo 4. cd frontend
echo 5. npm install
echo 6. npm start
echo.
pause
