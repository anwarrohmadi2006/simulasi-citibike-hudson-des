@echo off
cd /d "%~dp0"
echo Membuka Hudson Mobility Lab (Simulator DES Citi Bike) di http://localhost:8080 ...
start "" http://localhost:8080
python -m http.server 8080
