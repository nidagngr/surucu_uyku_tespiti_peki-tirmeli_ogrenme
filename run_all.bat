@echo off
cd /d %~dp0
python -m pip install -r requirements.txt
python rl_train.py
echo.
echo RL egitimi tamamlandi.
echo CNN arayuzu icin: python goz_test_arayuz_mobilenet.py
echo RL degerlendirmesi icin: python rl_test.py
