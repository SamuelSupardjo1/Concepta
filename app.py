"""
Launcher root untuk aplikasi Streamlit CONCEPTA.
Memungkinkan eksekusi:
    streamlit run app.py
atau
    streamlit run src/app.py
"""
import os
import sys

# Jalankan modul src/app.py
src_app_path = os.path.join(os.path.dirname(__file__), "src", "app.py")
with open(src_app_path, "r", encoding="utf-8") as f:
    code = f.read()

exec(compile(code, src_app_path, "exec"))
