import json

with open("run_analysis_out.txt", "rb") as f:
    text = f.read().decode('utf-16le', errors='ignore')
    
with open("sys_out.txt", "w", encoding="utf-8") as f:
    f.write(text)
