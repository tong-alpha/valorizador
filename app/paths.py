import os, sys
if getattr(sys, "frozen", False): ROOT = sys._MEIPASS          # dentro do executável
else: ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(ROOT, "data")
WEB = os.path.join(ROOT, "web")
