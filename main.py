import sys, os, traceback, datetime

def _logfile():
    d = os.path.join(os.path.expanduser("~"), "Documents", "Valorizador")
    try: os.makedirs(d, exist_ok=True)
    except Exception: d = os.path.expanduser("~")
    return os.path.join(d, "log_valorizador.txt")

def _log(txt):
    try:
        with open(_logfile(), "a", encoding="utf-8") as f:
            f.write(f"[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] {txt}\n")
    except Exception:
        pass

def main():
    for s in (sys.stdout, sys.stderr):
        try: s.reconfigure(encoding="utf-8", errors="replace")
        except Exception: pass
    print("Iniciando o Valorizador... (pode levar uns 20 segundos na primeira vez)", flush=True)
    _log("inicio; frozen=%s; exe=%s" % (getattr(sys, "frozen", False), sys.executable))
    if getattr(sys, "frozen", False): sys.path.insert(0, sys._MEIPASS)
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "app"))
    import server
    server.run()

if __name__ == "__main__":
    try:
        main()
    except BaseException:
        tb = traceback.format_exc()
        print(tb)
        _log(tb)
        print("\nOcorreu um erro. Uma copia foi salva em:\n" + _logfile())
        try: input("\nPressione Enter para fechar...")
        except Exception: pass
