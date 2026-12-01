import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "app"))
if getattr(sys,"frozen",False): sys.path.insert(0, sys._MEIPASS)
import server
if __name__=="__main__": server.run()
