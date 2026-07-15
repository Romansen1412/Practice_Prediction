import subprocess
import time

proc = subprocess.Popen(['python', 'C:\\Projects\\app.py'], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

time.sleep(3)
print("Server should be running. Check http://localhost:5000")
print("Press Ctrl+C to stop")

proc.wait()
