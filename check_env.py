import sys
import pkg_resources

required = {'gevent', 'eventlet', 'python-socketio', 'flask-socketio', 'onnxruntime'}
installed = {pkg.key for pkg in pkg_resources.working_set}
missing = required - installed

print(f"Python: {sys.executable}")
print(f"Installed packages: {sorted(list(installed))}")
print(f"Missing packages: {missing}")
