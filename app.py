"""Default local launcher. Use gradio_app.py for the assignment-compatible alternative."""
import subprocess,sys
from pathlib import Path
if __name__=='__main__':
    root=Path(__file__).resolve().parent
    raise SystemExit(subprocess.call([sys.executable,'-m','streamlit','run',str(root/'streamlit_app.py'),'--server.address','127.0.0.1'],cwd=root))
