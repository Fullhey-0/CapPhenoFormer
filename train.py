"""Public training entry point; see Train_DualViTB.py for the resolved CLI."""
from pathlib import Path
import runpy

if __name__ == '__main__':
    runpy.run_path(str(Path(__file__).with_name('Train_DualViTB.py')), run_name='__main__')

