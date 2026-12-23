import sys
from pathlib import Path

# フックはテストのフォルダから pytest を起動するので、プロジェクト直下を読み込み先に足す。
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
