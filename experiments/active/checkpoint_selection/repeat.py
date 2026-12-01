from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from experiments.active.checkpoint_selection.run import main
if __name__=='__main__':main((43,44))
