"""One process per stage. Frozen weights are read only."""
import sys,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import make_data as md
def main():
    key=sys.argv[1]
    assert key in md.TRANSFER_SEEDS
    if len(sys.argv)==2:
        for phase in ("encode","validate","train","replay"):
            subprocess.run([sys.executable,"-B","-X","utf8",__file__,key,phase],check=True)
        return
    phase=sys.argv[2]
    print(key,phase,flush=True)
    md.configure_transfer(key)
    if phase=="encode":
        md.save("bank.json",md.build())
        import encode
        encode.main()
    elif phase=="validate":
        import validate
        validate.check()
    elif phase in ("train","replay"):
        import experiment
        if phase=="replay":sys.argv.append("--replay")
        experiment.run()
    else:raise ValueError(phase)
if __name__=="__main__":main()
