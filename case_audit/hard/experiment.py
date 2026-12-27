"""Keep the GGUF and PyTorch CUDA runtimes in separate processes."""
from tasks import SEEDS,EPOCHS,HERE,make,variants,prompt,gold
import sys,argparse,subprocess

def launch():
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int,choices=SEEDS)
    p.add_argument("--reverse",action="store_true")
    p.add_argument("--gguf",choices=("q25","q2","intern"))
    p.add_argument("--missing-only",action="store_true")
    args=p.parse_args()
    if args.seed:
        from train import fit
        fit(HERE/str(args.seed),make(args.seed),args.seed,EPOCHS,variants,prompt,gold,args.reverse,compact=True)
    elif args.gguf:
        from transfer import main
        main(args.gguf,data=make(SEEDS[0]),render=variants,format_prompt=prompt,out=HERE)
    else:
        def run(target, *opts):
            if args.missing_only and target.exists():
                return
            print(opts,flush=True)
            subprocess.run([sys.executable,"-B","-X","utf8",__file__,*opts],check=True)
        for seed in SEEDS:
            for side in (False, True):
                folder=HERE/str(seed)/("reverse" if side else ".")
                run(folder/f"epoch_{max(EPOCHS)}.json","--seed",str(seed),*(["--reverse"] if side else []))
        for key in ("q25","q2","intern"):
            run(HERE/f"gguf_{key}.json","--gguf",key)

if __name__=="__main__":
    launch()
