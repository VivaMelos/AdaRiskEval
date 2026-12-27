"""Sequential, resumable local GPU run. Use from the project virtual environment."""
from prepare import *
import subprocess,time,os
if __name__=='__main__':
    import msvcrt
    lock=(D/'run.lock').open('a+b')
    lock.seek(0)
    msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    log=(D/'progress.log').open('a',encoding='utf8',buffering=1)
    def step(*args):
        print(time.strftime('%Y-%m-%d %H:%M:%S'),*args,file=log)
        code=subprocess.call([sys.executable,'-B','-u','-X','utf8',str(D/args[0]),*args[1:]],cwd=D,stdout=log,stderr=subprocess.STDOUT)
        if code:print('exit',code,*args,file=log)
        return code
    print('START',os.getpid(),file=log)
    failed=[]
    for k in keys:
        if not (D/(k+'_tokens.json')).exists() and step('prepare.py',k):
            failed.append(k)
            continue
    for k in keys:
        if k in failed:continue
        if step('score.py',k):
            failed.append(k)
        elif (D/'analyze_grid.py').exists() and (D/'q25'/'done.json').exists():
            step('analyze_grid.py')
    if failed:raise RuntimeError(failed)
    if step('analyze_grid.py'):raise RuntimeError('run analyze_grid.py again')
    print('FINISHED',time.strftime('%Y-%m-%d %H:%M:%S'),file=log)
