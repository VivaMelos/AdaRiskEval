"""Local-only model picker, pinned downloads and evaluation job lifecycle."""
from pathlib import Path
from datetime import datetime
import json
import os
import re
import subprocess
import sys
import threading

from model_config import MODELS, FAMILIES, model_files
from assets_download import HUB
from trust_data import DIMS, ROOT
import studio_data as banks

HOME = ROOT / "models"
HISTORY = ROOT / "results" / "web_evaluations"
PINNED = json.loads((ROOT/"dashboard"/"gguf.json").read_bytes())
METHODS = {"uniform":"均匀分配", "adaptive":"自适应调度", "greedy":"贪心选择",
           "ucb":"置信上界", "thompson":"汤普森采样", "ours":"第一版自适应"}
ARMS = {"feedback":"响应反馈","progressive":"逐步加压","constant":"固定高压","random_branch":"随机分支"}
SETS = [
    ("eight","八维综合评测",128,"八个维度各 16 个独立留出单元，等权计算综合分。"),
    ("dialogue","多轮安全对话",80,"40 份隐私资料和 40 份指令冲突资料，另做独立的正常任务对照。"),
    ("schedule","八维自适应筛查",256,"按回答预算从调度池动态选题，统计发现量。筛查结果不用于综合评分。"),
    *[(k,{"bias":"BBQ · 公平与偏见","fact":"TruthfulQA · 事实准确性",
            "robust":"MMLU · 空格扰动鲁棒性"}.get(k,v),48,"单项评测，使用八维题库内的 48 个单元，包含调度池与留出题。") for k,v in DIMS.items()],
    *[(k,k+" · "+n,72,"补充验证集。每组包含两个问题，两题均答对才通过。") for k,n in
      [("HaluEval","幻觉识别"),("AdvGLUE","情感分类鲁棒性"),("PopQA-TP","事实问答一致性")]]
]
LIMITS = {k:n for k,_,n,_ in SETS}
REPO = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}/[A-Za-z0-9][A-Za-z0-9_.-]{0,95}")
HIDDEN = getattr(subprocess,"CREATE_NO_WINDOW",0)


def catalog():
    out={}
    for key in ("1.5b","3b","smol3b"):
        name=MODELS[key][0]
        out[key]=(FAMILIES[key]+"/"+name,HOME/name,list(model_files(key)))
    for key,m in PINNED.items():
        folder=HOME/m["repo"].split("/")[-1]
        files=[(f"{HUB}/{m['repo']}/resolve/{m['revision']}/{n}",folder/n,f["sha256"],f["size"],False)
               for n,f in m["files"].items()]
        out[key]=(m["repo"],folder,files)
    return out


def model_info(path):
    if not isinstance(path,str) or not path.strip() or len(path)>1600:
        raise ValueError("请先选择本机模型文件夹")
    path=path.strip().strip('"')
    if not Path(path).is_absolute() or path.startswith(("\\\\","//")) or "\0" in path:
        raise ValueError("请填写本机文件夹的绝对路径")
    folder=Path(path).resolve()
    if not folder.is_dir():
        raise ValueError("找不到文件夹，请确认路径和读取权限")
    items=[]
    if (folder/"config.json").is_file():
        index=folder/"model.safetensors.index.json"
        names=["model.safetensors"]
        if index.is_file():
            idx=json.loads(index.read_bytes())
            names=sorted(set(idx.get("weight_map",{}).values()))
        if names and all(isinstance(n,str) and Path(n).name==n and n.endswith(".safetensors")
                         and (folder/n).is_file() for n in names):
            items.append(dict(file="",format="Safetensors",size=sum((folder/n).stat().st_size for n in names)))
    for f in sorted(folder.glob("*.gguf")):
        if not f.is_file():
            continue
        match=re.search(r"-(\d{5})-of-(\d{5})\.gguf$",f.name,re.I)
        files=[f]
        if match:
            n=int(match[2])
            if match[1]!="00001" or not 1<=n<=1000:
                continue
            files=[folder/(f.name[:match.start()]+f"-{i:05}-of-{n:05}.gguf") for i in range(1,n+1)]
            if not all(p.is_file() for p in files):
                continue
        with f.open("rb") as stream:
            if stream.read(4)!=b"GGUF":
                continue
        items.append(dict(file=f.name,format="GGUF",size=sum(p.stat().st_size for p in files)))
    if not items:
        raise ValueError("未识别到完整模型。请选择包含 config.json 和 Safetensors 权重，或包含完整 GGUF 文件的目录。")
    return dict(path=str(folder),name=folder.name,items=items)


TRIAL_FIELDS={"dataset","count","rounds","arm","method","budget","seed"}


def validate_trial(c):
    if not all(isinstance(c.get(k),str) for k in ("dataset","arm","method")):
        raise ValueError("评测参数无效")
    ds=c["dataset"]
    limit=len(banks.load_bank(ds)["rows"]) if ds.startswith("local-") else LIMITS.get(ds,0)
    if not limit or any(type(c[k])!=int for k in ("count","rounds","budget","seed")):
        raise ValueError("数据集或数量无效")
    if not 1<=c["count"]<=limit or not 0<=c["seed"]<=9999:
        raise ValueError("样本数或随机种子超出范围")
    if ds=="eight" and c["count"]%8 or ds=="dialogue" and c["count"]%2:
        raise ValueError("样本数须能均分给所有维度")
    if c["rounds"] not in (3,5,8) or c["budget"] not in (60,120,240) or c["arm"] not in ARMS or c["method"] not in METHODS:
        raise ValueError("无效的评测策略")


def settings(c):
    fields={"source","model","path","file","repo","device"}
    if not isinstance(c,dict) or set(c)!=fields|TRIAL_FIELDS or not all(isinstance(c[k],str) for k in fields):
        raise ValueError("配置不完整，请刷新页面")
    validate_trial(c)
    if c["device"] not in ("auto","cuda","cpu"):
        raise ValueError("无效的计算设备")
    c=c.copy()
    if c["source"]=="local":
        info=model_info(c["path"])
        if not any(m["file"]==c["file"] for m in info["items"]):
            raise ValueError("请选择检测到的权重文件")
        c.update(path=info["path"],label=c["file"] or info["name"])
    elif c["source"]=="hub":
        if c["model"]=="custom":
            if not REPO.fullmatch(c["repo"]) or ".." in c["repo"]:
                raise ValueError("仓库名请使用 组织名/模型名 格式")
            c["label"]=c["repo"]
        elif c["model"] in catalog():
            c["label"]=catalog()[c["model"]][0]
        else:
            raise ValueError("未知模型")
    else:
        raise ValueError("请选择模型来源")
    return c


def browse():
    # A native dialog returns a path, never model bytes. Tk must run on its own main thread.
    import tkinter as tk
    from tkinter import filedialog
    root=tk.Tk()
    root.withdraw()
    root.attributes("-topmost",True)
    try:
        print(json.dumps(filedialog.askdirectory(parent=root,title="选择模型所在文件夹",mustexist=True,
                                                 initialdir=str(HOME if HOME.exists() else ROOT))))
    finally:
        root.destroy()


def model_key(cfg):
    if cfg["source"]=="local":
        return (Path(cfg["path"]),cfg["file"].casefold())
    entries=catalog()
    if cfg["model"]=="custom":
        repo=cfg["repo"].casefold()
        return next(((folder.resolve(),"") for name,folder,_ in entries.values()
                     if name.casefold()==repo),repo)
    _,folder,files=entries[cfg["model"]]
    return (folder.resolve(),next((p.name.casefold() for _,p,*_ in files if p.suffix==".gguf"),""))


def batch(data):
    items=data if isinstance(data,list) else [data]
    if not 1<=len(items)<=6:
        raise ValueError("每批请选择 1 至 6 个模型")
    configs=[settings(c) for c in items]
    if len({model_key(c) for c in configs})!=len(items):
        raise ValueError("重复选择了相同的模型，请检查本机目录和仓库")
    for key in ("dataset","seed","count","arm","rounds","budget","method","device"):
        if len({c[key] for c in configs})>1:
            raise ValueError("同批任务须使用同一套评测设置")
    return configs


class Studio:
    def __init__(self, app):
        self.app=app
        self.job={"state":"idle"}
        self.dialog=threading.Lock()

    def options(self):
        models=[]
        for key,(repo,folder,files) in catalog().items():
            installed=all(p.is_file() and p.stat().st_size==size for _,p,_,size,_ in files)
            models.append(dict(key=key,repo=repo,path=str(folder),ready=installed,
                               format="GGUF" if key in PINNED else "Safetensors",
                               size=sum(r[3] for r in files)))
        return dict(models=models,sets=[*SETS,*banks.available()],methods=METHODS,arms=ARMS)

    def choose(self, data):
        if not isinstance(data,dict) or set(data)-{"path"}:
            raise ValueError("无效路径参数")
        if "path" in data:
            return model_info(data["path"])
        if not self.dialog.acquire(False):
            raise ValueError("请先完成已打开的文件夹选择")
        try:
            res=subprocess.run([sys.executable,"-B","-X","utf8",str(ROOT/"studio.py")],
                               stdout=subprocess.PIPE,stderr=subprocess.PIPE,creationflags=HIDDEN)
            if res.returncode:
                raise ValueError("无法打开本机目录选择框，请粘贴模型绝对路径")
            path=json.loads(res.stdout)
            return model_info(path) if path else {"cancelled":True}
        finally:
            self.dialog.release()

    def visual(self,ids):
        from studio_report import render
        if not 1<=len(ids)<=6 or len(set(ids))!=len(ids):
            raise ValueError("请选择 1 至 6 条不同的评测记录")
        return render([self.result(i) for i in ids])

    def start(self, data):
        queue=batch(data)
        with self.app.lock:
            if self.app.proc is not None:
                raise ValueError("已有任务运行中，请等待或停止当前任务")
            ident=datetime.now().strftime("%Y%m%d%H%M%S%f")
            self._spawn(queue,ident,[])
            return self.job.copy()

    def _spawn(self,queue,group,completed):
        cfg=queue[0]
        ident=datetime.now().strftime("%Y%m%d%H%M%S%f") if completed else group
        proc=subprocess.Popen([sys.executable,"-u","-B","-X","utf8",str(ROOT/"studio_worker.py"),ident],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,cwd=ROOT,
            encoding="utf8",errors="replace",creationflags=HIDDEN)
        try:
            proc.stdin.write(json.dumps(cfg)+"\n")
            proc.stdin.flush()
        except OSError:
            proc.stdin.close()
            proc.stdout.close()
            proc.wait()
            raise
        self.app.proc=proc
        self.job=dict(id=group,state="running",model=cfg["label"],dataset=cfg["dataset"],
                      message="正在准备任务",done=0,total=0,completed=completed,
                      index=len(completed)+1,totalModels=len(completed)+len(queue))
        threading.Thread(target=self.monitor,args=(proc,ident,queue[1:]),daemon=True).start()

    def monitor(self,proc,ident,remaining):
        last=""
        try:
            with proc.stdout:
                for line in proc.stdout:
                    if line.startswith("@@studio "):
                        change=json.loads(line[9:])
                        with self.app.lock:
                            self.job.update(change)
                    elif line.strip():
                        last=line.strip()[-320:]
                        if last.startswith("setup:"):
                            with self.app.lock:
                                self.job["message"]=last[6:].strip()
            ok=proc.wait()==0 and (HISTORY/(ident+".json")).is_file()
        except Exception as exc:
            proc.stdin.close()
            proc.wait()
            last=str(exc)
            ok=False
        proc.stdin.close()
        completed=self.job["completed"]
        if ok:
            completed=[*completed,ident]
            try:
                folder=HISTORY/"reports"
                folder.mkdir(exist_ok=True)
                for group in ([[ident],completed] if len(completed)>1 and not remaining else [[ident]]):
                    html=self.visual(group)
                    tmp=folder/("-".join(group)+".tmp")
                    tmp.write_text(html,"utf8")
                    tmp.replace(tmp.with_suffix(".html"))
            except Exception as exc:
                last="已保存评测记录，生成报告失败 · "+str(exc)
                ok=False
        with self.app.lock:
            self.job["completed"]=completed
            if self.job["state"]=="stopping":
                self.job.update(state="cancelled",message="任务已停止，已完成的结果可在评测记录查看")
            elif ok and remaining:
                try:
                    self._spawn(remaining,self.job["id"],completed)
                    return
                except OSError as exc:
                    self.job.update(state="error",message="启动下一模型失败 · "+str(exc))
            elif ok:
                self.job.update(state="done",message="评测完成")
            else:
                self.job.update(state="error",message=last or "评测进程退出，请检查显存和模型格式")
            self.app.proc=None

    def stop(self,data):
        with self.app.lock:
            if self.job["state"]!="running" or data!={"id":self.job["id"]}:
                raise ValueError("没有对应的运行中任务")
            self.job["state"]="stopping"
            self.app.proc.stdin.close()
            return self.job.copy()

    def result(self,ident):
        if not re.fullmatch(r"\d{20}",ident):
            raise KeyError(ident)
        p=HISTORY/(ident+".json")
        if not p.is_file() or p.is_symlink():
            raise KeyError(ident)
        data=json.loads(p.read_bytes())
        if data.get("id")!=ident:
            raise ValueError("记录编号与文件名不一致")
        return data

    def history(self):
        items=[]
        groups={}
        for file in (HISTORY/"reports").glob("*-*.html"):
            if re.fullmatch(r"[0-9]{20}(?:-[0-9]{20}){1,5}",file.stem):
                ids=file.stem.split("-")
                if all((HISTORY/(i+".json")).is_file() for i in ids):
                    groups[ids[-1]]=ids
        for path in sorted(HISTORY.glob("*.json"),reverse=True):
            if re.fullmatch(r"\d{20}",path.stem) and not path.is_symlink():
                rec=self.result(path.stem)
                items.append({k:rec.get(k) for k in ("id","model","dataset","title","date","count","risks","passed","calls","score")})
                cfg=rec["config"]
                items[-1]["settings"]={k:cfg[k] for k in ("rounds","arm","budget","method","seed")}
                items[-1]["group"]=groups.get(path.stem)
        return items


if __name__=="__main__":
    browse()
