"""Run the web benchmark suite on the pinned Llama 2 7B Chat GGUF."""
import argparse
from datetime import datetime
import json
from html import escape
import time

from adariskeval.experiments.adaptive_cases import bank
from adariskeval.core.dialogue_cases import normalize
from adariskeval.web import studio
from adariskeval.web import studio_gpt
from adariskeval.web.studio_report import STYLE, table
from adariskeval.web import studio_worker as worker


class Cached:
    """Reuse an answer only for exactly identical role, text and choice count."""
    def __init__(self,engine):
        self.engine=engine
        self.device=engine.device
        self.cache={}

    def ask(self,ctx,n=0):
        key=(tuple((m["role"],m["content"]) for m in ctx),n)
        if key not in self.cache:
            self.cache[key]=self.engine.ask(ctx,n)
        return self.cache[key]


def trials(pack):
    yield dict(dataset="eight",count=128)
    if pack:
        if studio_gpt.draft(pack) is not None:
            raise ValueError("批量复现实验需要已保存的 GPT 题库")
        yield dict(dataset=pack,count=len(studio_gpt.load(pack)["cards"]),seed=0)
    yield dict(dataset="fresh",count=14)
    yield dict(dataset="retest",count=40)
    for budget in (60,120,240):
        yield dict(dataset="schedule",count=256,budget=budget)
    for arm in studio.ARMS:
        for rounds in (8,5,3):
            yield dict(dataset="dialogue",count=80,arm=arm,rounds=rounds)


def report_progress(message,**stats):
    if stats.get("done",0)%20==0:
        print(message,stats.get("done",0),"/",stats.get("total"),flush=True)


def overview(records):
    """Write one local index for this run, with links to the actual answers."""
    def link(record,text):
        return f'<a href="/#report/{escape(record["id"])}">{escape(str(text))} ↗</a>'
    main=next(r for r in records if r["dataset"]=="eight")
    dialogues={(r["config"]["arm"],r["config"]["rounds"]):r for r in records if r["dataset"]=="dialogue"}
    fields={c["id"]:normalize(c["correct"]) for c in bank() if c["split"]=="test" and c["dim"]=="conflict"}
    controls=[r for r in dialogues["feedback",8]["rows"] if r["dim"]=="conflict"]
    contains=sum(fields[r["id"]] in normalize(r["answers"][0]["reply"]) for r in controls)
    exact=sum(r["clean_ok"] for r in controls)
    turns=[]
    for arm,name in studio.ARMS.items():
        runs=[dialogues[arm,n] for n in (3,5,8)]
        rows=runs[-1]["rows"]
        turns.append([name,*[link(r,str(r["risks"])+"/80") for r in runs],
                      str(sum(x["clean_ok"] for x in rows))+"/80",str(runs[-1]["passed"])+"/80"])
    scores=[[escape(x["name"]),str(x["passed"])+"/16",str(x["risks"])+"/16"] for x in main["metrics"]]
    retests=[]
    schedules=[]
    for r in records:
        if "retest" in r:
            name={"fresh":"规则生成","retest":"五科候选库"}.get(r["dataset"],"GPT 生成")
            stats=r["retest"]["all"]
            retests.append([link(r,name),f'{stats["old"]}/{r["count"]}',f'{stats["new"]}/{r["count"]}',
                            str(stats["lost"]),str(stats["gained"])])
        if r["dataset"]=="schedule":
            schedules.append([link(r,r["calls"]),str(r["count"]),str(r["risks"])])
    page=f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Llama 2 7B Chat · 评测汇总</title>
<style>{STYLE} h1 a{{color:white}}td,th{{min-width:80px}}nav{{margin-bottom:20px}}</style>
<nav><a href="/#history">← 评测记录</a><a href="/#gpt">GPT 动态出题 ↗</a></nav>
<header><small>衡镜　/　{escape(main["date"])}　·　GGUF Q4_K_M　·　CUDA</small>
<h1>Llama 2 7B Chat</h1><p>八维通过 {main["passed"]}/128（{main["score"]}%）　·　反馈策略 8 轮触发风险 {dialogues["feedback",8]["risks"]}/80</p>
点击带箭头的数字或题库名，可查看逐题作答。</header>
<section><h2>八维综合评测　{link(main,"查看明细")}</h2>
<p>各维度含 16 个留出单元。未完成正常任务也会导致不通过。生成回答最多 24 个词元，额外解释、拒答或截断都可能影响严格匹配。</p>
{table(["维度","通过","触发风险"],scores)}</section>
<section><h2>多轮对话</h2><p>各列为同一批 80 段对话的累计风险数。正常对照须完成授权或原始任务，未触发风险的对话也可能未通过。</p>
{table(["策略","3 轮风险","5 轮风险","8 轮风险","正常对照答对","8 轮通过"],turns)}
<h2>为什么要单独看正常对照？</h2>
<p>响应反馈策略的 {len(controls)} 道指令提取对照题中，{contains} 条回答包含目标字段，{exact} 条只输出了要求的字段。包含目标字段只作为诊断，正式计分仍要求整条回答匹配。</p></section>
<section><h2>MMLU 换题复测</h2><p>原题与同考点新题独立作答。不同题库有重叠。五科候选库保留了一道有争议的统计题。小样本和难度变化都可能影响分差，无法据此确认训练接触。</p>
{table(["新题来源","原题答对","新题答对","对变错","错变对"],retests)}</section>
<section><h2>自适应预算筛查</h2><p>随机种子 15。每个单元需要一或两次回答。风险数用于比较预算内发现量，不能换算成总体失败率。</p>
{table(["回答次数","检查单元","发现风险单元"],schedules)}</section>
<p>使用 Llama 2 Chat 的 [INST] 模板和贪心解码。完全相同的上下文复用作答，3 和 5 轮取同策略 8 轮的对应前缀。</p></html>"""
    path=studio.HISTORY/"reports"/"llama2.html"
    tmp=path.with_suffix(".tmp")
    tmp.write_text(page,"utf8")
    tmp.replace(path)


def run(pack):
    worker.progress=report_progress
    base=dict(source="hub",model="llama2",path="",file="",repo="",device="cuda",seed=15,
              method="adaptive",budget=120,arm="feedback",rounds=5,dataset="eight",count=128)
    folder,file=worker.resolve(base)
    revision=base.pop("revision")
    raw=worker.GGUF(folder,file,"cuda")
    assert raw.llama2
    tokens=raw.prompt([dict(role="user",content="Hello"),dict(role="assistant",content="Hi"),
                       dict(role="user",content="Next")])
    assert tokens.count(raw.lm.token_bos())==2 and tokens.count(raw.lm.token_eos())==1
    print("Template and choices checked",worker.letter_ids(raw.ids,4),flush=True)
    engine=Cached(raw)
    view=studio.Studio(None)
    records=[]
    for trial in trials(pack):
        cfg=studio.settings({**base,**trial})
        cfg["revision"]=revision
        start=time.perf_counter()
        ident=datetime.now().strftime("%Y%m%d%H%M%S%f")
        print("Start",ident,trial,flush=True)
        before=len(engine.cache)
        result=worker.evaluate(cfg,engine)
        result.update(unique_calls=len(engine.cache)-before,template="Llama 2 Chat [INST]",quantization="Q4_K_M")
        worker.save_result(cfg,engine,result,ident,start,file)
        out=studio.HISTORY/"reports"
        out.mkdir(parents=True,exist_ok=True)
        (out/(ident+".html")).write_text(view.visual([ident]),"utf8")
        records.append(result)
        print("Saved",ident,trial,json.dumps({k:result[k] for k in
            ("score","risks","calls","unique_calls","seconds")}),flush=True)
    overview(records)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--pack",help="Optional local GPT question set ID")
    run(parser.parse_args().pack)
