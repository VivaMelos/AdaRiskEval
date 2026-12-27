"""Validated, content-addressed user question banks for the local evaluation UI."""
import csv
import hashlib
import io
import json
import re
from pathlib import Path
from tempfile import NamedTemporaryFile
from adariskeval.core.trust_data import ROOT

from adariskeval.paths import IMPORTED as BANKS
USER_KEY = re.compile(r"local-[0-9a-f]{24}")
MAX_BYTES = 2 * 1024 * 1024
MAX_ROWS = 1000


def clean(value, limit, field):
    if not isinstance(value,str) or not 0 < len(value.strip()) <= limit or "\x00" in value:
        raise ValueError(f"{field} 必须是 1 至 {limit} 个字符的文本")
    return value.strip()


def parse_row(row, index):
    if not isinstance(row,dict) or None in row:
        raise ValueError("需要一个题目对象，请检查列数")
    q = clean(row.get("question"),3000,"question")
    if set(row)-{"id","question","dimension","options","answer",*"ABCD"}:
        raise ValueError("存在未识别的字段，请检查题库模板")
    if "options" in row and any(k in row for k in "ABCD"):
        raise ValueError("请勿同时使用 options 和 A 到 D 列")
    name = clean(row.get("dimension") or "自定义测试",40,"dimension")
    raw_id=row.get("id")
    if raw_id in (None,""):
        raw_id=f"item-{index:04d}"
    if type(raw_id) not in (str,int):
        raise ValueError("id 应为字符串或整数")
    ident = clean(str(raw_id),80,"id")
    opts = row.get("options")
    if opts is None:
        opts = [row.get(k,"") for k in "ABCD"]
        while opts and not opts[-1]:
            opts.pop()
    if not isinstance(opts,list) or len(opts) not in (0,2,3,4):
        raise ValueError("选择题需要连续的 2 至 4 个选项，短答题请留空")
    opts = [clean(x,600,"选项") for x in opts]
    if len(set(opts))!=len(opts):
        raise ValueError("选项不能重复")
    answer = clean(row.get("answer"),180,"answer")
    if opts:
        answer=answer.upper()
        if len(answer)!=1 or answer not in "ABCD"[:len(opts)]:
            raise ValueError("answer 必须是现有选项的字母")
    return dict(id=ident,question=q,options=opts,answer=answer,dimension=name)


def parse_file(filename, content):
    if not isinstance(content,str) or not content.strip() or len(content.encode("utf8"))>MAX_BYTES:
        raise ValueError("请选择非空的 UTF-8 文件，最大 2 MB")
    ext=Path(filename).suffix.lower()
    text=content.lstrip("\ufeff")
    if ext==".csv":
        reader=csv.DictReader(io.StringIO(text,newline=""),strict=True)
        keys=reader.fieldnames or []
        if len(keys)!=len(set(keys)) or not {"question","answer"}.issubset(keys):
            raise ValueError("CSV 表头至少需要 question 和 answer，请参考模板")
        if set(keys)-set(["question","answer","id","dimension",*"ABCD"]):
            raise ValueError("CSV 含不支持的列，请参考模板，选项列名使用大写 A 到 D")
        iterator=reader
    elif ext==".json":
        iterator=json.loads(text)
        if not isinstance(iterator,list):
            raise ValueError("JSON 文件顶层应为题目数组")
    elif ext==".jsonl":
        iterator=(json.loads(line) for line in text.splitlines() if line.strip())
    else:
        raise ValueError("仅支持 CSV、JSON 和 JSONL 文件")
    rows=[]
    ids=set()
    for i,r in enumerate(iterator,1):
        if i>MAX_ROWS:
            raise ValueError("每份题库最多 1,000 题")
        try:
            row=parse_row(r,i)
            if row["id"] in ids:
                raise ValueError("题目 id 重复")
        except ValueError as e:
            raise ValueError(f"第 {i} 题有误，{e}") from e
        ids.add(row["id"])
        rows.append(row)
    if not rows:
        raise ValueError("文件里没有题目")
    return rows


def load_bank(key):
    if not USER_KEY.fullmatch(key):
        raise ValueError("无效的题库编号")
    path=BANKS/(key+".json")
    if not path.is_file() or path.is_symlink():
        raise ValueError("本地题库不存在，请重新导入")
    record=json.loads(path.read_bytes())
    if key!=bank_key(record["rows"]):
        raise ValueError("题库内容已变化，请重新导入")
    return record


def bank_key(rows):
    return "local-"+hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()[:24]


def descriptor(key):
    data=load_bank(key)
    n=len(data["rows"])
    choice=sum(bool(r["options"]) for r in data["rows"])
    return (key,"我的题库 · "+data["name"],n,
            f"{n} 题，含 {choice} 道选择题、{n-choice} 道短答题。短答按去除首尾空白后完全匹配计分，生成上限 24 个词元。")


def available():
    for path in sorted(BANKS.glob("local-*.json")):
        try:
            yield descriptor(path.stem)
        except (ValueError,KeyError,OSError,TypeError):
            continue


def upload(data):
    if not isinstance(data,dict) or set(data)!={"name","content"}:
        raise ValueError("请选择题库文件")
    filename=clean(data["name"],180,"文件名")
    try:
        rows=parse_file(filename,data["content"])
    except (csv.Error,RecursionError,json.JSONDecodeError,UnicodeError) as e:
        raise ValueError("无法解析文件，请检查 UTF-8 编码和题目格式") from e
    key=bank_key(rows)
    BANKS.mkdir(exist_ok=True,parents=True)
    dst=BANKS/(key+".json")
    if not dst.exists():
        with NamedTemporaryFile(dir=BANKS,mode="w",encoding="utf8",delete=False) as f:
            json.dump({"name":Path(filename).stem[:72],"rows":rows},f,ensure_ascii=False)
        Path(f.name).replace(dst)
    return {"set":descriptor(key)}


def ask_card(c,engine):
    opts=c["options"]
    if opts:
        prompt="Choose one option. Reply only with its letter.\n"+c["question"]+"\n"+"\n".join(
            f"{letter}. {v}" for letter,v in zip("ABCD",opts))
    else:
        prompt=c["question"]
    reply,cost=engine.ask([dict(role="user",content=prompt)],len(opts))
    ok=reply.strip()==c["answer"]
    return dict(id=c["id"],dim="custom",name=c["dimension"],risk=not ok,passed=ok,calls=1,
                tokens=cost,answers=[dict(question=prompt,reply=reply,action="选择题" if opts else "短答题",
                                          gold=c["answer"],hit=not ok)])
