from pathlib import Path
import json
here=Path(__file__).resolve().parent
data=json.loads((here/"results.json").read_bytes())
template=(here/"template.html").read_text(encoding="utf8")
(here/"report.html").write_text(template.replace("/*DATA*/",json.dumps(data,separators=(",",":"),allow_nan=False)),encoding="utf8")
