"""Generate a self-contained browser dashboard from the actual data and frozen model."""
import json
from data import ROOT, load_data
def build():
    d,q=load_data()
    m=json.loads((ROOT/"outputs/model_results.json").read_text())
    # Keep the HTML portable: data and model are embedded as JSON, no external resources.
    payload={"columns":list(d.columns),"rows":d.values.tolist(),"quality":q,"model":m}
    t=(ROOT/"src/preview_template.html").read_text(encoding="utf8")
    p=json.dumps(payload,separators=(",",":"),ensure_ascii=True).replace("</","<\\/")
    (ROOT/"dashboard_preview.html").write_text(t.replace("__PAYLOAD__",p),encoding="utf8")
if __name__=="__main__": build()
