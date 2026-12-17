"""Validate evidence receipts offline. Hashes detect changes, not authorship.

Exit codes: 0 GO, 1 NO-GO, 2 BLOCKED (incomplete), 3 tool, input or integrity error.
"""
import argparse, hashlib, json, os, sys, tempfile
from pathlib import Path

steps=["preflight","baseline","break-invariants","inject-faults","kill-mutants",
       "integration","measure-cost","regression"]

def unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key: " + key)
        result[key] = value
    return result


def fail(message):
    print(json.dumps(dict(verdict="ERROR",error=message)))
    sys.exit(3)

class Parser(argparse.ArgumentParser):
    def error(self,message):
        fail(message)

p=Parser(description=__doc__)
p.add_argument("action", choices=("init","check","seal"))
p.add_argument("file",type=Path)
p.add_argument("--revision",required=True)
p.add_argument("--scope")
a=p.parse_args()
root=a.file.resolve().parent

def text(v):
    return isinstance(v,str) and bool(v.strip())

def render(d):
    return json.dumps(d,ensure_ascii=False,indent=2)+"\n"

if not text(a.revision):
    fail("revision required")
if a.action=="init":
    if not text(a.scope):
        fail("scope required")
    data=dict(scope=a.scope,revision=a.revision,steps=[
        dict(name=s,status="PENDING",command="",criterion="",evidence="",metrics={}) for s in steps])
    root.mkdir(parents=True,exist_ok=True)
    try:
        with a.file.open("x", encoding="utf8") as f:
            f.write(render(data))
    except FileExistsError:
        fail("receipt already exists: resume it with check or seal, or choose a new path")
    print(json.dumps(dict(status="PENDING",next=steps[0])))
    sys.exit(0)

try:
    data=json.loads(a.file.read_text(encoding="utf-8-sig"), object_pairs_hook=unique)
except (OSError,ValueError) as exc:
    fail(f"cannot read receipt: {exc}")
rows=data.get("steps") if isinstance(data,dict) else None
if not isinstance(rows,list) or not all(isinstance(r,dict) and isinstance(r.get("status"),str) for r in rows):
    fail("receipt has no valid steps")
if not text(data.get("scope")) or data.get("revision")!=a.revision or [r.get("name") for r in rows]!=steps:
    fail("wrong scope, revision or step order")
if a.scope is not None and a.scope != data["scope"]:
    fail("scope does not match the receipt")
report=a.file.with_suffix(".report.md")
if a.action=="seal" and (report.is_symlink() or report.resolve()==a.file.resolve()
                         or (report.exists() and (not report.is_file() or report.samefile(a.file)))):
    fail("unsafe report path")
gaps, failed, digests, pending = [],[],{},[]
for r in rows:
    name=r["name"]
    status=r["status"]
    if status=="PENDING":
        gaps.append(name)
        pending.append(name)
        continue
    if status not in ("PASS","FAIL","BLOCKED"):
        fail("unknown status: "+name)
    if status=="FAIL":
        failed.append(name)
    if status=="BLOCKED":
        gaps.append(name)
    if not all(text(r.get(k)) for k in ("evidence","criterion","command")) or not isinstance(r.get("metrics"),dict) or not r["metrics"]:
        fail("incomplete evidence: "+name)
    rel=Path(r["evidence"])
    path=(root/rel).resolve()
    if (rel.is_absolute() or not path.is_relative_to(root) or not path.is_file()
            or path.samefile(a.file) or not path.stat().st_size):
        fail("invalid evidence file: "+name)
    if a.action=="seal" and report.exists() and report.samefile(path):
        fail("report would overwrite evidence: "+name)
    with path.open("rb") as f:
        digest=hashlib.file_digest(f,"sha256").hexdigest()
    snapshot=json.dumps({k:v for k,v in r.items() if k not in ("sha256","record_sha256")},sort_keys=True)
    record=hashlib.sha256((a.revision+"\n"+data["scope"]+"\n"+snapshot+"\n"+digest).encode()).hexdigest()
    if "record_sha256" in r and r["record_sha256"]!=record:
        fail("changed record: "+name)
    if "sha256" in r and r["sha256"]!=digest:
        fail("changed evidence: "+name)
    if a.action=="seal":
        r["sha256"]=digest
        r["record_sha256"]=record
    if not r.get("sha256") or not r.get("record_sha256"):
        gaps.append(name)
    digests[name]=digest
if a.action=="seal":
    # A unique temporary name, so an interrupted seal never blocks the next one.
    fd,tmp=tempfile.mkstemp(prefix=a.file.name+".",suffix=".new",dir=root)
    try:
        with os.fdopen(fd,"w",encoding="utf8") as f:
            f.write(render(data))
        os.replace(tmp,a.file)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
verdict="NO-GO" if failed else "BLOCKED" if gaps else "GO"
if a.action=="seal":
    def cell(value):
        return str(value).replace("|", " / ").replace("\n"," ")
    lines=["# QA · "+cell(data["scope"]), "", "**"+verdict+"** · "+cell(a.revision), "",
           "| Stage | Status | Criterion | Metrics | Evidence |","|---|---|---|---|---|"]
    for r in rows:
        values=[r["name"],r["status"],r.get("criterion",""),json.dumps(r.get("metrics",{}),ensure_ascii=False),r.get("evidence","")]
        lines.append("| "+" | ".join(map(cell,values))+" |")
    lines += ["", "## Reproduction", ""]
    for r in rows:
        if r.get("command"):
            lines.append("- "+r["name"]+" — "+cell(r["command"]))
    report.write_text("\n".join(lines)+"\n",encoding="utf8")
print(json.dumps(dict(verdict=verdict,failed=failed,incomplete=list(dict.fromkeys(gaps)),
                      next=next(iter(pending+failed+gaps),None),sha256=digests)))
sys.exit({"GO":0,"NO-GO":1,"BLOCKED":2}[verdict])
