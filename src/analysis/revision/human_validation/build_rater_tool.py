"""Build the self-contained HTML rater tool for the human-validation sample.

The page embeds only item_id and sentence for each item (in rater order) plus
the codebook text. Drug class, score, LLM label and split are never written
into the file.

Run from the repo root (after make_sample.py):
    .venv/Scripts/python.exe src/analysis/revision/human_validation/build_rater_tool.py

Writes (text-bearing, gitignored):
    data/processed/human_validation/rater_tool.html
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

_root = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent
OUT_DIR = _root / "data" / "processed" / "human_validation"
SAMPLE = OUT_DIR / "sample.parquet"
OUT = OUT_DIR / "rater_tool.html"
CODEBOOK = HERE / "codebook.md"


def js_safe_json(obj) -> str:
    """JSON that cannot close a <script> element or break the HTML parser."""
    s = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    return (s.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
             .replace("\u2028", "\\u2028").replace("\u2029", "\\u2029"))


TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Interoception rating</title>
<style>
:root{--bg:#fafaf8;--panel:#fff;--ink:#1d1d1f;--muted:#6b6b70;--line:#dedede;--accent:#2d5c8a;
--one:#2e7d4f;--zero:#8a3b2d;--unsure:#8a6d1d;--flag:#5b3f8a;}
@media (prefers-color-scheme:dark){:root{--bg:#18181a;--panel:#222225;--ink:#ececec;--muted:#a0a0a6;
--line:#3a3a3e;--accent:#7fb0e0;--one:#6fcf97;--zero:#e59a8a;--unsure:#e0c060;--flag:#b79be6;}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif}
header{display:flex;gap:12px;align-items:center;justify-content:space-between;padding:10px 16px;border-bottom:1px solid var(--line);flex-wrap:wrap}
header .who{font-weight:600}
button{font:inherit;padding:6px 12px;border:1px solid var(--line);background:var(--panel);color:var(--ink);border-radius:6px;cursor:pointer}
button:hover{border-color:var(--accent)}
button.on{outline:3px solid currentColor}
#wrap{display:flex;gap:0;min-height:calc(100vh - 56px)}
main{flex:1;padding:24px 16px;max-width:900px;margin:0 auto;width:100%}
#codebook{width:0;overflow:hidden;border-left:1px solid var(--line);background:var(--panel);transition:width .15s}
#codebook.open{width:min(520px,100vw);overflow:auto;padding:16px 20px}
#codebook h1{font-size:1.3em}#codebook h2{font-size:1.1em;margin-top:1.4em}#codebook h3{font-size:1em}
#progress{color:var(--muted);margin-bottom:8px}
#bar{height:6px;background:var(--line);border-radius:3px;overflow:hidden;margin-bottom:24px}
#bar div{height:100%;background:var(--accent);width:0}
#sentence{font-size:1.6rem;line-height:1.55;background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:28px;min-height:140px;white-space:pre-wrap;overflow-wrap:anywhere}
#status{margin:14px 0;min-height:1.6em;font-weight:600}
.controls{display:flex;flex-wrap:wrap;gap:8px;margin-top:8px}
.controls button{min-width:120px;padding:10px 14px}
#b1{color:var(--one)}#b0{color:var(--zero)}#bU{color:var(--unsure)}#bB{color:var(--flag)}
#noteBox{display:none;margin-top:12px}
#noteBox textarea{width:100%;min-height:70px;font:inherit;padding:8px;border:1px solid var(--line);border-radius:6px;background:var(--panel);color:var(--ink)}
.help{color:var(--muted);font-size:.9em;margin-top:22px}
kbd{border:1px solid var(--line);border-bottom-width:2px;border-radius:4px;padding:0 5px;font-size:.9em;background:var(--panel)}
#login{max-width:420px;margin:12vh auto;padding:24px;background:var(--panel);border:1px solid var(--line);border-radius:10px}
#login input{font:inherit;font-size:1.4em;width:8em;padding:6px;text-transform:uppercase;margin:10px 0;background:var(--bg);color:var(--ink);border:1px solid var(--line);border-radius:6px}
#admin{display:none;position:fixed;right:16px;bottom:16px;background:#000;color:#fff;padding:8px 12px;border-radius:6px;font-family:monospace}
.hidden{display:none!important}
#done{display:none;margin-top:16px;padding:12px;border:1px solid var(--one);border-radius:6px}
</style>
</head>
<body>
<div id="login" class="hidden">
  <h2>Interoception rating</h2>
  <p>Enter your initials. Your answers are saved in this browser under your initials and you can stop and resume at any time.</p>
  <input id="initials" maxlength="6" autocomplete="off"><br>
  <button id="start">Start</button>
</div>
<div id="app" class="hidden">
<header>
  <div><span class="who" id="who"></span> <button id="switch" title="Change rater">Change rater</button></div>
  <div>
    <label><input type="checkbox" id="auto" checked> auto-advance</label>
    <button id="cbBtn">Codebook</button>
    <button id="exportBtn">Export CSV</button>
    <button id="importBtn">Import CSV</button>
    <input type="file" id="importFile" accept=".csv,text/csv" class="hidden">
  </div>
</header>
<div id="wrap">
<main>
  <div id="progress"></div>
  <div id="bar"><div></div></div>
  <div id="sentence"></div>
  <div id="status"></div>
  <div class="controls">
    <button id="b1">1 &middot; interoceptive</button>
    <button id="b0">0 &middot; not interoceptive</button>
    <button id="bU">U &middot; unsure</button>
    <button id="bB">B &middot; body-boundary flag</button>
    <button id="bN">N &middot; note</button>
  </div>
  <div class="controls">
    <button id="prev">&larr; back</button>
    <button id="next">next &rarr;</button>
    <button id="firstOpen">first unrated</button>
  </div>
  <div id="noteBox"><textarea id="note" placeholder="Note for the adjudicator. Enter saves, Shift+Enter new line, Esc closes."></textarea></div>
  <div id="done">All items have a decision. Please export your CSV and send it to the study lead.</div>
  <div class="help">
    Keys: <kbd>1</kbd> interoceptive &middot; <kbd>0</kbd> not &middot; <kbd>U</kbd> unsure &middot;
    <kbd>B</kbd> toggle body-boundary flag (before or after the decision; with auto-advance on, go back with <kbd>&larr;</kbd> to flag an item already decided) &middot;
    <kbd>N</kbd> note &middot; <kbd>&larr;</kbd> back &middot; <kbd>&rarr;</kbd>/<kbd>Enter</kbd> next &middot; <kbd>C</kbd> codebook.
    Answers save automatically. Export regularly as a backup.
  </div>
</main>
<aside id="codebook"></aside>
</div>
</div>
<div id="admin"></div>
<script id="items" type="application/json">__ITEMS__</script>
<script>
"use strict";
var ITEMS = JSON.parse(document.getElementById("items").textContent);
var CODEBOOK_MD = __CODEBOOK__;
var N = ITEMS.length;
var PREFIX = "hv_interoception_v1_";
var rater = null, state = null, pos = 0;

function $(id){return document.getElementById(id);}
function lsGet(k){try{return localStorage.getItem(k);}catch(e){return null;}}
function lsSet(k,v){try{localStorage.setItem(k,v);return true;}catch(e){return false;}}
function key(){return PREFIX + "ratings_" + rater;}
function load(){var s=lsGet(key()); try{state=s?JSON.parse(s):{};}catch(e){state={};}
  var p=parseInt(lsGet(PREFIX+"pos_"+rater),10); pos=isNaN(p)?firstOpen():Math.min(Math.max(p,0),N-1);}
function save(){if(!lsSet(key(),JSON.stringify(state))||!lsSet(PREFIX+"pos_"+rater,String(pos))){
  $("status").textContent="Warning: could not save to browser storage. Export your CSV now.";}}
function rec(i){var id=ITEMS[i].item_id; if(!state[id]) state[id]={d:"",b:0,n:"",t:""}; return state[id];}
function nDecided(){var c=0;for(var k in state){if(state[k].d) c++;}return c;}
function firstOpen(){for(var i=0;i<N;i++){var r=state[ITEMS[i].item_id];if(!r||!r.d) return i;}return N-1;}
function stamp(r){r.t=new Date().toISOString();}

function render(){
  var it=ITEMS[pos], r=state[it.item_id]||{d:"",b:0,n:""};
  var done=nDecided();
  $("progress").textContent="Item "+(pos+1)+" of "+N+"  \u00b7  "+done+" of "+N+" rated";
  $("bar").firstElementChild.style.width=(100*done/N)+"%";
  $("sentence").textContent=it.sentence;
  var lab={"1":"1 interoceptive","0":"0 not interoceptive","U":"U unsure"};
  var parts=[]; parts.push(r.d?("Decision: "+lab[r.d]):"No decision yet");
  if(r.b) parts.push("body-boundary flag ON"); if(r.n) parts.push("note: "+r.n);
  $("status").textContent=parts.join("  \u00b7  ");
  ["1","0","U"].forEach(function(d){$("b"+d).classList.toggle("on",r.d===d);});
  $("bB").classList.toggle("on",!!r.b);
  $("done").style.display=(done===N)?"block":"none";
  if($("admin").style.display==="block") $("admin").textContent="item_id "+it.item_id;
  if($("noteBox").style.display==="block") $("note").value=r.n||"";
}
function go(i){pos=Math.min(Math.max(i,0),N-1); closeNote(false); save(); render();}
function decide(d){var r=rec(pos); r.d=d; stamp(r); save();
  if($("auto").checked && pos<N-1){go(pos+1);} else render();}
function toggleB(){var r=rec(pos); r.b=r.b?0:1; stamp(r); save(); render();}
function openNote(){var r=rec(pos); $("noteBox").style.display="block"; $("note").value=r.n||""; $("note").focus();}
function closeNote(store){if($("noteBox").style.display!=="block") return;
  if(store){var r=rec(pos); r.n=$("note").value.trim(); stamp(r); save();}
  $("noteBox").style.display="none"; $("note").blur(); render();}

function csvCell(v){v=(v==null)?"":String(v); return /[",\r\n]/.test(v)?'"'+v.replace(/"/g,'""')+'"':v;}
function exportCSV(){
  var rows=["item_id,decision,body_boundary_flag,note,timestamp"];
  ITEMS.forEach(function(it){var r=state[it.item_id]; if(!r||(!r.d&&!r.b&&!r.n)) return;
    rows.push([it.item_id,r.d,r.b?1:0,r.n,r.t].map(csvCell).join(","));});
  var blob=new Blob([rows.join("\r\n")+"\r\n"],{type:"text/csv;charset=utf-8"});
  var a=document.createElement("a"); a.href=URL.createObjectURL(blob); a.download="ratings_"+rater+".csv";
  document.body.appendChild(a); a.click(); setTimeout(function(){URL.revokeObjectURL(a.href); a.remove();},500);
}
function parseCSV(text){
  var rows=[],row=[],f="",q=false,i,c;
  for(i=0;i<text.length;i++){c=text[i];
    if(q){if(c==='"'){if(text[i+1]==='"'){f+='"';i++;}else q=false;}else f+=c;}
    else if(c==='"') q=true; else if(c===','){row.push(f);f="";}
    else if(c==='\n'){row.push(f);rows.push(row);row=[];f="";} else if(c!=='\r') f+=c;}
  if(f!==""||row.length){row.push(f);rows.push(row);} return rows;
}
function importCSV(file){
  var fr=new FileReader(); fr.onload=function(){
    var rows=parseCSV(String(fr.result).replace(/^\ufeff/,"")); var h=rows.shift()||[];
    var ix={}; h.forEach(function(n,i){ix[n.trim()]=i;});
    if(!("item_id" in ix)||!("decision" in ix)){alert("Not a ratings CSV (needs item_id and decision columns).");return;}
    var valid={}; ITEMS.forEach(function(it){valid[it.item_id]=1;});
    var n=0,bad=0; rows.forEach(function(r){if(r.length<2) return; var id=parseInt(r[ix.item_id],10);
      if(!valid[id]){bad++;return;} var d=(r[ix.decision]||"").trim().toUpperCase();
      if(d!==""&&d!=="1"&&d!=="0"&&d!=="U"){bad++;return;}
      state[id]={d:d,b:(r[ix.body_boundary_flag]||"").trim()==="1"?1:0,n:ix.note!=null?(r[ix.note]||""):"",t:ix.timestamp!=null?(r[ix.timestamp]||""):""}; n++;});
    pos=firstOpen(); save(); render(); alert("Imported "+n+" rows"+(bad?(", skipped "+bad+" invalid"):"")+".");
  }; fr.readAsText(file);
}

function mdToHtml(md){
  function esc(s){return s.replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");}
  function inline(s){return esc(s).replace(/\*\*(.+?)\*\*/g,"<strong>$1</strong>").replace(/`([^`]+)`/g,"<code>$1</code>")
    .replace(/\[([^\]]+)\]\([^)]+\)/g,"$1");}
  var out=[],list=null,para=[];
  function flushP(){if(para.length){out.push("<p>"+inline(para.join(" "))+"</p>");para=[];}}
  function flushL(){if(list){out.push("</"+list+">");list=null;}}
  md.split(/\r?\n/).forEach(function(line){var m;
    if(/^\s*$/.test(line)){flushP();flushL();return;}
    if((m=line.match(/^(#{1,4})\s+(.*)$/))){flushP();flushL();out.push("<h"+m[1].length+">"+inline(m[2])+"</h"+m[1].length+">");return;}
    if((m=line.match(/^\s*[-*]\s+(.*)$/))){flushP(); if(list!=="ul"){flushL();out.push("<ul>");list="ul";} out.push("<li>"+inline(m[1])+"</li>");return;}
    if((m=line.match(/^\s*\d+\.\s+(.*)$/))){flushP(); if(list!=="ol"){flushL();out.push("<ol>");list="ol";} out.push("<li>"+inline(m[1])+"</li>");return;}
    para.push(line.trim());});
  flushP();flushL(); return out.join("\n");
}

function startAs(init){rater=init.toUpperCase().replace(/[^A-Z0-9]/g,""); if(!rater) return;
  lsSet(PREFIX+"current",rater); $("login").classList.add("hidden"); $("app").classList.remove("hidden");
  $("who").textContent="Rater: "+rater; load(); render();}
function showLogin(){$("app").classList.add("hidden"); $("login").classList.remove("hidden"); $("initials").value=""; $("initials").focus();}

document.addEventListener("keydown",function(e){
  if(e.ctrlKey&&(e.shiftKey||e.altKey)&&(e.key==="A"||e.key==="a"||e.code==="KeyA")){e.preventDefault(); var a=$("admin");
    if(a.style.display==="block"){a.style.display="none";}else{a.style.display="block"; if(rater) a.textContent="item_id "+ITEMS[pos].item_id;} return;}
  if(!rater||$("app").classList.contains("hidden")) return;
  if(document.activeElement===$("note")){
    if(e.key==="Enter"&&!e.shiftKey){e.preventDefault();closeNote(true);}
    else if(e.key==="Escape"){e.preventDefault();closeNote(false);} return;}
  if(e.ctrlKey||e.metaKey||e.altKey) return;
  var k=e.key;
  if(k==="1"){decide("1");} else if(k==="0"){decide("0");} else if(k==="u"||k==="U"){decide("U");}
  else if(k==="b"||k==="B"){toggleB();} else if(k==="n"||k==="N"){e.preventDefault();openNote();}
  else if(k==="ArrowLeft"){go(pos-1);} else if(k==="ArrowRight"||k==="Enter"){go(pos+1);}
  else if(k==="c"||k==="C"){$("codebook").classList.toggle("open");} else return;
  e.preventDefault();
});
$("b1").onclick=function(){decide("1");}; $("b0").onclick=function(){decide("0");}; $("bU").onclick=function(){decide("U");};
$("bB").onclick=toggleB; $("bN").onclick=openNote; $("prev").onclick=function(){go(pos-1);}; $("next").onclick=function(){go(pos+1);};
$("firstOpen").onclick=function(){go(firstOpen());};
$("cbBtn").onclick=function(){$("codebook").classList.toggle("open");};
$("exportBtn").onclick=exportCSV; $("importBtn").onclick=function(){$("importFile").click();};
$("importFile").onchange=function(){if(this.files[0]) importCSV(this.files[0]); this.value="";};
$("switch").onclick=function(){closeNote(true); try{localStorage.removeItem(PREFIX+"current");}catch(e){} rater=null; showLogin();};
$("start").onclick=function(){startAs($("initials").value);};
$("initials").addEventListener("keydown",function(e){if(e.key==="Enter") startAs(this.value);});
$("codebook").innerHTML=mdToHtml(CODEBOOK_MD);
var cur=lsGet(PREFIX+"current"); if(cur) startAs(cur); else showLogin();
</script>
</body>
</html>
"""


def main() -> None:
    sample = pd.read_parquet(SAMPLE).sort_values("item_id")
    items = [{"item_id": int(i), "sentence": str(s)}
             for i, s in zip(sample["item_id"], sample["sentence"])]
    codebook = CODEBOOK.read_text(encoding="utf-8")

    if subprocess.run(["git", "check-ignore", "-q", str(OUT)], cwd=_root).returncode != 0:
        raise SystemExit(f"Refusing to write text to a non-ignored path: {OUT}")
    html = (TEMPLATE.replace("__CODEBOOK__", js_safe_json(codebook))
                    .replace("__ITEMS__", js_safe_json(items)))
    OUT.write_text(html, encoding="utf-8")
    print(f"Wrote {OUT.relative_to(_root)}: {len(items):,} items, {OUT.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
