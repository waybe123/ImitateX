import argparse
import json
import threading

from flask import Flask, request

from .engine import run

app = Flask(__name__)
lock = threading.Lock()


@app.get("/")
def home():
    return """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width"><style>
body{background:#100f0d;color:#fff1de;font:16px Segoe UI,sans-serif;margin:4% 7%}b,h2,button,a{color:#ffa923}header,nav{display:flex;align-items:center;gap:22px;flex-wrap:wrap}header{border-bottom:1px solid #ffa92355;margin-bottom:24px}header b{margin-left:auto;letter-spacing:3px}button,input,select,a{background:#fff1de09;border:1px solid #ffa92366;border-radius:8px;padding:11px 18px;font:inherit}input,select{color:#fff1de;width:95px}option{color:black}button,a{cursor:pointer}button{background:#ffa923;color:#100f0d;font-weight:bold}canvas{width:100%;background:#fff1de06;border-radius:14px}article{overflow:auto}table{width:100%;border-collapse:collapse;text-align:left}td,th{padding:11px;border-bottom:1px solid #fff1de22}th{color:#ffa923}details{margin:20px 0}pre{overflow:auto}</style>
<header><h1>◈ &nbsp; ImitateX</h1><b>LOCAL LAB &nbsp; / &nbsp; 01</b></header>
<nav>Expert episodes <input id=s type=number min=1 max=30 value=5><button id=start>Run experiment</button><select id=historyBox onchange="show(runs[this.value])"></select><a id=save download="report.json">Export JSON</a><span id=statusBox>Ready</span></nav>
<button id=play>Replay DAgger</button><canvas id=cart width=600 height=120 style="height:110px;width:55%;vertical-align:middle"></canvas><h2>CartPole • pole angle over time</h2><p id=legend></p><canvas width=1240 height=310 id=plot></canvas><p id=readout>Move across the plot to inspect values</p><article id=results></article><details><summary>Experiment details</summary><pre id=raw></pre></details>
<script>
let runs=[],ctx=plot.getContext('2d'),colors=['#ffa923','#ec8056','#899de3','#b69566'];
function show(d){
play.onclick=()=>{let i=0,c=cart.getContext("2d"),seq=d.replay["DAgger 2"];clearInterval(window.tick);window.tick=setInterval(()=>{let [x,v,a]=seq[i++][0];x=300+x*90;c.clearRect(0,0,600,120);c.fillStyle=c.strokeStyle="#ffa923";c.fillRect(x-24,92,48,18);c.lineWidth=6;c.beginPath();c.moveTo(x,92);c.lineTo(x+84*Math.sin(a),92-84*Math.cos(a));c.stroke();if(i>=seq.length)clearInterval(window.tick)},20)};play.onclick();raw.textContent=JSON.stringify(d,null,2);save.href=URL.createObjectURL(new Blob([raw.textContent]));statusBox.textContent=d.device;
let t=document.createElement('table');results.replaceChildren(t);for(let row of [Object.keys(d.rows[0]),...d.rows.map(Object.values)]){let tr=t.insertRow();for(let v of row){let c=document.createElement(t.rows.length===1?'th':'td');c.textContent=typeof v==='number'?+v.toFixed(5):v;tr.append(c)}}
ctx.clearRect(0,0,1240,310);legend.replaceChildren();let series=Object.entries(d.plot),all=Object.values(d.plot).flat(),lo=Math.min(...all),hi=Math.max(...all);
series.forEach(([k,v],j)=>{let l=document.createElement('strong');legend.append(l);l.textContent='● '+k+'　';l.style.color=ctx.strokeStyle=colors[j%4];ctx.lineWidth=3;ctx.beginPath();v.forEach((y,x)=>{if(d.heat){ctx.fillStyle='#ffa923';ctx.globalAlpha=Math.sqrt(y/hi);ctx.fillRect(465+x*310/v.length,j*310/v.length,311/v.length,311/v.length);ctx.globalAlpha=1}else ctx.lineTo(82+x*1130/(v.length-1),285-260*(y-lo)/(hi-lo||1))});ctx.stroke();if(d.heat)l.remove()});
ctx.fillStyle='#fff1de';ctx.font='16px Segoe UI';for(let i=0;i<=4;i++)ctx.fillText((hi-(hi-lo)*i/4).toFixed(3),12,30+i*65);
plot.onmousemove=e=>{let x=e.offsetX*1240/plot.clientWidth,y=e.offsetY*310/plot.clientHeight;readout.textContent=series.map(([k,v],j)=>{let i=d.heat?Math.floor((x-465)*v.length/310):Math.round((x-82)*(v.length-1)/1130);return d.heat&&j!==Math.floor(y*v.length/310)?'':k+' ['+i+'] '+(v[i]?.toFixed(5)??'')}).join(' ')}
}
start.onclick=async()=>{start.disabled=true;let t=Date.now(),timer=setInterval(()=>statusBox.textContent='Running • '+Math.floor((Date.now()-t)/1000)+' s',200);try{let r=await fetch('/run',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({size:+s.value})});if(!r.ok)throw Error('Check settings or server log');let d=await r.json();historyBox.add(new Option('Run '+(runs.length+1),runs.length));historyBox.value=runs.length;runs.push(d);show(d)}catch(e){statusBox.textContent=e}finally{clearInterval(timer);start.disabled=false}}
</script>"""


app.json.sort_keys = False


@app.post("/run")
def execute():
    size = request.json["size"]
    if type(size) != int or not 1 <= size <= 200:
        return "Invalid", 400
    if not lock.acquire(False):
        return "Busy", 409
    try:
        return run(size)
    finally:
        lock.release()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "view",
        choices=["gui", "record", "train-bc", "train-dagger", "evaluate", "replay", "compare", "benchmark"],
    )
    parser.add_argument("--size", type=int, default=5)
    args = parser.parse_args()
    if args.view == "gui":
        return app.run(host="127.0.0.1", port=7860)
    if not 1 <= args.size <= 200:
        parser.error("Size outside 1..200")
    d = run(args.size)
    print(json.dumps(d.get(args.view, d), indent=2))


if __name__ == "__main__":
    main()
