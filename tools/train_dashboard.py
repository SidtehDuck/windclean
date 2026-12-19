"""Live training dashboard on localhost.

usage: train_dashboard.py RUN_DIR [PORT=8765]
Serves http://127.0.0.1:PORT : loss curves from RUN_DIR/log.csv, progress/ETA
from config.json, live GPU stats from nvidia-smi, baseline reference lines
from runs/phase1_eval/metrics.json (test spans, so only a rough yardstick).
"""
import csv
import json
import subprocess
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

RUN = Path(sys.argv[1])
PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 8765
BASELINES = Path("runs/phase1_eval/metrics.json")

PAGE = r"""<!doctype html><html><head><meta charset="utf-8"><title>windclean training</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
<style>
:root{--bg:#0f1115;--card:#171a21;--fg:#e6e8ee;--mute:#8a90a0;--acc:#ff8a3d;--acc2:#4cc2ff;--ok:#5bd68a}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.4 system-ui,sans-serif}
main{max-width:1100px;margin:0 auto;padding:20px 16px}
h1{font-size:18px;margin:0 0 4px} .sub{color:var(--mute);margin-bottom:16px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin-bottom:14px}
.k{background:var(--card);border-radius:10px;padding:12px}
.k b{display:block;font-size:22px;font-variant-numeric:tabular-nums} .k span{color:var(--mute);font-size:12px}
.bar{height:8px;background:#262b36;border-radius:4px;overflow:hidden;margin:6px 0 16px}
.bar i{display:block;height:100%;background:var(--acc)}
.card{background:var(--card);border-radius:10px;padding:14px;margin-bottom:14px}
.card h2{font-size:13px;color:var(--mute);margin:0 0 8px;font-weight:600}
.state{display:inline-block;padding:2px 8px;border-radius:99px;font-size:12px;background:#262b36}
.state.run{color:var(--ok)} .state.done{color:var(--acc2)}
</style></head><body><main>
<h1>windclean, stage A <span id="state" class="state">…</span></h1>
<div class="sub" id="run"></div>
<div class="bar"><i id="prog" style="width:0"></i></div>
<div class="grid">
 <div class="k"><span>step</span><b id="step">–</b></div>
 <div class="k"><span>best val</span><b id="best">–</b></div>
 <div class="k"><span>ETA (max steps)</span><b id="eta">–</b></div>
 <div class="k"><span>GPU util / temp</span><b id="gpu">–</b></div>
 <div class="k"><span>VRAM</span><b id="vram">–</b></div>
 <div class="k"><span>since last eval</span><b id="since">–</b></div>
</div>
<div class="card"><h2>Loss (multi-res STFT; lower = closer to the clean mic). Dashed: baselines on test spans</h2><canvas id="loss" height="120"></canvas></div>
<div class="card"><h2>Learning rate</h2><canvas id="lr" height="50"></canvas></div>
<div class="card"><h2>GPU utilisation, last 10 min</h2><canvas id="gpuc" height="50"></canvas></div>
</main><script>
const css=n=>getComputedStyle(document.documentElement).getPropertyValue(n).trim();
Chart.defaults.color=css('--mute');Chart.defaults.borderColor='#262b36';Chart.defaults.animation=false;
const lossC=new Chart(loss,{type:'line',data:{datasets:[]},options:{parsing:false,scales:{x:{type:'linear',title:{display:true,text:'step'}}},plugins:{legend:{labels:{boxWidth:12}}}}});
const lrC=new Chart(lr,{type:'line',data:{datasets:[{label:'lr',data:[],borderColor:css('--acc2'),pointRadius:0}]},options:{parsing:false,scales:{x:{type:'linear'}},plugins:{legend:{display:false}}}});
const gpuC=new Chart(gpuc,{type:'line',data:{datasets:[{label:'util %',data:[],borderColor:css('--ok'),pointRadius:0,fill:false}]},options:{parsing:false,scales:{x:{type:'linear',ticks:{display:false}},y:{min:0,max:100}},plugins:{legend:{display:false}}}});
const gpuHist=[];const fmt=s=>s<0?'–':(s>=3600?Math.floor(s/3600)+'h ':'')+Math.floor(s%3600/60)+'m';
const baseCol={input:'#8a90a0',match_eq:'#c9a227',dfn3:'#d65b5b'};
async function tick(){
 const d=await (await fetch('/data')).json();
 const L=d.log, last=L[L.length-1], max=d.config.steps||1;
 document.getElementById('run').textContent=d.run+' · '+(d.config.batch||'?')+' × 4 s crops · eval every '+d.config.eval_every+' steps';
 const st=document.getElementById('state');st.textContent=d.running?'running':'stopped';st.className='state '+(d.running?'run':'done');
 if(last){
  const best=Math.min(...L.map(r=>r.val));
  step.textContent=last.step+' / '+max; document.getElementById('best').textContent=best.toFixed(3);
  prog.style.width=(100*last.step/max)+'%';
  const rate=last.sec/last.step; eta.textContent=d.running?fmt((max-last.step)*rate):'done';
  since.textContent=fmt(d.now-d.log_mtime);
 }
 const ds=[{label:'train',data:L.map(r=>({x:r.step,y:r.train})),borderColor:css('--acc'),pointRadius:2},
           {label:'val',data:L.map(r=>({x:r.step,y:r.val})),borderColor:css('--acc2'),pointRadius:3}];
 const xs=L.length?[0,Math.max(max,last.step)]:[0,max];
 for(const [k,v] of Object.entries(d.baselines)) ds.push({label:k+' (test)',data:xs.map(x=>({x,y:v})),borderColor:baseCol[k]||'#666',borderDash:[6,4],pointRadius:0,borderWidth:1});
 lossC.data.datasets=ds;lossC.update();
 lrC.data.datasets[0].data=L.map(r=>({x:r.step,y:r.lr}));lrC.update();
 if(d.gpu){gpu.textContent=d.gpu.util+'% / '+d.gpu.temp+'°C';vram.textContent=(d.gpu.mem/1024).toFixed(1)+' / '+(d.gpu.total/1024).toFixed(1)+' GB';
  gpuHist.push({x:d.now,y:d.gpu.util});while(gpuHist.length>300)gpuHist.shift();gpuC.data.datasets[0].data=gpuHist.slice();gpuC.update();}
}
tick();setInterval(tick,2000);
</script></body></html>"""


def gpu_stats():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,temperature.gpu,memory.used,memory.total",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5).stdout
        u, t, m, tot = (float(v) for v in out.strip().split(","))
        return {"util": u, "temp": t, "mem": m, "total": tot}
    except Exception:
        return None


def payload():
    log = []
    p = RUN / "log.csv"
    if p.exists():
        for r in csv.DictReader(open(p)):
            log.append({"step": int(r["step"]), "train": float(r["train_loss"]), "val": float(r["val_mrstft"]),
                        "lr": float(r["lr"]), "sec": float(r["sec"])})
    cfg = json.loads((RUN / "config.json").read_text()) if (RUN / "config.json").exists() else {}
    base = {}
    if BASELINES.exists():
        base = {k: v["mrstft"] for k, v in json.loads(BASELINES.read_text()).items() if k in ("input", "match_eq", "dfn3")}
    running = subprocess.run(["pgrep", "-f", f"windclean.train {RUN}"], capture_output=True).returncode == 0
    return {"run": RUN.name, "config": cfg, "log": log, "baselines": base, "running": running,
            "gpu": gpu_stats(), "now": time.time(), "log_mtime": p.stat().st_mtime if p.exists() else time.time()}


class H(BaseHTTPRequestHandler):
    def do_GET(self):
        body, ctype = (json.dumps(payload()).encode(), "application/json") if self.path == "/data" \
            else (PAGE.encode(), "text/html; charset=utf-8")
        self.send_response(200); self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    print(f"http://127.0.0.1:{PORT}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
