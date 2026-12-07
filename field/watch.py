"""3D field viewer (matplotlib PNG) + log curves. http://127.0.0.1:PORT/"""
import argparse
import http.server
import io
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HTML = """<!doctype html><html><head><meta charset=utf-8><title>field 3D</title>
<style>body{background:#0b0f14;color:#cfe;font:13px monospace;margin:10px}
img{background:#0f1620;border:1px solid #234;border-radius:6px;display:block}
canvas{background:#0f1620;border:1px solid #234;border-radius:6px;display:block;margin:6px 0}
h1{font-size:15px;color:#7fd}span{color:#9cf}</style></head><body>
<h1>поле — 3D интерференция</h1>
<div id=st>...</div>
<img id=im width=520 height=520 alt="3D field">
<canvas id=c1 width=1100 height=150></canvas>
<canvas id=c2 width=1100 height=110></canvas>
<script>
const $=id=>document.getElementById(id);
function plot(cv,series,logy){
 const x=cv.getContext('2d'),W=cv.width,H=cv.height;x.clearRect(0,0,W,H);
 x.strokeStyle='#234';x.beginPath();x.moveTo(0,H-10);x.lineTo(W,H-10);x.stroke();
 const all=series.flatMap(s=>s.v).filter(v=>isFinite(v));if(!all.length)return;
 let lo=Math.min(...all),hi=Math.max(...all);
 if(logy){lo=Math.log10(Math.max(lo,1e-12));hi=Math.log10(Math.max(hi,1e-12))}
 if(hi-lo<1e-9)hi=lo+1e-9;const n=Math.max(...series.map(s=>s.v.length),2);
 series.forEach(s=>{x.strokeStyle=s.c;x.beginPath();
  s.v.forEach((v,i)=>{const px=i*(W-10)/(n-1)+5,py=H-10-(v-lo)/(hi-lo)*(H-20);
   i?x.lineTo(px,py):x.moveTo(px,py)});x.stroke()})}
async function tick(){
 try{
  const st=await (await fetch('/state.json')).json();
  $('st').innerHTML='round <span>'+(st.round??0)+'</span> | modes <span>'+(st.modes??0)+
   '</span> | births <span>'+(st.births??0)+'</span> | reserve <span>'+((st.reserve??0).toFixed(1))+'</span>';
  $('im').src='/plot.png?t='+Date.now();
 }catch(e){$('st').textContent='ждём state.json'}
 try{
  const t=await (await fetch('/log.csv')).text();
  const rows=t.trim().split('\n').slice(1).map(l=>l.split(','));
  plot($('c1'),[{v:rows.map(r=>+r[2]),c:'#f96'},{v:rows.map(r=>+r[3]),c:'#6cf'}],true);
  plot($('c2'),[{v:rows.map(r=>+r[1]),c:'#7f7'},{v:rows.map(r=>+r[5]),c:'#fd6'}],false);
 }catch(e){}
}
setInterval(tick,2500);tick();
</script></body></html>"""


def render(path):
    if not path.exists():
        return b''
    st = json.loads(path.read_text())
    waves = st.get('waves', [])
    if not waves:
        return b''
    n = 56
    x = np.linspace(-1, 1, n)
    y = np.linspace(-1, 1, n)
    amp = np.zeros((n, n))
    for k, (re, im) in enumerate(waves):
        m = (k * 3) % 7 + 1
        p = (k * 5) % 7 + 1
        s = .85 * re + .527 * im
        amp += s * np.outer(np.sin(p * np.pi * (y + 1) / 2), np.sin(m * np.pi * (x + 1) / 2))
    top = np.abs(amp).max()
    if top > 1e-12:
        amp /= top
    fig = plt.figure(figsize=(5.2, 5.2), facecolor='#0f1620')
    ax = fig.add_subplot(111, projection='3d')
    ax.set_facecolor('#0f1620')
    ax.plot_surface(np.meshgrid(x, y)[0], np.meshgrid(x, y)[1], amp,
                    cmap='viridis', linewidth=0, antialiased=True, rcount=56, ccount=56)
    ax.set_axis_off()
    ax.view_init(elev=32, azim=-58)
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=90, bbox_inches='tight', facecolor='#0f1620')
    plt.close(fig)
    return buf.getvalue()


class H(http.server.BaseHTTPRequestHandler):
    out = Path('results/wave_eternal_3d')

    def do_GET(self):
        if self.path.startswith('/state.json'):
            p = self.out / 'state.json'
            body = p.read_bytes() if p.exists() else b'{}'
            ct = 'application/json'
        elif self.path.startswith('/log.csv'):
            p = self.out / 'log.csv'
            body = p.read_bytes() if p.exists() else b''
            ct = 'text/csv'
        elif self.path.startswith('/plot.png'):
            body = render(self.out / 'state.json')
            ct = 'image/png'
        else:
            body = HTML.encode()
            ct = 'text/html; charset=utf-8'
        self.send_response(200)
        self.send_header('Content-Type', ct)
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', type=int, default=8802)
    ap.add_argument('--output', type=Path, default=Path('results/wave_eternal_3d'))
    args = ap.parse_args()
    H.out = args.output
    s = http.server.ThreadingHTTPServer(('127.0.0.1', args.port), H)
    print(f'http://127.0.0.1:{s.server_port}/  3D | {args.output}', flush=True)
    s.serve_forever()


if __name__ == '__main__':
    main()
