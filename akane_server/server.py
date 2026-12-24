"""HTTP and WSGI interface for AKANE, with a browser playground.

Drop-in replacement for Ruby's `POST /api/recommend` (`anime-ruby-recs` Chrome
extension compatible, including CORS & OPTIONS preflight) plus AKANE controls:
  - 5 media tabs: `Всё / Аниме / Манга / Ранобэ / Ваншоты`
  - `dedup_franchise` (conditional group probabilities)
  - `strict` (pure novel-franchise discovery)
  - `dp_min_novel` (`Ползунок открытий` 0..10 exact constrained-DP floor)
  - `[Новая]` / `[Адаптация]` / `[Франшиза]` item badges + live latency badge
"""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sys
import threading
from time import perf_counter
from urllib.parse import urlparse

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "akane_server"

from .catalog_store import CatalogStore  # noqa: E402
from .numpy_engine import AkaneEngine  # noqa: E402

STOCK_PROFILES: dict[str, list[str]] = {
    "Сёнен-экшен": ["Naruto", "Bleach", "My Hero Academia", "Demon Slayer", "Jujutsu Kaisen", "One Piece"],
    "Психологические / триллеры": ["Death Note", "Monster", "Steins;Gate", "Psycho-Pass", "Code Geass", "Erased"],
    "Исекай-фанат": [
        "Re:Zero",
        "Mushoku Tensei",
        "That Time I Got Reincarnated as a Slime",
        "Overlord",
        "KonoSuba",
        "Shield Hero",
    ],
    "Романтика / драма": [
        "Your Lie in April",
        "Toradora!",
        "Clannad",
        "Anohana",
        "Violet Evergarden",
        "A Silent Voice",
    ],
    "Сэйнэн-манга": ["Berserk", "Vagabond", "Vinland Saga", "Monster", "20th Century Boys"],
    "Спорт": ["Haikyuu!!", "Kuroko no Basket", "Slam Dunk", "Blue Lock", "Ace of Diamond", "Hajime no Ippo"],
}

STOCK_TABS: list[tuple[str, list[str] | None]] = [
    ("Всё", None),
    ("Аниме", ["anime"]),
    ("Манга", ["manga"]),
    ("Ранобэ", ["ranobe"]),
    ("Ваншоты", ["oneshot"]),
]

CORS_HEADERS: tuple[tuple[str, str], ...] = (
    ("Access-Control-Allow-Origin", "*"),
    ("Access-Control-Allow-Methods", "GET, POST, OPTIONS"),
    ("Access-Control-Allow-Headers", "Content-Type, Authorization, X-Requested-With"),
    ("Access-Control-Expose-Headers", "X-Akane-Latency-Ms"),
)

PLAYGROUND_HTML = """<!doctype html><html lang=ru><head><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>AKANE — кросс-доменный рекомендатель</title>
<style>
 :root{color-scheme:dark}
 *{box-sizing:border-box}
 body{font:14px/1.5 system-ui,Segoe UI,Roboto,sans-serif;margin:0;background:#0e1116;color:#e6edf3}
 header{padding:14px 22px;border-bottom:1px solid #222a35;display:flex;align-items:center;gap:12px;flex-wrap:wrap}
 h1{font-size:17px;margin:0;font-weight:700;letter-spacing:.2px}
 h2{font-size:14px;margin:24px 0 10px;color:#c9d1d9}
 .mono{font-family:ui-monospace,Consolas,monospace;font-size:12px;color:#8b949e}
 .pill{font-family:ui-monospace,Consolas,monospace;font-size:11.5px;padding:3px 9px;border-radius:20px;background:#161b22;border:1px solid #30363d;color:#7ee787}
 .wrap{padding:6px 22px 44px;max-width:1220px;margin:0 auto}
 .sub{color:#8b949e;font-size:12.5px}
 .grid{display:grid;gap:16px;grid-template-columns:repeat(auto-fill,minmax(350px,1fr))}
 .card{background:#161b22;border:1px solid #2d333b;border-radius:12px;padding:14px 16px}
 .card h3{font-size:14px;margin:0 0 8px}
 .chips{display:flex;flex-wrap:wrap;gap:5px;margin-bottom:8px}
 .chip{background:#21262d;border:1px solid #30363d;border-radius:20px;padding:2px 9px;font-size:11.5px;color:#adbac7}
 .tabs{display:flex;gap:6px;margin:6px 0 10px;flex-wrap:wrap}
 .tab{background:#21262d;border:1px solid #30363d;border-radius:7px;padding:3px 10px;font-size:12px;cursor:pointer;color:#adbac7;user-select:none}
 .tab.on{background:#1f6feb;border-color:#1f6feb;color:#fff}
 ol{margin:0;padding:0;list-style:none;counter-reset:n}
 li.rec{display:flex;gap:8px;align-items:baseline;padding:6px 0;border-bottom:1px solid #21262d}
 li.rec:before{counter-increment:n;content:counter(n);color:#6e7681;font-size:11px;min-width:16px}
 .ti{flex:1;min-width:0}
 .tr{font-weight:600}.to{color:#8b949e;font-size:12px}
 .badge{font-size:10.5px;padding:1px 6px;border-radius:5px;text-transform:uppercase;white-space:nowrap}
 .anime{background:#10243f;color:#58a6ff}.manga{background:#132b1a;color:#3fb950}
 .ranobe{background:#2a2410;color:#d2a93a}.oneshot{background:#2b1833;color:#d2a8ff}.unknown{background:#21262d;color:#8b949e}
 .gbadge{font-size:10px;padding:1px 6px;border-radius:4px;margin-left:5px;font-weight:500;vertical-align:middle}
 .g-novel{background:#0f2d1e;color:#56d364;border:1px solid #1f5133}
 .g-direct{background:#2d220e;color:#e3b341;border:1px solid #5a4214}
 .g-other{background:#231b38;color:#bc8cff;border:1px solid #43326b}
 .gen{color:#6e7681;font-size:11px}
 .sc{color:#6e7681;font-size:11px;font-variant-numeric:tabular-nums}
 textarea,input[type=text],input[type=number],select{background:#0d1117;color:#e6edf3;border:1px solid #30363d;border-radius:8px;padding:8px 9px;font:inherit}
 textarea{width:100%;min-height:125px;resize:vertical}
 .row{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin:10px 0}
 .slider-box{background:#0d1117;border:1px solid #30363d;border-radius:8px;padding:8px 12px;display:flex;align-items:center;gap:10px;flex:1;min-width:260px}
 .slider-box input[type=range]{flex:1;accent-color:#238636}
 button.go{background:#238636;border:1px solid #2ea043;color:#fff;border-radius:8px;padding:9px 18px;font-weight:600;cursor:pointer}
 button.go:disabled{opacity:.5;cursor:default}
 .pg{display:grid;gap:18px;grid-template-columns:1.05fr 1.25fr}
 @media(max-width:860px){.pg{grid-template-columns:1fr}}
 .warn{color:#d2a93a;font-size:12px}
</style></head><body>
<header>
 <h1>AKANE · Cross-Domain RecSys</h1>
 <span class=mono id=model>загрузка модели…</span>
 <span class=pill id=lat style=margin-left:auto>готов</span>
</header>
<div class=wrap>

 <h2>🎛 Плейграунд</h2>
 <div class=pg>
  <div class=card>
   <div class=sub>История просмотра/чтения — по тайтлу на строку (RU / EN / Romaji / AniList ID / <code>libgroup:manga:...</code>):</div>
   <textarea id=hist>Steins;Gate
Death Note
Code Geass
Re:Zero
Mushoku Tensei
Berserk
Vinland Saga</textarea>
   <div class=row>
    <input id=genres type=text placeholder="жанры через запятую (необяз.) — напр. Thriller, Drama" style=flex:1;min-width:200px>
   </div>
   <div class=sub style=margin:-4px 0 8px>Только история → по вкусу · только жанры → холодный старт · вместе → вкус внутри жанров</div>
   <div class=row>
    <div class=tabs id=pgtabs style=margin:0></div>
   </div>
   <div class=row>
    <label class=sub><input id=dedup type=checkbox checked> Скрыть сиквелы/адаптации (<code>dedup_franchise</code>)</label>
    <label class=sub><input id=strict type=checkbox> Строго новые франшизы (<code>strict</code>)</label>
    <label class=sub><input id=hideunrel type=checkbox checked> Скрывать анонсы (<code>exclude_unreleased</code>)</label>
    <label class=sub><input id=hidejunk type=checkbox checked> Без рекламы и клипов (<code>exclude_junk</code>)</label>
   </div>
   <div class=row>
    <div class=slider-box>
     <span class=sub>Ползунок открытий (DP min novel): <b id=dpval style=color:#56d364>0</b></span>
     <input id=dpnov type=range min=0 max=10 value=0>
    </div>
    <div class=slider-box>
     <span class=sub>Редкие находки (<code>pop_debias</code>): <b id=pdval style=color:#58a6ff>0.00</b></span>
     <input id=popdebias type=range min=0 max=100 step=5 value=0>
    </div>
   </div>
   <div class=row>
    <label class=sub>топ <input id=k type=number value=12 min=1 max=40 style=width:62px></label>
    <button class=go id=go>Рекомендовать</button>
   </div>
   <div id=resolved class=sub></div>
  </div>
  <div class=card><div id=pgout class=sub>Нажми «Рекомендовать».</div></div>
 </div>

 <h2>⭐ Стоковые профили</h2>
 <div class=grid id=stock><div class=sub>считаю примеры…</div></div>
</div>
<script>
const $=id=>document.getElementById(id);
let pgType=null;
const TABS=[['Всё',null],['Аниме',['anime']],['Манга',['manga']],['Ранобэ',['ranobe']],['Ваншоты',['oneshot']]];
function badge(t){return `<span class="badge ${t||'unknown'}">${t||'?'}</span>`;}
function groupBadge(g){
 if(g==='direct')return `<span class="gbadge g-direct">Адаптация</span>`;
 if(g==='other')return `<span class="gbadge g-other">Франшиза</span>`;
 if(g==='novel')return `<span class="gbadge g-novel">Новая</span>`;
 return '';
}
function recLi(r){
 const ru=r.title_ru?`<span class=tr>${r.title_ru}</span> <span class=to>${r.title}</span>`:`<span class=tr>${r.title}</span>`;
 const g=(r.genres||[]).join(' · ');
 const yr=r.year?` · ${r.year}`:'';
 const avg=r.avg?` · ★${r.avg}`:'';
 return `<li class=rec>${badge(r.media_type)}<div class=ti>${ru}${groupBadge(r.group)}<div class=gen>${g}${yr}${avg}</div></div><span class=sc>${Number(r.score).toFixed(2)}</span></li>`;
}

$('dpnov').oninput=()=>$('dpval').textContent=$('dpnov').value;
$('popdebias').oninput=()=>$('pdval').textContent=(parseInt($('popdebias').value)/100).toFixed(2);
$('strict').onchange=()=>{if($('strict').checked){$('dpnov').disabled=true;}else{$('dpnov').disabled=false;}};

async function loadModel(){
 try{
  const m=await(await fetch('/api/model')).json();
  const rss=m.rss_mb?` · RSS ${m.rss_mb} МБ`:'';
  $('model').textContent=`${m.name} · ${m.n_items.toLocaleString()} айтемов · ${m.device}${rss}`;
 }catch(e){}
}

async function loadStock(){
 let data;try{data=await(await fetch('/api/stock')).json();}catch(e){$('stock').textContent='ошибка загрузки примеров';return;}
 const tabNames=TABS.map(x=>x[0]);
 $('stock').innerHTML=data.map((c,i)=>{
  const hist=c.resolved.map(h=>`<span class=chip>${badge(h[1]?h[0]:'')} ${h[1]||h[0]}</span>`).join('');
  const lists=tabNames.map(t=>`<ol class=tablist data-t="${t}" style="display:${t==='Всё'?'block':'none'}">${(c.tabs[t]||[]).map(recLi).join('')}</ol>`).join('');
  return `<div class=card data-i=${i}><h3>${c.name}</h3><div class=chips>${hist}</div>
   <div class=tabs>${tabNames.map(t=>`<span class="tab ${t==='Всё'?'on':''}" data-t="${t}">${t}</span>`).join('')}</div>${lists}</div>`;
 }).join('');
 $('stock').querySelectorAll('.card').forEach(card=>{
  card.querySelectorAll('.tab').forEach(tab=>tab.onclick=()=>{
   const t=tab.dataset.t;
   card.querySelectorAll('.tab').forEach(x=>x.classList.toggle('on',x===tab));
   card.querySelectorAll('.tablist').forEach(o=>o.style.display=(o.dataset.t===t?'block':'none'));
  });
 });
}

function pgTabs(){
 $('pgtabs').innerHTML=TABS.map(([l],i)=>`<span class="tab ${i===0?'on':''}" data-i=${i}>${l}</span>`).join('');
 $('pgtabs').querySelectorAll('.tab').forEach((tab,i)=>tab.onclick=()=>{
  $('pgtabs').querySelectorAll('.tab').forEach(x=>x.classList.toggle('on',x===tab));
  pgType=TABS[i][1];
 });
}

async function run(){
 const history=$('hist').value.split('\\n').map(s=>s.trim()).filter(Boolean);
 const genres=$('genres').value.split(',').map(s=>s.trim()).filter(Boolean);
 const k=parseInt($('k').value)||12;
 const dedup=$('dedup').checked;
 const strict=$('strict').checked;
 const exclude_unreleased=$('hideunrel').checked;
 const exclude_junk=$('hidejunk').checked;
 const dp_min_novel=strict?0:(parseInt($('dpnov').value)||0);
 const pop_debias=(parseInt($('popdebias').value)||0)/100;
 $('go').disabled=true;$('pgout').textContent='считаю рекомендации…';
 const t0=performance.now();
 try{
  const resp=await fetch('/api/recommend',{
   method:'POST',
   headers:{'Content-Type':'application/json'},
   body:JSON.stringify({history,media_types:pgType,top_k:k,genres,dedup_franchise:dedup,strict,dp_min_novel,pop_debias,exclude_unreleased,exclude_junk})
  });
  const srvMs=resp.headers.get('X-Akane-Latency-Ms');
  const rttMs=(performance.now()-t0).toFixed(1);
  const res=await resp.json();
  if(!resp.ok)throw new Error(res.error||resp.statusText);
  $('lat').textContent=srvMs?`⚡ сервер ${srvMs} мс (RTT ${rttMs} мс)`:`⚡ ${rttMs} мс`;
  const seed=res.seeded?' <span style=color:#d2a93a>(холодный старт по жанрам)</span>':'';
  const rh=res.history.map(h=>`<span class=chip>${badge(h[1]?h[0]:'')} ${h[1]||h[0]}</span>`).join('');
  const un=res.unresolved.length?`<div class=warn>не распознано: ${res.unresolved.join(', ')}</div>`:'';
  $('resolved').innerHTML=`распознано (${res.history.length})${seed}: <div class=chips style=margin-top:4px>${rh}</div>${un}`;
  $('pgout').innerHTML=res.recs.length?`<ol>${res.recs.map(recLi).join('')}</ol>`:'<div class=warn>ничего не найдено по заданным фильтрам</div>';
 }catch(e){$('pgout').textContent='ошибка: '+e;}
 $('go').disabled=false;
}
$('go').onclick=run;
pgTabs();loadModel();loadStock();
</script></body></html>"""


class _ServerRuntime:
    """Shared stateful wrapper holding `AkaneEngine` + lazy `/api/stock` cache."""

    def __init__(self, engine: AkaneEngine) -> None:
        self.engine = engine
        self._stock_cache: list[dict] | None = None
        self._stock_lock = threading.Lock()

    def stock_payload(self) -> list[dict]:
        if self._stock_cache is not None:
            return self._stock_cache
        with self._stock_lock:
            if self._stock_cache is None:
                out: list[dict] = []
                for name, hist in STOCK_PROFILES.items():
                    tabs: dict[str, list[dict]] = {}
                    resolved: list = []
                    unresolved: list = []
                    for label, mt in STOCK_TABS:
                        res = self.engine.recommend(hist, media_types=mt, top_k=8, dedup_franchise=True)
                        tabs[label] = res["recs"]
                        resolved = res["history"]
                        unresolved = res["unresolved"]
                    out.append({
                        "name": name,
                        "history": hist,
                        "resolved": resolved,
                        "unresolved": unresolved,
                        "tabs": tabs,
                    })
                self._stock_cache = out
        return self._stock_cache

    def parse_and_recommend(self, raw_body: bytes) -> tuple[dict, float]:
        if not raw_body:
            raw_body = b"{}"
        req = json.loads(raw_body.decode("utf-8"))
        if not isinstance(req, dict):
            raise TypeError("Request body must be a JSON object")

        history = req.get("history")
        if history is None:
            history = []

        raw_top_k = req.get("top_k")
        if isinstance(raw_top_k, bool):
            raise TypeError("top_k must be an integer")
        top_k = int(12 if raw_top_k is None else raw_top_k)

        dedup_raw = req.get("dedup_franchise", True)
        dedup_franchise = True if dedup_raw is None else bool(dedup_raw)
        strict = bool(req.get("strict", False))

        raw_dp_min = req.get("dp_min_novel")
        if isinstance(raw_dp_min, bool):
            raise TypeError("dp_min_novel must be an integer")
        dp_min_novel = None if raw_dp_min is None else int(raw_dp_min)

        raw_dp_max = req.get("dp_max_direct")
        if isinstance(raw_dp_max, bool):
            raise TypeError("dp_max_direct must be an integer")
        dp_max_direct = None if raw_dp_max is None else int(raw_dp_max)

        raw_pop_debias = req.get("pop_debias", 0.0)
        if isinstance(raw_pop_debias, bool):
            raise TypeError("pop_debias must be a number")
        pop_debias = 0.0 if raw_pop_debias is None else float(raw_pop_debias)

        unrel_raw = req.get("exclude_unreleased", True)
        exclude_unreleased = True if unrel_raw is None else bool(unrel_raw)

        junk_raw = req.get("exclude_junk", True)
        exclude_junk = True if junk_raw is None else bool(junk_raw)

        t0 = perf_counter()
        res = self.engine.recommend(
            history,
            media_types=req.get("media_types") or None,
            top_k=top_k,
            genres=req.get("genres") or None,
            dedup_franchise=dedup_franchise,
            strict=strict,
            dp_min_novel=dp_min_novel,
            dp_max_direct=dp_max_direct,
            pop_debias=pop_debias,
            exclude_unreleased=exclude_unreleased,
            exclude_junk=exclude_junk,
        )
        ms = (perf_counter() - t0) * 1000.0
        return res, ms


def create_wsgi_app(engine: AkaneEngine):
    """Create a PEP 3333 WSGI application for `gunicorn` / `waitress` / in-process testing."""
    rt = _ServerRuntime(engine)
    html_bytes = PLAYGROUND_HTML.encode("utf-8")

    def application(environ, start_response):
        method = environ.get("REQUEST_METHOD", "GET").upper()
        path = environ.get("PATH_INFO", "/") or "/"

        if method == "OPTIONS":
            headers = [("Content-Length", "0"), *CORS_HEADERS]
            start_response("204 No Content", headers)
            return [b""]

        if method == "GET":
            if path in ("/", "/index.html"):
                headers = [
                    ("Content-Type", "text/html; charset=utf-8"),
                    ("Content-Length", str(len(html_bytes))),
                    *CORS_HEADERS,
                ]
                start_response("200 OK", headers)
                return [html_bytes]
            if path == "/health":
                body = json.dumps({
                    "status": "ok",
                    "model": engine.model_name,
                    "n_items": engine.n_items,
                    "seeds": engine.n_seeds,
                    "device": str(engine.device),
                    "backend": getattr(engine, "backend", "torch"),
                }, ensure_ascii=False).encode("utf-8")
                headers = [
                    ("Content-Type", "application/json; charset=utf-8"),
                    ("Content-Length", str(len(body))),
                    *CORS_HEADERS,
                ]
                start_response("200 OK", headers)
                return [body]
            if path == "/api/model":
                body = json.dumps(engine.model_info(), ensure_ascii=False).encode("utf-8")
                headers = [
                    ("Content-Type", "application/json; charset=utf-8"),
                    ("Content-Length", str(len(body))),
                    *CORS_HEADERS,
                ]
                start_response("200 OK", headers)
                return [body]
            if path == "/api/stock":
                body = json.dumps(rt.stock_payload(), ensure_ascii=False).encode("utf-8")
                headers = [
                    ("Content-Type", "application/json; charset=utf-8"),
                    ("Content-Length", str(len(body))),
                    *CORS_HEADERS,
                ]
                start_response("200 OK", headers)
                return [body]

        if method == "POST" and path == "/api/recommend":
            try:
                content_len = int(environ.get("CONTENT_LENGTH") or 0)
                raw = environ["wsgi.input"].read(content_len) if content_len > 0 else b"{}"
                res, ms = rt.parse_and_recommend(raw)
                body = json.dumps(res, ensure_ascii=False).encode("utf-8")
                headers = [
                    ("Content-Type", "application/json; charset=utf-8"),
                    ("Content-Length", str(len(body))),
                    ("X-Akane-Latency-Ms", f"{ms:.2f}"),
                    *CORS_HEADERS,
                ]
                start_response("200 OK", headers)
                return [body]
            except Exception as exc:
                err = json.dumps({"error": str(exc)}, ensure_ascii=False).encode("utf-8")
                headers = [
                    ("Content-Type", "application/json; charset=utf-8"),
                    ("Content-Length", str(len(err))),
                    *CORS_HEADERS,
                ]
                start_response("400 Bad Request", headers)
                return [err]

        err = json.dumps({"error": f"Unknown route: {method} {path}"}).encode("utf-8")
        headers = [
            ("Content-Type", "application/json; charset=utf-8"),
            ("Content-Length", str(len(err))),
            *CORS_HEADERS,
        ]
        start_response("404 Not Found", headers)
        return [err]

    return application


def make_http_handler(engine: AkaneEngine, quiet: bool = False):
    """Build a `BaseHTTPRequestHandler` class backed by `engine`."""
    rt = _ServerRuntime(engine)
    html_bytes = PLAYGROUND_HTML.encode("utf-8")

    class AkaneHTTPHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _send(
            self,
            code: int,
            body: bytes,
            ctype: str = "application/json; charset=utf-8",
            extra_headers: tuple[tuple[str, str], ...] = (),
        ) -> None:
            self.send_response(code)
            if body or code != 204:
                self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            for hk, hv in CORS_HEADERS:
                self.send_header(hk, hv)
            for hk, hv in extra_headers:
                self.send_header(hk, hv)
            self.end_headers()
            if body:
                self.wfile.write(body)

        def do_OPTIONS(self) -> None:
            self._send(204, b"")

        def do_GET(self) -> None:
            path = urlparse(self.path).path or "/"
            if path in ("/", "/index.html"):
                self._send(200, html_bytes, "text/html; charset=utf-8")
            elif path == "/health":
                payload = {
                    "status": "ok",
                    "model": engine.model_name,
                    "n_items": engine.n_items,
                    "seeds": engine.n_seeds,
                    "device": str(engine.device),
                    "backend": getattr(engine, "backend", "torch"),
                }
                self._send(200, json.dumps(payload, ensure_ascii=False).encode("utf-8"))
            elif path == "/api/model":
                self._send(200, json.dumps(engine.model_info(), ensure_ascii=False).encode("utf-8"))
            elif path == "/api/stock":
                self._send(200, json.dumps(rt.stock_payload(), ensure_ascii=False).encode("utf-8"))
            else:
                self._send(404, json.dumps({"error": "Not found"}).encode("utf-8"))

        def do_POST(self) -> None:
            path = urlparse(self.path).path or "/"
            if path != "/api/recommend":
                self._send(404, json.dumps({"error": "Not found"}).encode("utf-8"))
                return
            try:
                n = int(self.headers.get("Content-Length") or 0)
                raw = self.rfile.read(n) if n > 0 else b"{}"
                res, ms = rt.parse_and_recommend(raw)
                body = json.dumps(res, ensure_ascii=False).encode("utf-8")
                self._send(200, body, extra_headers=(("X-Akane-Latency-Ms", f"{ms:.2f}"),))
            except Exception as exc:
                self._send(400, json.dumps({"error": str(exc)}, ensure_ascii=False).encode("utf-8"))

        def log_message(self, fmt: str, *args) -> None:
            if not quiet:
                super().log_message(fmt, *args)

    return AkaneHTTPHandler


def _resolve_default_paths(
    bundle_arg: str | None,
    data_root_arg: str | None,
    cache_arg: str | None,
) -> tuple[Path, Path | None, Path | None, Path | None]:
    # Load only the files supplied by the caller. Never pick up unrelated models
    # or untrusted pickle caches from a machine-specific directory.
    bundle = bundle_arg or os.environ.get("AKANE_BUNDLE")
    if not bundle:
        raise ValueError("Provide --bundle or AKANE_BUNDLE. Run python -m akane_server.demo for a model-free example.")
    bundle_path = Path(bundle)
    if not bundle_path.exists():
        raise FileNotFoundError(f"Missing bundle: {bundle_path}")
    data_root = data_root_arg or os.environ.get("AKANE_DATA_ROOT")
    cache_arg = cache_arg or os.environ.get("AKANE_CATALOG_CACHE")
    cache_path = Path(cache_arg) if cache_arg else None
    if data_root:
        base = Path(data_root)
        return bundle_path, base / "catalog.jsonl", base / "relations.jsonl", cache_path
    if cache_path is None or not cache_path.is_file():
        raise ValueError("Provide --data-root or an existing --catalog-cache.")
    return bundle_path, None, None, cache_path


def build_engine_from_args(args: argparse.Namespace) -> AkaneEngine:
    backend = getattr(args, "backend", "auto")
    bundle_path, cat_jsonl, rel_jsonl, cache_path = _resolve_default_paths(
        args.bundle, args.data_root, args.catalog_cache
    )
    store = CatalogStore.load(
        catalog_jsonl=cat_jsonl,
        relations_jsonl=rel_jsonl,
        cache_path=cache_path,
        save_cache=not args.no_save_cache,
    )
    return AkaneEngine(
        bundle_path,
        store,
        backend=backend,
        device=args.device,
        max_seeds=args.max_seeds,
        cpu_threads=args.threads,
        dp_min_novel=args.dp_min_novel,
    )


def run_server(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        prog="python -m akane_server",
        description="Self-contained AKANE-v2 HTTP recommendation server + Playground.",
    )
    ap.add_argument("--host", default=os.environ.get("AKANE_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("AKANE_PORT", "8002")))
    ap.add_argument("--bundle", default=None, help="Path to NumPy bundle directory or .pt serving bundle")
    ap.add_argument(
        "--backend",
        choices=("auto", "numpy", "torch"),
        default=os.environ.get("AKANE_BACKEND", "auto"),
        help="Inference backend: auto (default) | numpy (zero torch!) | torch",
    )
    ap.add_argument("--data-root", default=None, help="Directory containing catalog.jsonl & relations.jsonl")
    ap.add_argument("--catalog-cache", default=None, help="Path to compact catalog_slim.pkl cache")
    ap.add_argument("--no-save-cache", action="store_true", help="Do not write catalog_slim.pkl on cold start")
    ap.add_argument("--device", default=os.environ.get("AKANE_DEVICE", "auto"), help="auto | cpu | cuda")
    ap.add_argument("--max-seeds", type=int, default=None, help="Optional cap on ensemble seeds (e.g. 1)")
    ap.add_argument("--threads", type=int, default=int(os.environ.get("AKANE_THREADS", "4")), help="CPU threads")
    ap.add_argument("--dp-min-novel", type=int, default=0, help="Default constrained-DP novel floor")
    ap.add_argument("--quiet", action="store_true", help="Suppress per-request access logs")
    args = ap.parse_args(argv)

    t0 = perf_counter()
    try:
        engine = build_engine_from_args(args)
    except (ValueError, FileNotFoundError) as exc:
        ap.error(str(exc))
    boot_s = perf_counter() - t0
    info = engine.model_info()
    cache_tag = "cached" if info["catalog_cached"] else "built-from-jsonl"
    print(
        f"[akane_server] loaded {info['name']} | {info['n_items']:,} items | "
        f"backend={info.get('backend', 'torch')} | device={info['device']} | catalog={cache_tag} | "
        f"RSS={info['rss_mb']} MB | boot={boot_s:.2f}s",
        flush=True,
    )
    print(f"[akane_server] listening on http://{args.host}:{args.port}/", flush=True)

    httpd = ThreadingHTTPServer((args.host, args.port), make_http_handler(engine, quiet=args.quiet))
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[akane_server] shutting down.", flush=True)
    finally:
        httpd.server_close()


if __name__ == "__main__":
    run_server()
