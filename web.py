"""Interface web de démo : on discute avec l'agent dans le navigateur.

    python3 web.py                       # http://localhost:8080
    python3 web.py --today 2026-10-01 --port 8080
    ATLAS_URL=http://localhost:8000 python3 web.py    # réponses formulées par Atlas-Chat
    python3 web.py --no-atlas            # réponses du code uniquement

Sur la VM (accès SSH) : depuis TON PC
    ssh -L 8080:localhost:8080 user@vm      puis ouvrir http://localhost:8080

Aucune dépendance : seulement la bibliothèque standard Python.
Chaque onglet du navigateur = un client (session séparée).
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import uuid
from datetime import date
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.append(str(ROOT / "banking_data"))  # en DERNIER : banking_data/agent ne doit pas masquer agent/

from app import LOG_CANDIDATES, clean_start  # noqa: E402
from agent.responder import Agent  # noqa: E402

FIELDS = ["full_name", "cin", "phone", "incident_type", "incident_date",
          "amount_mad", "card_last4", "city"]

AGENTS: dict[str, Agent] = {}
LOCK = threading.Lock()
CONFIG = {"today": date.today().isoformat(), "use_atlas": True}
SHARED = {"atlas": None}     # Atlas local chargé une fois au démarrage


def get_agent(sid: str) -> Agent:
    if sid not in AGENTS:
        AGENTS[sid] = Agent(today=CONFIG["today"], use_atlas=CONFIG["use_atlas"],
                            responder=SHARED["atlas"])
    return AGENTS[sid]


def read_log() -> list[dict]:
    for p in LOG_CANDIDATES:
        if p.exists():
            out = []
            for line in p.read_text(encoding="utf-8").splitlines():
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
            return out
    return []


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # console propre
        pass

    def _send(self, code: int, body, ctype="application/json; charset=utf-8"):
        data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _json(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        try:
            return json.loads(self.rfile.read(n) or b"{}")
        except json.JSONDecodeError:
            return {}

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
        elif self.path == "/api/info":
            atlas = None
            if CONFIG["use_atlas"]:
                from agent.responder import AtlasResponder
                r = AtlasResponder.from_env()
                atlas = (r.url or r.model) if r else None
            self._send(200, {"today": CONFIG["today"], "atlas": atlas, "fields": FIELDS,
                             "darijabert": CONFIG.get("darijabert")})
        elif self.path == "/api/log":
            self._send(200, {"log": read_log()})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        body = self._json()
        sid = str(body.get("session") or "")[:64] or uuid.uuid4().hex
        if self.path == "/api/chat":
            msg = str(body.get("message") or "").strip()[:2000]
            if not msg:
                return self._send(400, {"error": "message vide"})
            try:
                with LOCK:  # bank_tools écrit dans un fichier : une requête à la fois
                    out = get_agent(sid).step(msg)
            except Exception as e:  # on montre l'erreur dans l'interface au lieu de planter
                return self._send(500, {"error": f"{type(e).__name__}: {e}"})
            self._send(200, {"session": sid, **out})
        elif self.path == "/api/reset":
            with LOCK:
                if body.get("db"):
                    clean_start()
                get_agent(sid).reset()
            self._send(200, {"session": sid, "ok": True})
        else:
            self._send(404, {"error": "not found"})


PAGE = r"""<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Agent incidents bancaires</title>
<style>
  :root{--bg:#f4f5f7;--card:#fff;--ink:#1d2330;--muted:#6b7280;--line:#e5e7eb;
        --brand:#0f5c4c;--brand2:#e7f3ef;--warn:#b45309;--warn2:#fef3c7;--bad:#b91c1c;--bad2:#fee2e2;--ok:#15803d;--ok2:#dcfce7}
  *{box-sizing:border-box} body{margin:0;font:15px/1.45 system-ui,-apple-system,"Segoe UI",Roboto,"Noto Sans Arabic",sans-serif;background:var(--bg);color:var(--ink)}
  header{display:flex;align-items:center;gap:12px;padding:12px 20px;background:var(--brand);color:#fff}
  header h1{font-size:17px;margin:0;font-weight:600} header .meta{margin-left:auto;font-size:12.5px;opacity:.85}
  header button{background:rgba(255,255,255,.15);color:#fff;border:1px solid rgba(255,255,255,.3);border-radius:8px;padding:6px 10px;cursor:pointer;font-size:13px}
  header button:hover{background:rgba(255,255,255,.25)}
  main{display:grid;grid-template-columns:minmax(0,1fr) 360px;gap:16px;padding:16px;height:calc(100vh - 56px)}
  @media (max-width:900px){main{grid-template-columns:1fr;height:auto}}
  .panel{background:var(--card);border:1px solid var(--line);border-radius:12px;display:flex;flex-direction:column;min-height:0}
  #chat{flex:1;overflow:auto;padding:18px;display:flex;flex-direction:column;gap:10px}
  .msg{max-width:78%;padding:9px 13px;border-radius:14px;white-space:pre-wrap;word-wrap:break-word}
  .user{align-self:flex-end;background:var(--brand);color:#fff;border-bottom-right-radius:4px}
  .bot{align-self:flex-start;background:var(--brand2);border-bottom-left-radius:4px}
  .bot.err{background:var(--bad2);color:var(--bad)}
  .tools{align-self:flex-start;font:12px/1.5 ui-monospace,Consolas,monospace;color:var(--muted);background:#fafafa;border:1px dashed var(--line);border-radius:8px;padding:6px 10px;max-width:90%}
  .tools .okc{color:var(--ok)} .tools .bad{color:var(--bad)}
  .hint{color:var(--muted);text-align:center;margin:auto;max-width:420px}
  .hint b{color:var(--ink)} .chips{display:flex;flex-wrap:wrap;gap:6px;justify-content:center;margin-top:10px}
  .chip{border:1px solid var(--line);background:#fff;border-radius:999px;padding:5px 10px;cursor:pointer;font-size:13px}
  .chip:hover{border-color:var(--brand);color:var(--brand)}
  form{display:flex;gap:8px;padding:12px;border-top:1px solid var(--line)}
  #inp{flex:1;padding:10px 12px;border:1px solid var(--line);border-radius:10px;font:inherit;resize:none;height:44px}
  #inp:focus{outline:2px solid var(--brand);border-color:transparent}
  form button{background:var(--brand);color:#fff;border:0;border-radius:10px;padding:0 18px;font:inherit;cursor:pointer}
  form button:disabled{opacity:.5;cursor:default}
  aside{padding:14px 16px;overflow:auto}
  aside h2{font-size:12px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted);margin:14px 0 8px}
  aside h2:first-child{margin-top:0}
  .status{display:inline-block;padding:4px 10px;border-radius:999px;font-weight:600;font-size:13px;background:#eef0f3;color:var(--muted)}
  .status.complete{background:var(--ok2);color:var(--ok)} .status.needs_clarification{background:var(--warn2);color:var(--warn)}
  .status.out_of_scope{background:var(--bad2);color:var(--bad)}
  table{width:100%;border-collapse:collapse;font-size:13.5px}
  td{padding:6px 4px;border-bottom:1px solid var(--line);vertical-align:top}
  td.k{color:var(--muted);width:42%;font-family:ui-monospace,Consolas,monospace;font-size:12.5px}
  td.v{font-weight:500;word-break:break-word} tr.miss td.v{color:var(--warn)} tr.na td{opacity:.45}
  .ids{display:flex;flex-direction:column;gap:6px}
  .id{font:600 14px ui-monospace,Consolas,monospace;padding:6px 10px;border-radius:8px;background:var(--ok2);color:var(--ok)}
  .id.esc{background:var(--warn2);color:var(--warn)}
  pre{margin:0;font:11.5px/1.45 ui-monospace,Consolas,monospace;background:#fafafa;border:1px solid var(--line);border-radius:8px;padding:8px;white-space:pre-wrap;word-break:break-word;max-height:260px;overflow:auto}
  .muted{color:var(--muted);font-size:13px}
</style>
</head>
<body>
<header>
  <h1>Agent incidents bancaires</h1>
  <span class="meta" id="meta">…</span>
  <button id="newBtn" title="Nouveau client + base réinitialisée">Nouveau client</button>
</header>
<main>
  <section class="panel">
    <div id="chat">
      <div class="hint" id="hint">
        <b>Écris comme un client</b> — darija (arabizi ou arabe) ou français.<br>
        L'agent pose une question à la fois jusqu'à avoir toutes les informations, puis agit.
        <div class="chips">
          <span class="chip">salam, ana othmane taht leya la carte</span>
          <span class="chip">كريساوني فالبطاقة البارح</span>
          <span class="chip">J'ai fait un virement de 1500 DH qui n'est jamais arrivé</span>
        </div>
      </div>
    </div>
    <form id="f">
      <textarea id="inp" placeholder="Ton message… (Entrée pour envoyer)" dir="auto" autofocus></textarea>
      <button id="send">Envoyer</button>
    </form>
  </section>
  <aside class="panel">
    <h2>Statut</h2>
    <div><span class="status" id="status">—</span></div>
    <h2>Identité</h2>
    <div><span class="status" id="identity">non vérifiée</span></div>
    <h2>Champs extraits</h2>
    <table id="fields"></table>
    <h2>Résultat</h2>
    <div class="ids" id="ids"><span class="muted">Aucune action pour l'instant.</span></div>
    <h2>actions_log.jsonl</h2>
    <pre id="log">(vide)</pre>
  </aside>
</main>
<script>
const $ = s => document.querySelector(s);
let session = sessionStorage.getItem("sid") || (crypto.randomUUID ? crypto.randomUUID() : String(Math.random()).slice(2));
sessionStorage.setItem("sid", session);
let FIELDS = ["full_name","cin","phone","incident_type","incident_date","amount_mad","card_last4","city"];
let lastState = null;

function esc(s){return String(s).replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]))}
let anchor = null;   // les appels d'outils s'affichent AVANT la réponse de l'agent
function add(cls, html){ $("#hint")?.remove(); const d=document.createElement("div"); d.className=cls; d.innerHTML=html; d.dir="auto";
  if(anchor && cls==="tools") $("#chat").insertBefore(d, anchor); else $("#chat").appendChild(d);
  $("#chat").scrollTop=1e9; return d; }

function renderState(st){
  lastState = st;
  const s = $("#status"); s.textContent = st ? st.status : "—"; s.className = "status " + (st ? st.status : "");
  const miss = new Set(st ? st.missing : []);
  $("#fields").innerHTML = FIELDS.map(k=>{
    const v = st && st.fields ? st.fields[k] : null;
    const cls = v!=null ? "" : (miss.has(k) ? "miss" : "na");
    const shown = v!=null ? esc(v) : (miss.has(k) ? "manquant" : "—");
    return `<tr class="${cls}"><td class="k">${k}</td><td class="v" dir="auto">${shown}</td></tr>`;
  }).join("");
}

const ID_LABEL = {verified:"vérifiée ✓", cin_not_found:"CIN introuvable", mismatch:"ne correspond pas", card_not_owned:"carte non rattachée"};
function renderIdentity(j){
  const el = $("#identity"); const v = j ? j.identity : null;
  el.textContent = v ? (ID_LABEL[v]||v) : "non vérifiée";
  el.className = "status " + (v==="verified" ? "complete" : (v ? "out_of_scope" : ""));
  if(j && j.verification_call){ const x=j.verification_call, r=x.result||{};
    add("tools", `🔎 vérification d'identité : ${esc(x.tool)}(${(x.args||[]).map(v=>esc(JSON.stringify(v))).join(", ")}) <span class="${r.found?"okc":"bad"}">→ ${r.found?"client trouvé":"introuvable"}</span>`); }
}

function renderAction(a){
  if(!a) return;
  const lines = (a.actions||[]).map(x=>{
    const r = x.result||{}; const ok = r.ok ?? r.found;
    return `⚙ ${esc(x.tool)}(${(x.args||[]).map(v=>esc(JSON.stringify(v))).join(", ")}) <span class="${ok===false?"bad":"okc"}">→ ${esc(JSON.stringify(r))}</span>`;
  });
  if(lines.length) add("tools", lines.join("<br>"));
  const ids = [];
  if(a.ticket_id) ids.push(`<span class="id">Ticket ${esc(a.ticket_id)}</span>`);
  if(a.escalation_id) ids.push(`<span class="id esc">Escalade ${esc(a.escalation_id)}</span>`);
  if(ids.length) $("#ids").innerHTML = ids.join("");
}

async function refreshLog(){
  try{ const r = await fetch("/api/log"); const j = await r.json();
    $("#log").textContent = j.log.length ? j.log.map(x=>JSON.stringify(x)).join("\n") : "(vide)"; }catch(e){}
}

async function send(text){
  text = text.trim(); if(!text) return;
  add("msg user", esc(text)); $("#inp").value=""; $("#send").disabled=true;
  const typing = add("msg bot", "…");
  try{
    const r = await fetch("/api/chat",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({session,message:text})});
    const j = await r.json();
    if(!r.ok) throw new Error(j.error||r.status);
    anchor = typing; renderIdentity(j); renderAction(j.action); anchor = null;
    typing.textContent = j.reply; renderState(j.state); refreshLog();
  }catch(e){ typing.className="msg bot err"; typing.textContent = "Erreur : " + e.message; }
  $("#send").disabled=false; $("#inp").focus();
}

$("#f").addEventListener("submit", e=>{e.preventDefault(); send($("#inp").value);});
$("#inp").addEventListener("keydown", e=>{ if(e.key==="Enter" && !e.shiftKey){ e.preventDefault(); send($("#inp").value);} });
document.addEventListener("click", e=>{ if(e.target.classList.contains("chip")) send(e.target.textContent); });
$("#newBtn").addEventListener("click", async ()=>{
  await fetch("/api/reset",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({session,db:true})});
  $("#chat").innerHTML = ""; add("muted", "Nouveau client — base réinitialisée, log vidé.");
  $("#ids").innerHTML = '<span class="muted">Aucune action pour l\'instant.</span>'; renderState(null); renderIdentity(null); refreshLog();
});

fetch("/api/info").then(r=>r.json()).then(j=>{
  FIELDS = j.fields; renderState(null);
  $("#meta").textContent = `today = ${j.today} · DarijaBERT : ${j.darijabert ? "ON" : "OFF (regex)"} · Atlas : ${j.atlas ? "ON ("+j.atlas+")" : "OFF (réponses du code)"}`;
});
renderState(null); refreshLog();
</script>
</body>
</html>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--today", default=date.today().isoformat())
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 pour exposer sur le réseau")
    ap.add_argument("--no-atlas", action="store_true")
    ap.add_argument("--keep-log", action="store_true")
    args = ap.parse_args()
    CONFIG.update(today=args.today, use_atlas=not args.no_atlas)
    if not args.keep_log:
        clean_start()
    # DarijaBERT (incident_type) chargé AVANT le 1er message, sinon le 1er tour est lent
    from agent.extract import get_classifier
    print("Chargement DarijaBERT (incident_type)…")
    CONFIG["darijabert"] = get_classifier() is not None
    print("DarijaBERT :", "ON (regex + prototypes)" if CONFIG["darijabert"] else
          "OFF (pas de models/incident_clf : regex seule)")
    if CONFIG["use_atlas"]:
        from agent.responder import AtlasResponder
        r = AtlasResponder.from_env()
        if r and r.local:
            print(f"Chargement Atlas-Chat ({r.model})…")
            try:
                r.load()
                SHARED["atlas"] = r          # un seul modèle en mémoire pour tous les onglets
                print("Atlas : ON (local)")
            except Exception as e:
                print(f"Atlas : OFF ({type(e).__name__}: {e})")
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Interface : http://localhost:{args.port}   (today={args.today}, Ctrl+C pour arrêter)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
