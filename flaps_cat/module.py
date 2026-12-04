"""Lecture-aligned formative CAT. All database calls are server-side."""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import random
import re
import unicodedata
import secrets
import time
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

import numpy as np
import pandas as pd
import streamlit as st
from flaps_cat.scoring import estimate_theta_eap

BANK_DIR = Path(__file__).resolve().parents[1] / "data"
BANK_PATH = BANK_DIR / "course_items_hs26_v3.json"
LEGACY_BANK_PATHS = (BANK_DIR / "course_items_hs26_v2.json", BANK_DIR / "course_items_hs26.json")
N_ITEMS = 20
KEY = "tt_cat_"

def setting(name, default=""):
    try:
        return str(st.secrets.get(name, os.environ.get(name, default)))
    except Exception:
        return os.environ.get(name, default)

def db(table, method="GET", payload=None, params=None, minimal=False, upsert=False):
    url = setting("SUPABASE_URL").strip().rstrip("/") + "/rest/v1/" + table
    key = setting("SUPABASE_SERVER_KEY").strip()
    if not url.startswith("https://") or not key:
        raise RuntimeError("Supabase not configured")
    if params:
        url += "?" + urlencode(params)
    headers = {"apikey": key, "Content-Type": "application/json",
               "Prefer": "return=minimal" if minimal else "return=representation"}
    if upsert:
        headers["Prefer"] += ",resolution=merge-duplicates"
    # Legacy service_role JWTs require Authorization; new sb_secret keys do not.
    if key.startswith("eyJ"):
        headers["Authorization"] = "Bearer " + key
    req = Request(url, data=None if payload is None else json.dumps(payload).encode(),
                  headers=headers, method=method)
    with urlopen(req, timeout=15) as response:
        raw = response.read()
        return json.loads(raw) if raw else []

def read_all(table, params=None):
    result = []
    offset = 0
    while True:
        batch = db(table, params={**(params or {}), "limit": "500", "offset": str(offset)})
        result.extend(batch)
        if len(batch) < 500:
            return result
        offset += len(batch)

def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()

def new_id():
    return str(uuid.uuid4())

def now():
    return datetime.now(timezone.utc).isoformat()

def bank(requested_hash=None):
    for path in (BANK_PATH, *LEGACY_BANK_PATHS) if requested_hash else (BANK_PATH,):
        raw = path.read_bytes()
        bank_hash = hashlib.sha256(raw).hexdigest()
        if requested_hash is None or bank_hash == requested_hash:
            return json.loads(raw), bank_hash
    raise ValueError("Itembank-Version nicht verfügbar")


def equivalent_seen(seen):
    """A revised five-option item is not genuinely unseen after its v1 precursor."""
    prefixes = ("HS26_", "HS26B_", "HS26C_")
    result = set(seen)
    for item_id in seen:
        for prefix in prefixes:
            if item_id.startswith(prefix):
                suffix = item_id[len(prefix):]
                result.update(p + suffix for p in prefixes)
                break
    return result

def version_config(bank_hash, items, version=None):
    if version is None:
        active = db("tt_cat_active_calibrations", params={"bank_hash":"eq."+bank_hash,"select":"version"})
        version = active[0]["version"] if active else setting("TT_CAT_CALIBRATION_VERSION", "expert-v1")
        if version == "baseline-"+bank_hash:
            version = "expert-v1"
    if version == "expert-v1":
        return version, {i["item_id"]: float(i["b_value"]) for i in items}
    rows = db("tt_cat_calibrations", params={"version": "eq."+version, "bank_hash": "eq."+bank_hash})
    if len(rows) != 1:
        raise RuntimeError("Unknown calibration version or changed item bank")
    params = rows[0]["parameters"]
    if set(params) != {i["item_id"] for i in items}:
        raise RuntimeError("Incomplete calibration")
    return version, {k: float(v) for k,v in params.items()}

def estimates(responses):
    # Fixed standard-normal prior provides common scale across rounds.
    return estimate_theta_eap([{"b_value": r["beta"], "correct": r["correct"]} for r in responses],
                              theta_min=-6, theta_max=6, theta_step=.05, prior_sd=1.)

def pick(items, responses, beta, seen, mode, theta, target_count=N_ITEMS, open_ranked=False):
    counts = Counter(int(r["lecture"]) for r in responses)
    used = {r["item_id"] for r in responses}
    cap = target_count // 10
    remaining = [i for i in items if i["item_id"] not in used and counts[i["lecture"]] < cap]
    if mode == "calibration" or (mode == "ranked" and not open_ranked):
        remaining = [i for i in remaining if i["item_id"] not in seen]
    if not remaining:
        raise RuntimeError("No eligible item")
    # Routing covers all lectures before any lecture appears twice.
    least = min(counts[i["lecture"]] for i in remaining)
    pool = [i for i in remaining if counts[i["lecture"]] == least]
    if mode == "calibration":
        return random.choice(pool), "calibration_random"
    fresh = [i for i in pool if i["item_id"] not in seen]
    pool = fresh or pool
    if len(responses) < 10:
        rule = "routing"
        target = random.choice([-1.5, 0., 1.5])
    elif random.random() < .20:
        return random.choice(pool), "exploration"
    else:
        target, rule = theta, "adaptive"
    # In 1PL maximum information corresponds to beta nearest theta.
    top = sorted(pool, key=lambda i: abs(beta[i["item_id"]]-target))[:3]
    return random.choice(top), rule

def session_player():
    return st.session_state.get(KEY+"player")

def clean_nickname(value):
    value = unicodedata.normalize("NFKC", value).strip()
    if not 2 <= len(value) <= 24 or not all(ch.isalnum() or ch in " _-" for ch in value) or not any(ch.isalnum() for ch in value):
        raise ValueError("Nickname: 2–24 Zeichen, Buchstaben/Ziffern, Leerzeichen, _ oder -; keine persönlichen Daten.")
    return value


def login():
    st.subheader("Teilnahme")
    st.caption("Pseudonyme Teilnahme. Keine Namen, E-Mail-Adressen oder Matrikelnummern eingeben. "
               "Antworten, Bearbeitungszeiten und Testwerte werden zur Itemanalyse gespeichert. Aggregierte Statistiken werden im Kurs angezeigt. "
               "Die Rangliste zeigt einen freiwilligen Nickname oder ein automatisch erzeugtes Pseudonym.")
    course = setting("TT_CAT_COURSE_CODE")
    if not course:
        st.warning("Der Kurszugang wurde noch nicht konfiguriert.")
        return
    code = st.text_input("Kurscode", type="password")
    token = st.text_input("Persönlicher Wiederanmeldecode (falls vorhanden)", type="password")
    nickname = st.text_input("Nickname für die Bestenliste (freiwillig)", max_chars=24) if not token else ""
    consent = st.checkbox("Ich habe die Hinweise zur Datenspeicherung gelesen und möchte teilnehmen.")
    if st.button("Teilnehmen / anmelden", disabled=not consent):
        if not hmac.compare_digest(code, course):
            st.error("Kurscode ungültig.")
            return
        if token:
            rows = db("tt_cat_players", params={"token_hash": "eq."+digest(token.strip()), "select": "id,alias"})
            if len(rows) != 1:
                st.error("Wiederanmeldecode ungültig.")
                return
            st.session_state[KEY+"player"] = rows[0]
        else:
            token = secrets.token_urlsafe(32)
            pid = new_id()
            alias = "Psy-"+secrets.token_hex(5).upper()
            try:
                nick = clean_nickname(nickname) if nickname.strip() else None
            except ValueError as exc:
                st.error(str(exc)); return
            db("tt_cat_players", "POST", {"id":pid,"alias":alias,"nickname":nick,"token_hash":digest(token)}, minimal=True)
            st.session_state[KEY+"player"] = {"id":pid,"alias":alias}
            st.session_state[KEY+"recovery"] = token
        st.rerun()

def attempts(player):
    return read_all("tt_cat_attempts", {"player_id":"eq."+player["id"],"order":"started_at.asc,id.asc"})

def responses(attempt_id):
    return read_all("tt_cat_responses", {"attempt_id":"eq."+attempt_id,"order":"position.asc"})

def responses_for_attempts(attempt_ids, select="*", order="attempt_id.asc,position.asc"):
    """Bound URL length and paginate each filtered request deterministically."""
    ids = sorted(set(attempt_ids))
    rows = []
    for offset in range(0, len(ids), 100):
        chunk = ids[offset:offset+100]
        rows.extend(read_all("tt_cat_responses", {
            "attempt_id": "in.(" + ",".join(chunk) + ")",
            "select": select, "order": order,
        }))
    return rows


def previous_items(history, current_id=None):
    prior = [a for a in history if a["id"] != current_id]
    seen = {r["item_id"] for r in responses_for_attempts(
        [a["id"] for a in prior], select="item_id,attempt_id,position")}
    seen.update(a["pending"]["item_id"] for a in prior if a.get("pending"))
    return equivalent_seen(seen)

def ranking(version, round_id, bank_hash, player):
    rows = read_all("tt_cat_attempts", {"version":"eq."+version,"round_id":"eq."+round_id,
                    "bank_hash":"eq."+bank_hash,"mode":"eq.ranked","finished_at":"not.is.null",
                    "select":"id,player_id,score,tt_cat_players(alias,nickname,leaderboard_hidden)","order":"score.desc,player_id.asc,id.asc"})
    st.subheader("Bestenliste – aktuelle Runde")
    st.caption("Bester abgeschlossener Versuch pro Person. Gleiche Itembank, Kalibrierung und Testlänge. Score = 500 + 100 × η (gerundet). "
               "Bei a-priori-Parametern ist der Vergleich vorläufig; keine Prüfungsnote.")
    rows = [r for r in rows if r["score"] is not None and r.get("tt_cat_players") and not r["tt_cat_players"]["leaderboard_hidden"]]
    best = {}
    for r in rows:
        best.setdefault(r["player_id"],r)
    rows = list(best.values())
    ranks = []
    last = None
    rank = 0
    for i,r in enumerate(rows,1):
        if r["score"] != last:
            rank = i
            last = r["score"]
        profile=r["tt_cat_players"]
        label=profile["nickname"] or profile["alias"]
        if profile["nickname"]:
            label += " · "+profile["alias"][-5:]
        ranks.append({"Rang":rank,"Nickname":label,"Score":r["score"],"Du":"✓" if r["player_id"]==player["id"] else ""})
    if ranks:
        st.dataframe(pd.DataFrame(ranks[:50]),hide_index=True,use_container_width=True)
    else:
        st.info("Noch keine abgeschlossenen gewerteten Tests.")
    own = [r["score"] for r in read_all("tt_cat_attempts",{"player_id":"eq."+player["id"],
          "version":"eq."+version,"bank_hash":"eq."+bank_hash,"mode":"eq.ranked","score":"not.is.null",
          "select":"score","order":"score.desc"})]
    if own:
        st.metric("Persönlicher Bestscore auf dieser Skala",max(own))

def run_attempt(attempt, items, bank_hash, player, history):
    version, beta = version_config(bank_hash,items,attempt["version"])
    if attempt["bank_hash"] != bank_hash:
        st.warning("Diese Itembank-Version ist nicht mehr verfügbar.")
        return
    aid = attempt["id"]
    target_count = int(attempt.get("item_count", N_ITEMS))
    rs = responses(aid)
    theta,se = estimates(rs)
    if attempt["mode"]=="practice" or len(rs)==target_count:
        st.metric("Fähigkeit η",f"{theta:.2f}")
        st.caption(f"Posterior-SD = {se:.2f}")
    st.caption(f"{len(rs)}/{target_count} Items · {version}")
    st.progress(min(1.,len(rs)/target_count))
    if len(rs) >= target_count:
        if not attempt["finished_at"]:
            payload={"finished_at":now(),"theta":theta,"se":se,
                     "score":round(500+100*theta) if attempt["mode"]=="ranked" else None,"pending":None}
            db("tt_cat_attempts","PATCH",payload,{"id":"eq."+aid,"finished_at":"is.null"},minimal=True)
        st.success("Test abgeschlossen.")
        if attempt["mode"]=="ranked":
            st.metric("Testscore",round(500+100*theta))
        else:
            st.metric("Richtig beantwortet",f"{sum(r['correct'] for r in rs)}/{len(rs)}")
        byid={i["item_id"]:i for i in items}
        st.dataframe(pd.DataFrame([{"Vorlesung":f"VL {v}","Richtig":sum(r["correct"] for r in rs if r["lecture"]==v),
                                    "Anzahl":sum(r["lecture"]==v for r in rs)} for v in range(1,11)]),hide_index=True)
        if attempt["mode"]!="calibration":
            with st.expander("Lösungen und Begründungen"):
                for r in rs:
                    it=byid[r["item_id"]]
                    st.markdown("**"+it["stem"]+"**")
                    st.write(("Richtig" if r["correct"] else "Falsch")+": "+it["options"][it["correct_key"]])
                    st.caption(it["rationale"])
        else:
            st.caption("Vielen Dank für die Kalibrierungsdaten. Einzelne Lösungen werden in diesem Modus nicht angezeigt.")
        if st.button("Zur Übersicht"):
            st.session_state.pop(KEY+"attempt",None)
            st.rerun()
        return

    if st.button("Test unterbrechen und zur Übersicht",key=KEY+"pause"):
        st.session_state.pop(KEY+"attempt",None)
        st.rerun()
    if attempt["mode"]=="practice" and rs:
        last=rs[-1]; it=next(i for i in items if i["item_id"]==last["item_id"])
        st.info(("Richtig: " if last["correct"] else "Falsch: ")+it["rationale"])
    pending=attempt.get("pending")
    if not pending or pending["position"] != len(rs)+1:
        seen=previous_items(history,aid)
        item,rule=pick(items,rs,beta,seen,attempt["mode"],theta,target_count,attempt["round_id"].endswith("-open-v1"))
        order=list(item["options"]); secrets.SystemRandom().shuffle(order)
        pending={"item_id":item["item_id"],"order":order,"position":len(rs)+1,"rule":rule,"presented_at":now()}
        # Persist the actual item before showing it so a reload cannot redraw it.
        db("tt_cat_attempts","PATCH",{"pending":pending},{"id":"eq."+aid,"finished_at":"is.null"},minimal=True)
        st.rerun()
        return
    it=next(i for i in items if i["item_id"]==pending["item_id"])
    st.caption(f"Vorlesung {it['lecture']}" if attempt["mode"]!="practice" else f"Vorlesung {it['lecture']} · {'Routing' if pending['rule']=='routing' else 'Adaptiv / Erprobung'}")
    st.write(it["stem"])
    choice=st.radio("Eine Antwort auswählen",pending["order"],format_func=lambda k:it["options"][k],
                    index=None,key=KEY+aid+str(pending["position"])+it["item_id"])
    if st.button("Antwort speichern",disabled=choice is None,type="primary",
                 key=f"{KEY}submit_{aid}_{pending['position']}_{it['item_id']}"):
        row={"attempt_id":aid,"item_id":it["item_id"],"position":len(rs)+1,"lecture":it["lecture"],
             "selected_key":choice,"displayed_order":pending["order"],"correct":int(choice==it["correct_key"]),
             "beta":beta[it["item_id"]],"theta_before":theta,"selection_rule":pending["rule"],
             "elapsed_seconds":max(0.,time.time()-datetime.fromisoformat(pending["presented_at"]).timestamp())}
        new_theta,new_se=estimates(rs+[row])
        row.update(theta_after=new_theta,se_after=new_se)
        try:
            db("tt_cat_responses","POST",row,minimal=True)
        except HTTPError as exc:
            if exc.code != 409:
                raise
            # A repeated submit is harmless only if this exact slot already exists.
            saved = db("tt_cat_responses", params={"attempt_id":"eq."+aid,
                "position":"eq."+str(row["position"]), "select":"item_id"})
            if len(saved) != 1 or saved[0]["item_id"] != row["item_id"]:
                raise
            # Keep the first persisted response; never overwrite an answer.
        st.rerun()

@st.fragment(run_every="60s")
def render_calibration_panel(items, bank_hash):
    pw=setting("TT_CAT_ADMIN_CODE")
    entered=st.session_state.get(KEY+"admin","")
    if not pw or not hmac.compare_digest(entered.encode(),pw.encode()):
        return
    from flaps_cat.calibration import calibrate
    st.subheader("Empirische Itemkalibrierung")
    source=st.radio("Kalibrierungsstichprobe",["calibration","ranked"],format_func=lambda v:"Kalibrierungsrunden (empfohlen)" if v=="calibration" else "Erste Wettbewerbsversuche (explorativ)",key=KEY+"cal_source")
    data_key=KEY+"admin_data_"+bank_hash+"_"+source
    calibration_key=KEY+"calibration_"+bank_hash+"_"+source
    st.caption("Automatische Aktualisierung beim Öffnen und alle 60 Sekunden, solange dieser Dozierendenbereich geöffnet und die Sitzung aktiv ist. Nur neue Daten lösen eine Neuschätzung aus. Die aktive Skala bleibt unverändert.")
    st.caption("Erstbearbeitungen im ersten geeigneten Versuch je Person; keine Wiederholungen oder Übungsantworten in der Schätzung. Freigabe frühestens bei 30 Antworten pro Item, mindestens 5 richtige und 5 falsche, verbundenes Design. Diese Mindestwerte sind Pilotregeln, keine Qualitätsgarantie.")
    force=st.button("Jetzt aktualisieren",key=KEY+"cal_refresh")
    ats=read_all("tt_cat_attempts",{"bank_hash":"eq."+bank_hash,
                 "select":"id,player_id,started_at,mode,finished_at,version","order":"started_at.asc,id.asc"})
    ats_byid={a["id"]:a for a in ats}
    rows=[{**r,"player_id":ats_byid[r["attempt_id"]]["player_id"],
                 "mode":ats_byid[r["attempt_id"]]["mode"]} for r in
          responses_for_attempts(ats_byid,
              select="attempt_id,item_id,position,lecture,correct,beta,selected_key,displayed_order,theta_before,theta_after,se_after,elapsed_seconds,selection_rule,answered_at",
              order="answered_at.asc,attempt_id.asc,position.asc")]
    rows.sort(key=lambda r: (r["answered_at"],r["attempt_id"],r["position"]))
    st.session_state[data_key]=rows
    older=read_all("tt_cat_attempts",{"bank_hash":"neq."+bank_hash,"select":"id,player_id"})
    old_byid={a["id"]:a for a in older}
    old_rows=responses_for_attempts(old_byid,select="attempt_id,item_id,answered_at",order="answered_at.asc,attempt_id.asc,position.asc")
    prior=[]
    valid_ids={i["item_id"] for i in items}
    for row in old_rows:
        for eid in equivalent_seen({row["item_id"]}) & valid_ids:
            prior.append({"player_id":old_byid[row["attempt_id"]]["player_id"],"attempt_id":row["attempt_id"],"item_id":eid,"mode":"archived","answered_at":row["answered_at"],"position":0})
    fingerprint=digest(json.dumps(rows+prior,sort_keys=True,separators=(",",":")))
    fingerprint_key=calibration_key+"_fingerprint"
    if force or st.session_state.get(fingerprint_key)!=fingerprint or calibration_key not in st.session_state:
        st.session_state[calibration_key]=calibrate(items,rows+prior,eligible_mode=source)
        st.session_state[fingerprint_key]=fingerprint
        st.session_state[calibration_key+"_updated"]=now()
    st.caption("Letzte Neuschätzung (UTC): "+st.session_state.get(calibration_key+"_updated","–")[:19].replace("T"," "))
    if calibration_key in st.session_state:
        result=st.session_state[calibration_key]
        rows=st.session_state[data_key]
        diagnostics=pd.DataFrame(result["diagnostics"])
        ready=(diagnostics["n"]>=30)&(diagnostics["richtig"]>=5)&(diagnostics["falsch"]>=5)
        cols=st.columns(4)
        cols[0].metric("Antworten (alle Modi)",len(rows))
        cols[1].metric("Items mit Mindestdaten",f"{int(ready.sum())}/{len(items)}")
        cols[2].metric("Kleinste Itemstichprobe",int(diagnostics["n"].min()))
        cols[3].metric("Geeignete Personen",result.get("people",0))
        st.progress(float(ready.mean()))
        diagnostics["Mindestdaten erreicht"]=ready
        st.dataframe(diagnostics,hide_index=True,use_container_width=True)
        st.caption(result["message"])
        st.download_button("Pseudonymisierte Antwortdaten (CSV)",pd.DataFrame(rows).to_csv(index=False).encode(),"tt_cat_responses.csv",key=KEY+"download_rows")
        st.download_button("Itemdiagnostik (CSV)",diagnostics.to_csv(index=False).encode(),"tt_cat_diagnostics.csv",key=KEY+"download_diagnostics")
        if rows:
            counts=pd.DataFrame(rows).groupby(["item_id","selected_key"]).size().unstack(fill_value=0).reindex(columns=list("ABCDE"),fill_value=0)
            with st.expander("Distraktoren: Häufigkeiten aller Modi (inkl. Wiederholungen)"):
                st.dataframe(counts)
        if result.get("provisional_parameters") is not None:
            st.scatter_chart(diagnostics.dropna(subset=["beta_provisional"]),x="beta_expert",y="beta_provisional")
        if result["parameters"] is not None:
            st.download_button("Kandidatenparameter (JSON)",json.dumps(result["parameters"],indent=2),"candidate_beta.json",key=KEY+"download_beta")
            reviewed=st.checkbox("Modellfit, Dimensionalität, lokale Abhängigkeit, DIF, Schätzunsicherheit und Vergleichbarkeit geprüft; Kandidaten zur Pilotierung freigeben.",key=KEY+"review_"+bank_hash+source+st.session_state[calibration_key+"_fingerprint"])
            if st.button("Kandidaten als neue Kalibrierung speichern",disabled=not reviewed,key=KEY+"save_cal"):
                v="pilot-"+uuid.uuid4().hex[:12]
                db("tt_cat_calibrations","POST",{"version":v,"bank_hash":bank_hash,"parameters":result["parameters"],
                    "diagnostics":{"items":result["diagnostics"],"message":result["message"]}},minimal=True)
                st.success("Gespeichert: "+v)


def render_attempt_deletion():
    """Admin only: atomically delete exactly one attempt; FK cascades its responses."""
    pw=setting("TT_CAT_ADMIN_CODE")
    entered=st.session_state.get(KEY+"admin","")
    if not pw or not hmac.compare_digest(entered.encode(),pw.encode()):
        return
    st.subheader("Testdaten löschen")
    st.caption("Für technische Probeläufe oder versehentlich gestartete Tests. Der gewählte Durchlauf samt Antworten und Score wird gelöscht; das Benutzerprofil und andere Durchläufe bleiben erhalten.")
    message=st.session_state.pop(KEY+"delete_message",None)
    if message:
        st.success(message)
    profiles=read_all("tt_cat_players",{"select":"id,alias,nickname","order":"alias.asc"})
    names={p["id"]:(p["nickname"] or p["alias"])+" ("+p["alias"]+")" for p in profiles}
    rows=read_all("tt_cat_attempts",{"select":"id,player_id,mode,started_at,finished_at,item_count,score,version,bank_hash","order":"started_at.desc,id.asc"})
    if not rows:
        st.info("Noch keine Testdurchläufe vorhanden.")
        return
    query=st.text_input("Nach Nickname, Pseudonym oder Test-ID filtern",key=KEY+"delete_filter").strip().casefold()
    labels={"practice":"Üben","ranked":"Wettbewerb","calibration":"Kalibrierung"}
    def label(a):
        return a["started_at"][:19].replace("T"," ")+" UTC · "+names.get(a["player_id"],"Unbekannt")+" · "+labels.get(a["mode"],a["mode"])+" · "+("beendet" if a["finished_at"] else "offen")+" · "+a["id"][:8]
    byid={a["id"]:a for a in rows if not query or query in (label(a)+" "+a["id"]).casefold()}
    if not byid:
        st.info("Keine passenden Durchläufe."); return
    selected=st.selectbox("Testdurchlauf",list(byid),format_func=lambda k:label(byid[k]),key=KEY+"delete_attempt",index=None,placeholder="Durchlauf auswählen")
    if selected is None:
        return
    attempt=byid[selected]
    n=len(responses_for_attempts([selected],select="attempt_id,position"))
    st.write(f"**{n} gespeicherte Antworten** · {attempt['item_count']} vorgesehene Items · Version {attempt['version']}")
    st.warning("Endgültige Löschung dieses Durchlaufs. Bereits gespeicherte bzw. aktivierte Kalibrierungen ändern sich dadurch nicht automatisch; bei Bedarf neu schätzen und aktivieren.")
    confirmed=st.checkbox("Genau diesen Durchlauf und seine Antworten endgültig löschen",key=KEY+"delete_confirm_"+selected)
    if st.button("Testdurchlauf löschen",disabled=not confirmed,key=KEY+"delete_button_"+selected):
        removed=db("tt_cat_attempts","DELETE",params={"id":"eq."+str(uuid.UUID(selected)),"select":"id"})
        if len(removed)!=1 or removed[0]["id"]!=selected:
            st.warning("Der Durchlauf wurde nicht gefunden oder bereits gelöscht.")
            return
        from flaps_cat.live_analysis import load_aggregates
        load_aggregates.clear()
        for k in list(st.session_state.keys()):
            if k.startswith((KEY+"calibration_",KEY+"admin_data_",KEY+"review_")):
                st.session_state.pop(k,None)
        if st.session_state.get(KEY+"attempt")==selected:
            st.session_state.pop(KEY+"attempt",None)
        st.session_state[KEY+"delete_message"]=f"Testdurchlauf und {n} zuvor gezählte Antworten gelöscht."
        st.rerun()


def render_admin(items, bank_hash):
    from flaps_cat.calibration import calibrate
    with st.expander("Dozierendenbereich · Kalibrierung, Moderation und Testdaten",expanded=st.session_state.get(KEY+"environment_v2")=="Dozierendenbereich"):
        pw=setting("TT_CAT_ADMIN_CODE")
        entered=st.text_input("Administrationscode",type="password",key=KEY+"admin")
        if not pw or not hmac.compare_digest(entered.encode(),pw.encode()):
            if entered:
                st.error("Administrationscode ungültig.")
            return
        render_attempt_deletion()
        st.subheader("Bestenliste moderieren")
        profiles=read_all("tt_cat_players",{"select":"id,alias,nickname,leaderboard_hidden","order":"alias.asc"})
        if profiles:
            by_id={p["id"]:p for p in profiles}
            selected=st.selectbox("Eintrag auswählen",list(by_id),format_func=lambda k:(by_id[k]["nickname"] or by_id[k]["alias"])+" · "+by_id[k]["alias"]+(" (ausgeblendet)" if by_id[k]["leaderboard_hidden"] else ""),key=KEY+"moderate_id")
            confirm=st.checkbox("Änderung des gewählten Eintrags bestätigen",key=KEY+"moderate_confirm_"+selected)
            col1,col2=st.columns(2)
            if col1.button("Nickname entfernen und ausblenden",disabled=not confirm,key=KEY+"hide_"+selected):
                db("tt_cat_players","PATCH",{"nickname":None,"leaderboard_hidden":True},{"id":"eq."+selected},minimal=True)
                st.rerun()
            if col2.button("Wieder anzeigen",disabled=not confirm,key=KEY+"unhide_"+selected):
                db("tt_cat_players","PATCH",{"leaderboard_hidden":False},{"id":"eq."+selected},minimal=True)
                st.rerun()
        st.caption("Die Moderation entfernt den Nickname aus dem Profil und blendet den Eintrag aus. Antwortdaten bleiben für die Itemanalyse erhalten.")
        st.divider()
        render_calibration_panel(items, bank_hash)
        st.subheader("Kalibrierung aktivieren")
        versions=read_all("tt_cat_calibrations",{"bank_hash":"eq."+bank_hash,"select":"version,created_at","order":"created_at.desc,version.asc"})
        current,_=version_config(bank_hash,items)
        st.caption("Aktive Version: "+current+". Die Umstellung erzeugt eine separate Bestenliste; offene Tests behalten ihre ursprünglichen Parameter.")
        choices=["expert-v1"]+[v["version"] for v in versions if v["version"]!="expert-v1" and not v["version"].startswith("baseline-")]
        chosen=st.selectbox("Freigegebene Version",choices,index=choices.index(current) if current in choices else 0,key=KEY+"activate_version_"+bank_hash)
        if st.button("Version aktivieren",disabled=chosen==current,key=KEY+"activate_cal"):
            # expert-v1 is represented by no row, or by an explicit saved baseline.
            if chosen=="expert-v1":
                # A unique per-bank baseline record avoids collisions after bank updates.
                baseline="baseline-"+bank_hash
                if not db("tt_cat_calibrations",params={"version":"eq."+baseline,"select":"version"}):
                    db("tt_cat_calibrations","POST",{"version":baseline,"bank_hash":bank_hash,"parameters":{i["item_id"]:float(i["b_value"]) for i in items},"diagnostics":{"message":"Expert baseline"}},minimal=True)
                chosen=baseline
            db("tt_cat_active_calibrations","POST",{"bank_hash":bank_hash,"version":chosen,"updated_at":now()},minimal=True,upsert=True)
            st.rerun()


def render_connected():
    st.subheader("Kursmodus · Adaptives Lernen")
    st.caption("HS 2026 · Lernplattform, keine benotete Prüfung")
    if not setting("SUPABASE_URL") or not setting("SUPABASE_SERVER_KEY"):
        st.warning("Der Kursmodus ist momentan nicht verfügbar. Bitte informiere die Dozierenden.")
        return
    try:
        items,bank_hash=bank()
        version,beta=version_config(bank_hash,items)
        round_id=setting("TT_CAT_ROUND","HS26-Runde-1")+"-"+version+"-"+bank_hash[:8]+"-open-v1"
        player=session_player()
        if not player:
            login()
            return
        profiles=db("tt_cat_players",params={"id":"eq."+player["id"],"select":"id,alias,nickname,leaderboard_hidden"})
        if not profiles:
            st.session_state.pop(KEY+"player",None); st.rerun(); return
        profile=profiles[0]
        st.caption("Dein Nickname: "+(profile["nickname"] or profile["alias"]))
        with st.expander("Nickname bearbeiten"):
            nick=st.text_input("Nickname (keine persönlichen Daten)",value=profile["nickname"] or "",max_chars=24,key=KEY+"nickname_edit")
            if st.button("Nickname speichern",key=KEY+"nickname_save"):
                try:
                    new_nick=clean_nickname(nick) if nick.strip() else None
                except ValueError as exc:
                    st.error(str(exc))
                else:
                    db("tt_cat_players","PATCH",{"nickname":new_nick},{"id":"eq."+player["id"]},minimal=True)
                    st.rerun()
            if profile["leaderboard_hidden"]:
                st.caption("Dein Eintrag ist durch die Administration ausgeblendet.")
        st.caption("Pilotwettbewerb: Die Itembank ist im öffentlichen Quellcode einsehbar. Keine benotete Prüfung.")
        if KEY+"recovery" in st.session_state:
            st.warning("Bitte den persönlichen Wiederanmeldecode sicher speichern. Er wird nur hier angezeigt.")
            st.code(st.session_state[KEY+"recovery"])
            if st.button("Code gespeichert"):
                st.session_state.pop(KEY+"recovery",None); st.rerun()
        if st.button("Abmelden"):
            for k in list(st.session_state.keys()):
                if k.startswith(KEY) and k != KEY+"environment_v2":
                    del st.session_state[k]
            st.rerun()
        history=attempts(player)
        aid=st.session_state.get(KEY+"attempt")
        if aid:
            attempt=next((a for a in history if a["id"]==aid),None)
            if attempt:
                attempt_items, attempt_hash = bank(attempt["bank_hash"])
                if attempt_hash != bank_hash:
                    st.info("Dieser Test wird mit seiner ursprünglichen Itembank abgeschlossen. Neue Tests verwenden die überarbeitete Itembank.")
                run_attempt(attempt,attempt_items,attempt_hash,player,history)
                return
            st.session_state.pop(KEY+"attempt",None)
        st.subheader("Test auswählen")
        names={"practice":"Üben","ranked":"Wettbewerb","calibration":"Kalibrierungsrunde"}
        mode=st.radio("Modus",list(names),format_func=names.get,horizontal=True,key=KEY+"mode_v25")
        descriptions={"practice":f"Alle {len(items)} Items, sofortiges Feedback. Jederzeit pausieren und später fortsetzen.",
                      "ranked":"20 adaptive Items, Lösungen am Schluss. Wiederholen erlaubt; der beste Score zählt.",
                      "calibration":"20 zufällig und nach Vorlesung ausgewählte, bisher unbekannte Items. Kein Lösungsfeedback. Ideal vor dem Üben."}
        st.caption(descriptions[mode])
        opens=[a for a in history if not a["finished_at"]]
        for a in opens:
            if st.button("Fortsetzen · "+names.get(a["mode"],a["mode"])+f" ({a.get('item_count',20)} Items)",key=KEY+"resume_"+a["id"]):
                st.session_state[KEY+"attempt"]=a["id"]; st.rerun()
        active_open=any(a["mode"]==mode and a["bank_hash"]==bank_hash and a["version"]==version and a["round_id"]==round_id for a in opens)
        calibration_open=any(a["mode"]=="calibration" for a in opens)
        calibration_done=any(a["mode"]=="calibration" and a["bank_hash"]==bank_hash for a in history)
        blocked=active_open or calibration_open or (mode=="calibration" and (calibration_done or bool(opens)))
        if mode=="calibration" and calibration_done and not calibration_open:
            st.info("Du hast bereits eine Kalibrierungsrunde für diese Itembank begonnen.")
        if mode=="calibration" and opens and not calibration_open:
            st.info("Bitte zuerst offene Tests abschliessen, bevor du zur Kalibrierung beiträgst.")
        if calibration_open:
            st.info("Bitte die offene Kalibrierungsrunde zuerst fortsetzen.")
        if st.button("Starten",type="primary",disabled=blocked,key=KEY+"start_v25"):
            seen=previous_items(history)
            if mode=="calibration" and any(sum(i["lecture"]==v and i["item_id"] not in seen for i in items)<2 for v in range(1,11)):
                st.warning("Nicht genügend bisher unbekannte Items für eine Kalibrierungsrunde vorhanden.")
            else:
                aid=new_id()
                db("tt_cat_attempts","POST",{"id":aid,"player_id":player["id"],"mode":mode,"version":version,
                    "bank_hash":bank_hash,"round_id":round_id,"item_count":len(items) if mode=="practice" else N_ITEMS},minimal=True)
                st.session_state[KEY+"attempt"]=aid; st.rerun()
        ranking(version,round_id,bank_hash,player)
        render_admin(items,bank_hash)
    except HTTPError as exc:
        # Only disclose the status, never headers, URL parameters or error bodies.
        if exc.code in (401, 403):
            st.error(f"Datenbankzugriff nicht autorisiert (HTTP {exc.code}). Projekt-URL und serverseitigen Secret Key prüfen.")
        elif exc.code == 409:
            st.warning("Die Datenbank meldet einen Konflikt. Bitte den Test über die Übersicht erneut öffnen.")
        else:
            st.error(f"Der Testdienst meldet HTTP {exc.code}. Bitte erneut versuchen.")
    except (URLError, TimeoutError):
        st.error("Die Datenbank ist momentan nicht erreichbar. Bitte Verbindung und Projekt-URL prüfen.")
    except Exception:
        st.error("Der Testdienst ist momentan nicht verfügbar. Bitte erneut versuchen; gespeicherte Antworten bleiben erhalten.")

def render_offline():
    """No database, no persistent records, no shared leaderboard."""
    st.caption("Lokaler Übungsmodus · gesamte Itembank ohne Wiederholung pro Durchlauf; keine dauerhafte Speicherung und keine Bestenliste.")
    items,bank_hash=bank()
    beta={i["item_id"]:float(i["b_value"]) for i in items}
    sk=KEY+"offline_all_"+bank_hash[:12]
    if sk not in st.session_state:
        st.session_state[sk]={"responses":[],"pending":None,"best":None}
    state=st.session_state[sk]
    if st.button("Neue Übungsrunde",key=KEY+"offline_reset"):
        st.session_state[sk]={"responses":[],"pending":None,"best":state["best"]}
        st.rerun()
    rs=state["responses"]
    theta,se=estimates(rs)
    cols=st.columns(3)
    cols[0].metric("Fähigkeit η",f"{theta:.2f}")
    cols[1].metric("Posterior-SD",f"{se:.2f}")
    cols[2].metric("Items",f"{len(rs)}/{len(items)}")
    st.progress(min(1.,len(rs)/len(items)))
    st.caption("Itemparameter sind a priori geschätzt; keine empirisch validierte Skala.")
    if rs:
        last=rs[-1]
        it=next(i for i in items if i["item_id"]==last["item_id"])
        st.info(("Richtig: " if last["correct"] else "Falsch. Richtige Antwort: "+it["options"][it["correct_key"]]+". ")+it["rationale"])
        if st.checkbox("Verlauf der Fähigkeitsschätzung anzeigen",key=KEY+"offline_chart"):
            trace=[estimates(rs[:k]) for k in range(len(rs)+1)]
            st.line_chart(pd.DataFrame({"η":[t for t,s in trace],"Posterior-SD":[s for t,s in trace]}))
    if len(rs)>=len(items):
        score=round(500+100*theta)
        state["best"]=max(score,state["best"] if state["best"] is not None else score)
        st.success("Übungsrunde abgeschlossen.")
        st.metric("Richtig beantwortet",f"{sum(r['correct'] for r in rs)}/{len(rs)}")
        st.dataframe(pd.DataFrame([{"Vorlesung":f"VL {v}","Richtig":sum(r["correct"] for r in rs if r["lecture"]==v),"Anzahl":sum(r["lecture"]==v for r in rs)} for v in range(1,11)]),hide_index=True)
        return
    if state["pending"] is None:
        it,rule=pick(items,rs,beta,set(),"practice",theta,len(items))
        order=list(it["options"]); secrets.SystemRandom().shuffle(order)
        state["pending"]={"item_id":it["item_id"],"rule":rule,"order":order,"nonce":uuid.uuid4().hex}
    pending=state["pending"]
    it=next(i for i in items if i["item_id"]==pending["item_id"])
    st.caption(f"Vorlesung {it['lecture']} · {pending['rule']} · β ≈ {beta[it['item_id']]:.2f}")
    st.write(it["stem"])
    choice=st.radio("Eine Antwort auswählen",pending["order"],format_func=lambda k:it["options"][k],index=None,key=KEY+"local_"+pending["nonce"])
    if st.button("Antwort prüfen",disabled=choice is None,type="primary",key=KEY+"local_submit_"+pending["nonce"]):
        rs.append({"item_id":it["item_id"],"lecture":it["lecture"],"beta":beta[it["item_id"]],"correct":int(choice==it["correct_key"])})
        state["pending"]=None
        st.rerun()

def render():
    st.header("11 · Adaptiver Kompetenztest")
    st.caption(f"Testtheorie HS 2026 · {len(bank()[0])} Übungsitems · 5 Antwortalternativen · freies Üben oder 20 Items im Wettbewerb")
    st.warning("**Wichtige Hinweise zur Nutzung:** Ich habe die Testaufgaben und Lösungserklärungen mit Unterstützung von KI erstellt. Dabei können sich Fehler eingeschlichen haben. Bitte melde mir etwaige Fehler oder Unklarheiten, möglichst mit dem Wortlaut der betreffenden Aufgabe. Die ursprünglichen Itemschwierigkeiten (β) wurden a priori geschätzt. Die Skala ist noch nicht empirisch validiert; Fähigkeitsschätzungen, Schätzunsicherheiten und Wettbewerbsscores sind daher vorläufig zu interpretieren. Die Übungsfragen können hinsichtlich ihres Formats und ihrer Inhalte den Single-Choice-Fragen (SC) der späteren Prüfung ähneln. Die Teilnahme ist nicht prüfungsrelevant. – Robin")
    mode=st.radio("Bereich",["Lokal üben","Kursmodus mit Wettbewerb","Live-Itemanalyse","Dozierendenbereich"],horizontal=True,key=KEY+"environment_v2")
    if mode=="Lokal üben":
        render_offline()
    elif mode=="Kursmodus mit Wettbewerb":
        render_connected()
    elif mode=="Live-Itemanalyse":
        from flaps_cat.live_analysis import render_live_analysis
        render_live_analysis("all")
    else:
        st.subheader("Administration · Kalibrierung, Moderation und Testdaten")
        st.caption("Der Administrationscode genügt; keine Anmeldung als Teilnehmer erforderlich.")
        if not setting("SUPABASE_URL") or not setting("SUPABASE_SERVER_KEY"):
            st.warning("Supabase-Verbindung fehlt.")
            return
        try:
            items,bank_hash=bank()
            render_admin(items,bank_hash)
        except Exception:
            st.error("Der Dozierendenbereich konnte momentan nicht geladen werden. Bitte erneut versuchen.")
