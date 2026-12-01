"""Course-level teaching diagnostics. Raw data never leave the server in this view."""
import math
import hmac
from collections import defaultdict, Counter
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

MIN_N=10
MIN_RIT=20
MIN_DISTRACTORS=20


def aggregate(items, selected, result=None):
    """Return disclosure-limited aggregates, never person/attempt identifiers."""
    grouped=defaultdict(list)
    per_attempt=defaultdict(list)
    for row in selected:
        grouped[row["item_id"]].append(row)
        per_attempt[row["attempt_id"]].append(row)
    # Only fully observed 20-item first-exposure tests: no mixed or partial rest scores.
    rest={}
    for aid, rows in per_attempt.items():
        if len(rows)==20 and len({r["item_id"] for r in rows})==20 and rows[0]["mode"] in ("ranked","calibration"):
            total=sum(int(r["correct"]) for r in rows)
            for r in rows:
                rest[(aid,r["item_id"])]=total-int(r["correct"])
    diag={d["Item"]:d for d in (result or {}).get("diagnostics",[])}
    output=[]
    for item in items:
        item_id=item["item_id"]; rows=grouped[item_id]; n=len(rows)
        record={"Item":item_id,"VL":int(item["lecture"]),"n":None,"p":None,
                "p_lo":None,"p_hi":None,"rit":None,"n_rit":None,
                "beta_expert":float(item["b_value"]),"beta_provisional":None,
                "distractors":None}
        if n>=MIN_N:
            p=sum(int(r["correct"]) for r in rows)/n
            z=1.96; denominator=1+z*z/n
            center=(p+z*z/(2*n))/denominator
            half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/denominator
            record.update(n=n,p=p,p_lo=max(0.,center-half),p_hi=min(1.,center+half))
            record["beta_provisional"]=diag.get(item_id,{}).get("beta_provisional")
            pairs=[(int(r["correct"]),rest[(r["attempt_id"],item_id)]) for r in rows if (r["attempt_id"],item_id) in rest]
            if len(pairs)>=MIN_RIT:
                x,y=np.array(pairs,dtype=float).T
                if x.std()>0 and y.std()>0:
                    record["rit"]=float(np.corrcoef(x,y)[0,1])
                    record["n_rit"]=len(pairs)
            # Sorted frequencies, not stable option IDs or answer text. Suppress sparse nonzero cells.
            counts=Counter(r["selected_key"] for r in rows if not int(r["correct"]))
            if n>=MIN_DISTRACTORS and sum(counts.values())>=10 and all(v>=3 for v in counts.values()) and len(counts)<=4:
                record["distractors"]=sorted(list(counts.values())+[0]*(4-len(counts)),reverse=True)
        output.append(record)
    return output


@st.cache_data(ttl=60,show_spinner=False,max_entries=8)
def load_aggregates(bank_hash, source):
    from flaps_cat.module import bank, read_all, responses_for_attempts, equivalent_seen, version_config
    from flaps_cat.calibration import select_first_responses, calibrate
    items,_=bank(bank_hash)
    ats=read_all("tt_cat_attempts",{"bank_hash":"eq."+bank_hash,
        "select":"id,player_id,mode","order":"id.asc"})
    byid={a["id"]:a for a in ats}
    rows=[{**r,"player_id":byid[r["attempt_id"]]["player_id"],"mode":byid[r["attempt_id"]]["mode"]}
        for r in responses_for_attempts(byid,select="attempt_id,item_id,correct,selected_key,position,answered_at",
        order="answered_at.asc,attempt_id.asc,position.asc")]
    older=read_all("tt_cat_attempts",{"bank_hash":"neq."+bank_hash,"select":"id,player_id","order":"id.asc"})
    old_byid={a["id"]:a for a in older}
    prior=[]
    valid={i["item_id"] for i in items}
    for row in responses_for_attempts(old_byid,select="attempt_id,item_id,answered_at",order="answered_at.asc,attempt_id.asc,position.asc"):
        for eid in equivalent_seen({row["item_id"]})&valid:
            prior.append({"player_id":old_byid[row["attempt_id"]]["player_id"],"attempt_id":row["attempt_id"],
                "item_id":eid,"mode":"archived","answered_at":row["answered_at"],"position":0})
    selected=select_first_responses(items,rows+prior,source)
    result=calibrate(items,rows+prior,eligible_mode=source) if source!="first" else None
    stats=aggregate(items,selected,result)
    version,active=version_config(bank_hash,items)
    for item in stats:
        item["beta_active"]=active[item["Item"]]
    return {"items":stats,"people":len({r["player_id"] for r in selected}),"responses":len(selected),
            "all_responses":len(rows),"version":version,"updated":datetime.now(timezone.utc).isoformat(),
            "status":(result or {}).get("message","Deskriptive Erstbearbeitungen aus allen Modi; keine gemeinsame Modellkalibrierung.")}


def course_access():
    from flaps_cat.module import setting, session_player, digest
    code=setting("TT_CAT_COURSE_CODE")
    if not code:
        st.warning("Der Kurszugang ist nicht eingerichtet.")
        return False
    if session_player() or hmac.compare_digest(st.session_state.get("tt_cat_live_access",""),digest(code)):
        return True
    st.caption("Für die gemeinsamen Statistiken genügt der Kurscode. Kein Teilnehmerprofil erforderlich.")
    entered=st.text_input("Kurscode für Live-Itemanalyse",type="password",key="live_course_code")
    if st.button("Itemstatistiken öffnen",key="live_course_unlock"):
        if hmac.compare_digest(entered.encode(),code.encode()):
            st.session_state["tt_cat_live_access"]=digest(code)
            st.rerun()
        else:
            st.error("Kurscode ungültig.")
    return False


def render_live_analysis(context="all"):
    from flaps_cat.module import bank, setting
    st.subheader("Unser Test · Live-Itemanalyse")
    if not setting("SUPABASE_URL") or not setting("SUPABASE_SERVER_KEY"):
        st.info("Der Datenbankzugang ist noch nicht eingerichtet.")
        return
    if not course_access():
        return
    st.caption("Aggregierte Daten des Kurses · keine Einzelantworten, Namen, Pseudonyme oder Lösungsschlüssel.")
    st.caption("Itemspezifische empirische Werte werden erst ab zehn verschiedenen Teilnehmerprofilen angezeigt. Kleine Distraktorzellen bleiben zusätzlich verborgen.")
    source=st.radio("Datengrundlage",["calibration","ranked","first"],
        format_func={"calibration":"Kalibrierungsrunden","ranked":"Erste Wettbewerbsversuche","first":"Erstbearbeitungen aller Modi"}.get,
        horizontal=True,key="live_source_"+context)
    if source=="first":
        st.info("Deskriptive Lern- und Übungsdaten: Unterschiede in Testzusammensetzung, Modus und Lernstand beachten.")
    else:
        st.caption("Nur erste geeignete Bearbeitungen aus der gewählten Testart. Bekannte frühere Items werden ausgeschlossen.")
    if st.button("Daten aktualisieren",key="live_refresh_"+context):
        load_aggregates.clear()
    try:
        _,bank_hash=bank()
        data=load_aggregates(bank_hash,source)
    except Exception:
        st.warning("Die Itemstatistiken konnten momentan nicht geladen werden. Bitte erneut versuchen.")
        return
    st.caption("Stand (UTC): "+data["updated"][:19].replace("T"," ")+" · Cache maximal 60 Sekunden")
    frame=pd.DataFrame(data["items"])
    valid=frame.dropna(subset=["n"])
    cols=st.columns(4)
    cols[0].metric("Teilnehmende (Profile)",data["people"])
    cols[1].metric("Geeignete Antworten",data["responses"])
    cols[2].metric("Alle gespeicherten Antworten",data["all_responses"])
    cols[3].metric("Sichtbare Items",f"{len(valid)}/{len(frame)}")
    st.progress(len(valid)/len(frame))
    if valid.empty:
        st.info("Noch zu wenige Antworten pro Item für die Studierendenansicht. Die Dozierenden können bereits die vollständigen Statistiken einsehen.")
        return
    lectures=st.multiselect("Vorlesungen filtern",list(range(1,11)),default=list(range(1,11)),key="live_vl_"+context)
    df=valid[valid["VL"].isin(lectures)].copy()
    if df.empty:
        st.info("Keine sichtbaren Items in der gewählten Auswahl."); return
    if context!="irt":
        st.markdown("**Klassische Itemanalyse**")
        values=df["p"].astype(float)
        hist,edges=np.histogram(values,bins=np.linspace(0,1,11))
        st.bar_chart(pd.DataFrame({"Anzahl Items":hist},index=[f"{i*10}–{(i+1)*10} %" for i in range(10)]))
        fig=go.Figure(go.Scatter(x=df["Item"],y=100*values,mode="markers",text=df["Item"],
             error_y=dict(type="data",symmetric=False,array=100*(df["p_hi"]-values),arrayminus=100*(values-df["p_lo"]))))
        fig.update_layout(yaxis=dict(title="Lösungsanteil Pᵢ (%)",range=[0,100]),xaxis=dict(title="Item",showticklabels=False),height=330)
        st.plotly_chart(fig,use_container_width=True,key="live_p_"+context)
        st.caption("Fehlerbalken: deskriptive Wilson-95%-Intervalle für Lösungsanteile, keine IRT-Parameterintervalle.")
        if df["rit"].notna().any():
            st.scatter_chart(df.dropna(subset=["rit"]),x="p",y="rit")
        st.caption("Item-Rest-Korrelation: explorativ, nur vollständig bearbeitete 20-Item-Erstversuche mit mindestens 20 Beobachtungen und Varianz beider Werte. Unterschiedliche Restitemsets begrenzen die Vergleichbarkeit.")
    if context!="ctt":
        st.markdown("**IRT · Expertenparameter und empirische Kandidaten**")
        fit=df.dropna(subset=["beta_provisional"])
        if not fit.empty:
            lo=min(-3.,float(fit[["beta_expert","beta_provisional"]].min().min())-.2)
            hi=max(3.,float(fit[["beta_expert","beta_provisional"]].max().max())+.2)
            fig=go.Figure()
            fig.add_scatter(x=[lo,hi],y=[lo,hi],mode="lines",line=dict(dash="dash",color="#888"),name="Identität")
            fig.add_scatter(x=fit["beta_expert"],y=fit["beta_provisional"],text=fit["Item"],mode="markers",name="Vorläufige Schätzung")
            fig.update_layout(xaxis=dict(title="β Expertenwert",range=[lo,hi]),yaxis=dict(title="β empirisch",range=[lo,hi],scaleanchor="x",scaleratio=1),height=380)
            st.plotly_chart(fig,use_container_width=True,key="live_beta_"+context)
        else:
            st.info("Für diese Auswahl liegen noch keine vorläufigen IRT-Schätzungen vor.")
        st.caption(data["status"])
        st.caption("Aktive Version: "+data["version"]+". Die Kandidaten sind regularisierte 1PL-MML-Schätzungen, keine validierten Parameter. IRT-Standardfehler und empirischer Modellfit werden hier noch nicht geschätzt.")
        chosen=st.selectbox("Itemcharakteristik betrachten",df["Item"].tolist(),key="live_icc_"+context)
        row=df.loc[df["Item"]==chosen].iloc[0]
        eta=np.linspace(-5,5,301)
        fig=go.Figure()
        for label,b in [("Expertenwert",row["beta_expert"]),("Aktiv",row["beta_active"]),("Empirischer Kandidat",row["beta_provisional"])]:
            if pd.notna(b):
                fig.add_scatter(x=eta,y=1/(1+np.exp(-(eta-float(b)))),mode="lines",name=label)
        fig.update_layout(xaxis_title="Fähigkeit η",yaxis=dict(title="Modellierte Lösungswahrscheinlichkeit",range=[0,1]),height=340)
        st.plotly_chart(fig,use_container_width=True,key="live_icc_plot_"+context)
        st.caption("Modellimplizierte 1PL-Kurven, keine empirischen Item-Fit-Kurven.")
    st.markdown("**Itemstatistiken**")
    table=df[["Item","VL","n","p","p_lo","p_hi","rit","n_rit","beta_expert","beta_provisional","beta_active"]].copy()
    for col in ("p","p_lo","p_hi"):
        table[col]=100*table[col].astype(float)
    table=table.rename(columns={"p":"Pᵢ (%)","p_lo":"95%-Untergrenze (%)","p_hi":"95%-Obergrenze (%)","rit":"Item-Rest-r",
        "beta_expert":"β Expert","beta_provisional":"β vorläufig","beta_active":"β aktiv"}).round(3)
    st.dataframe(table,hide_index=True,use_container_width=True)
    st.download_button("Aggregierte Itemstatistiken (CSV)",table.to_csv(index=False).encode("utf-8-sig"),"flaps_itemstatistiken.csv",key="live_export_"+context)
    distract=df[df["distractors"].map(lambda x:isinstance(x,list))]
    if not distract.empty and context!="irt":
        st.markdown("**Distraktorenanalyse**")
        chosen=st.selectbox("Item auswählen",distract["Item"].tolist(),key="live_distractor_"+context)
        row=distract.loc[distract["Item"]==chosen].iloc[0]
        counts=[round(row["p"]*row["n"]),*row["distractors"]]
        st.bar_chart(pd.DataFrame({"Häufigkeit":counts},index=["Richtig","Distraktor 1","Distraktor 2","Distraktor 3","Distraktor 4"]))
        st.caption("Falsche Optionen sind nach Häufigkeit sortiert; keine Zuordnung zu Antwortbuchstaben. Nur bei ausreichend vielen Antworten und ohne kleine nichtleere Zellen.")
