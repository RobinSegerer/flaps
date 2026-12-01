"""Regularized marginal ML (1PL) candidate estimates; not automatic validation."""
import numpy as np

def select_first_responses(items, rows, eligible_mode="ranked"):
    """Select the same eligible first exposures for diagnostics and MML."""
    if eligible_mode not in ("ranked", "calibration", "first"):
        raise ValueError("Unknown calibration sample")
    valid_ids={i["item_id"] for i in items}
    first_attempt={}
    seen=set()
    selected=[]
    ordered=sorted(rows,key=lambda r:(r.get("answered_at",""),r.get("attempt_id",""),r.get("position",0))) if any("answered_at" in r for r in rows) else rows
    for r in ordered:
        pair=(r["player_id"],r["item_id"])
        if r["mode"]==eligible_mode:
            first_attempt.setdefault(r["player_id"],r["attempt_id"])
        eligible=(r["mode"]==eligible_mode and first_attempt.get(r["player_id"])==r["attempt_id"]) or (eligible_mode=="first" and r["mode"] in ("practice","ranked","calibration"))
        if eligible and pair not in seen and r["item_id"] in valid_ids:
            selected.append(r)
        seen.add(pair)
    return selected


def calibrate(items, rows, min_n=30, min_outcome=5, eligible_mode="ranked"):
    if eligible_mode not in ("ranked","calibration"):
        raise ValueError("Unknown calibration sample")
    ids=[i["item_id"] for i in items]
    index={k:j for j,k in enumerate(ids)}
    selected=select_first_responses(items,rows,eligible_mode)
    people=sorted({r["player_id"] for r in selected})
    by_person={p:k for k,p in enumerate(people)}
    data=np.full((len(people),len(ids)),np.nan)
    for r in selected:
        data[by_person[r["player_id"]],index[r["item_id"]]]=int(r["correct"])
    mask=np.isfinite(data)
    y=np.nan_to_num(data)
    n=mask.sum(axis=0)
    correct=y.sum(axis=0)
    original=np.array([float(i["b_value"]) for i in items])
    diagnostics=[{"Item":k,"VL":items[j]["lecture"],"n":int(n[j]),"richtig":int(correct[j]),
                  "falsch":int(n[j]-correct[j]),"p":float(correct[j]/n[j]) if n[j] else None,
                  "beta_expert":float(original[j])} for j,k in enumerate(ids)]
    ready=(n>=min_n)&(correct>=min_outcome)&((n-correct)>=min_outcome)
    for j,d in enumerate(diagnostics):
        d["beta_provisional"]=None
        d["beta_candidate"]=None
        d["delta"]=None
    def unavailable(message):
        return {"diagnostics":diagnostics,"parameters":None,"provisional_parameters":None,"message":message,"people":len(people)}
    if not len(people):
        return unavailable("Noch keine geeigneten Erstbearbeitungen. Alle aktiven Parameter bleiben auf ihrer bisherigen Skala.")
    # Require a connected person-item incidence design.
    adjacency=mask.astype(int).T @ mask.astype(int)
    reachable={0}
    while True:
        expanded=reachable|{j for i in reachable for j in np.flatnonzero(adjacency[i])}
        if expanded==reachable:
            break
        reachable=expanded
    connected=len(reachable)==len(ids)
    # Early estimates are regularized toward expert values, not released automatically.
    # The population prior anchors the provisional scale; disconnected data are explicitly flagged.
    # Gauss-grid integration under N(0,1). Missing-by-design entries contribute no likelihood.
    grid=np.linspace(-5.,5.,201)
    prior=-.5*grid**2
    b=original.copy()
    ridge=.25
    converged=False
    for iteration in range(500):
        p=1/(1+np.exp(-(grid[:,None]-b[None,:])))
        p=np.clip(p,1e-10,1-1e-10)
        lp=y@np.log(p).T+(mask-y)@np.log1p(-p).T+prior[None,:]
        w=np.exp(lp-lp.max(axis=1,keepdims=True))
        w/=w.sum(axis=1,keepdims=True)
        expected=w.T@mask.astype(float)
        bnew=b.copy()
        # M-step: maximize expected complete log likelihood with weak normal penalty.
        for _ in range(30):
            p=1/(1+np.exp(-(grid[:,None]-bnew[None,:])))
            grad=(expected*p).sum(axis=0)-correct-ridge*(bnew-original)
            info=(expected*p*(1-p)).sum(axis=0)+ridge
            delta=np.clip(grad/info,-1.,1.)
            bnew+=delta
            if np.max(np.abs(delta))<1e-7:
                break
        if np.max(np.abs(bnew-b))<1e-5:
            b=bnew
            converged=True
            break
        b=bnew
    if not converged or not np.all(np.isfinite(b)):
        return unavailable("EM nicht konvergiert; keine Kandidaten freigeben.")
    releasable=bool(ready.all() and connected)
    for j,d in enumerate(diagnostics):
        # Do not label the expert prior as an empirical estimate when no data exist.
        if n[j]:
            d["beta_provisional"]=round(float(b[j]),4)
            d["delta"]=round(float(b[j]-original[j]),4)
        if releasable:
            d["beta_candidate"]=round(float(b[j]),4)
    provisional={k:float(b[j]) for j,k in enumerate(ids)}
    msg=f"Regularisierte 1PL-MML-Schätzung ({eligible_mode}), fixierte N(0,1)-Personenverteilung, {len(people)} Personen. "
    if not releasable:
        msg+=f"Vorläufig: {int(ready.sum())}/{len(ids)} Items erfüllen die Mindestdaten ({min_n} Antworten, je {min_outcome} richtige und falsche); "
        msg+=("Design verbunden. " if connected else "Design noch nicht vollständig verbunden. ")
        msg+="Keine Freigabe möglich. Wenig beobachtete Items werden stark durch die A-priori-Information und Modellannahmen beeinflusst; unbeobachtete Items behalten den Expertenwert."
    else:
        msg+="Mindestdaten und verbundenes Design erreicht. Vor Freigabe Modellfit, Unsicherheit, Dimensionalität, lokale Abhängigkeit, DIF, Stichprobeneffekte und Skalenvergleich prüfen. Kein Andersen-CML-Test."
    return {"diagnostics":diagnostics,"parameters":provisional if releasable else None,
            "provisional_parameters":provisional,"message":msg,"people":len(people)}
