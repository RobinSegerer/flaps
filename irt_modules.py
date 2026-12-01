"""IRT teaching lab: fictional data, separate from the persistent CAT."""
from itertools import product
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.optimize import brentq, minimize
from scipy.special import expit, logsumexp
from scipy.stats import chi2

GRID = np.linspace(-6., 6., 481)
MATRIX = np.array([[1,0,0,0,0],
                   [0,1,1,0,0],
                   [1,1,0,0,0],
                   [0,1,1,1,0],
                   [1,0,1,1,1],
                   [1,1,0,1,1]], dtype=int)
ITEMS = [f"I{i+1}" for i in range(MATRIX.shape[1])]
PERSONS = [f"P{i+1}" for i in range(MATRIX.shape[0])]
BETA = np.array([-2.,-1.,0.,1.,2.])


def rasch_loglik(x, eta, beta):
    """Stable Bernoulli log-likelihood, with broadcasting."""
    z = np.asarray(eta) - np.asarray(beta)
    return np.where(np.asarray(x)==1, -np.logaddexp(0.,-z), -np.logaddexp(0.,z))


def person_ml(x, beta):
    x, beta = np.asarray(x), np.asarray(beta)
    if x.sum()==0:
        return -np.inf
    if x.sum()==x.size:
        return np.inf
    return float(brentq(lambda eta: np.sum(x-expit(eta-beta)),
                       beta.min()-40., beta.max()+40.))


def item_ml(x, eta):
    return -person_ml(x, -np.asarray(eta))


def eap(x, beta, prior_sd=1.):
    x, beta = np.asarray(x), np.asarray(beta)
    grid = np.linspace(-10.,10.,1001)
    ll = rasch_loglik(x[None,:],grid[:,None],beta[None,:]).sum(axis=1)
    lp = ll-.5*(grid/prior_sd)**2
    w = np.exp(lp-logsumexp(lp))
    mean = float(w@grid)
    return mean, float(np.sqrt(w@((grid-mean)**2)))


def icc(eta, beta, slope=1., gamma=0.):
    s = expit(slope*(np.asarray(eta)-beta))
    p = gamma+(1.-gamma)*s
    derivative = (1.-gamma)*slope*s*(1.-s)
    info = derivative**2/np.maximum(p*(1.-p),1e-15)
    return p, info


def plot_lines(x, series, xlabel, ylabel, *, yrange=None, mark=None, horizontal=None):
    fig=go.Figure()
    for name,y in series:
        fig.add_scatter(x=x,y=y,name=name,mode="lines")
    if mark is not None:
        fig.add_vline(x=mark,line_dash="dash",line_color="#777")
    if horizontal is not None:
        fig.add_hline(y=horizontal,line_dash="dot",line_color="#777")
    fig.update_layout(height=340,margin=dict(t=20,b=35),xaxis_title=xlabel,
                      yaxis=dict(title=ylabel,range=yrange),legend=dict(orientation="h",y=1.13))
    st.plotly_chart(fig,use_container_width=True)


def model_lab():
    st.subheader("A · Itemcharakteristiken und Information")
    st.info("Was passiert mit der Lösungswahrscheinlichkeit, wenn ein Item schwieriger wird, stärker diskriminiert oder Raten berücksichtigt wird?")
    model=st.radio("Modell",["Rasch (1PL)","2PL","3PL"],horizontal=True,key="irt_icc_model")
    c1,c2,c3=st.columns(3)
    beta=c1.slider("Schwierigkeit β", -3.,3.,0.,.25,key="irt_icc_beta")
    slope=c2.slider("Diskrimination λ",.3,3.,1.,.1,key="irt_icc_slope",disabled=model=="Rasch (1PL)")
    gamma=c3.slider("Untere Asymptote γ",0.,.4,.2,.05,key="irt_icc_gamma",disabled=model!="3PL")
    if model=="Rasch (1PL)": slope=1.
    if model!="3PL": gamma=0.
    eta=st.slider("Fähigkeit η der Beispielperson",-4.,4.,0.,.25,key="irt_icc_eta")
    p,info=icc(GRID,beta,slope,gamma)
    pi,ii=icc(eta,beta,slope,gamma)
    col=st.columns(3)
    col[0].metric("P(X=1 | η)",f"{float(pi):.3f}")
    col[1].metric("Iteminformation I(η)",f"{float(ii):.3f}")
    col[2].metric("P bei η = β",f"{(1+gamma)/2:.3f}")
    plot_lines(GRID,[("Verändertes Item",p),("Rasch-Referenz, β=0",expit(GRID))],"Fähigkeit η","Lösungswahrscheinlichkeit",yrange=[0,1],mark=eta,horizontal=.5)
    plot_lines(GRID,[("Verändertes Item",info),("Rasch-Referenz, β=0",icc(GRID,0)[1])],"Fähigkeit η","Fisher-Information",mark=eta)
    if model=="3PL":
        st.caption("Bei γ>0 gilt P(η=β)=(1+γ)/2; das Informationsmaximum liegt im Allgemeinen nicht genau bei β. γ ist eine untere Asymptote, nicht zwingend 1/k.")
    else:
        st.caption("Bei η=β ist P=.5. Im Raschmodell ist I(η)=P(1−P), beim 2PL-Modell λ²P(1−P).")
    if st.session_state.get("show_formula",False):
        st.latex(r"P_i(\eta)=\gamma_i+(1-\gamma_i)\frac{1}{1+\exp[-\lambda_i(\eta-\beta_i)]}")
        st.latex(r"I_i(\eta)=\frac{[P_i'(\eta)]^2}{P_i(\eta)[1-P_i(\eta)]}")
    st.write("**Aufgabe:** Erzeugen Sie zwei Items mit gleicher Schwierigkeit, aber unterschiedlicher Diskrimination. Wie verändern sich Steigung und Informationsmaximum?")


def likelihood_lab():
    st.subheader("B · Parameter schätzen: das Likelihood-Spiel")
    st.info("Stellen Sie den unbekannten Parameter so ein, dass das beobachtete Antwortmuster möglichst plausibel wird. Die übrigen Parameter sind vorgegeben.")
    target=st.radio("Was ist unbekannt?",["Fähigkeit einer Person η","Schwierigkeit eines Items β"],horizontal=True,key="irt_ll_target")
    person=target.startswith("Fähigkeit")
    prefix="irt_ll_person_" if person else "irt_ll_item_"
    known=BETA if person else np.array([-2.,-1.,0.,1.,2.])
    labels=ITEMS if person else [f"P{i+1}" for i in range(5)]
    st.caption("Bekannte Itemschwierigkeiten β" if person else "Bekannte Personenfähigkeiten η")
    cols=st.columns(5)
    default=[True,True,False,True,False] if person else [False,True,False,True,True]
    x=[]
    for j,c in enumerate(cols):
        c.markdown(f"**{labels[j]}** · {known[j]:+.1f}")
        x.append(int(c.checkbox("Richtig (1)",value=default[j],key=prefix+str(j))))
    x=np.array(x)
    symbol="η" if person else "β"
    value=st.slider(f"Ihre Schätzung {symbol}",-6.,6.,0.,.1,key=prefix+"guess")
    ell=rasch_loglik(x,value,known) if person else rasch_loglik(x,known,value)
    ll=float(ell.sum())
    ll_grid=(rasch_loglik(x[None,:],GRID[:,None],known[None,:]) if person else
             rasch_loglik(x[None,:],known[None,:],GRID[:,None])).sum(axis=1)
    opt=person_ml(x,known) if person else item_ml(x,known)
    # For extreme patterns the supremum of likelihood is 1 at infinity.
    ll_max=(float((rasch_loglik(x,opt,known) if person else rasch_loglik(x,known,opt)).sum())
            if np.isfinite(opt) else 0.)
    relative=float(np.exp(min(0.,ll-ll_max)))
    cols=st.columns(3)
    cols[0].metric("Likelihood L",f"{np.exp(ll):.6g}")
    cols[1].metric("Log-Likelihood ℓ",f"{ll:.4f}")
    cols[2].metric("L / maximal mögliche L",f"{relative:.1%}")
    st.progress(relative)
    if relative>.99 and np.isfinite(opt):
        st.success("Nahe am Maximum: Ihre Parameterschätzung passt sehr gut zum Antwortmuster.")
    if not np.isfinite(opt):
        st.warning("Extremer Rohwert: Die unbeschränkte ML-Schätzung liegt bei "+("+∞" if opt>0 else "−∞")+". Es gibt kein endliches Maximum.")
    p=expit(value-known) if person else expit(known-value)
    st.dataframe(pd.DataFrame({"Beobachtung":labels,"Bekannter Parameter":known,"Antwort x":x,
        "P(richtig)":p,"P(beobachtete Antwort)":np.exp(ell),"Beitrag zu ℓ":ell}).round(4),
        hide_index=True,use_container_width=True)
    show=st.checkbox("Likelihood-Kurve und ML-Lösung aufdecken",key=prefix+"reveal")
    if show:
        mode=st.radio("Darstellung",["Likelihood","Log-Likelihood"],horizontal=True,key=prefix+"scale")
        y=np.exp(ll_grid) if mode=="Likelihood" else ll_grid
        fig=go.Figure(go.Scatter(x=GRID,y=y,mode="lines",name="L" if mode=="Likelihood" else "ℓ"))
        fig.add_scatter(x=[value],y=[np.exp(ll) if mode=="Likelihood" else ll],mode="markers",name="Ihre Schätzung",marker=dict(size=12))
        if np.isfinite(opt):
            fig.add_vline(x=opt,line_dash="dash",line_color="#16805a")
            st.write(f"**ML-Schätzung:** {symbol} = {opt:.4f}")
            if abs(opt)>6.:
                st.caption("Das Maximum liegt ausserhalb des dargestellten Bereichs.")
        else:
            st.write("**ML-Schätzung:** "+symbol+(" → +∞" if opt>0 else " → −∞"))
        fig.update_layout(height=340,xaxis_title=symbol,yaxis_title=mode,margin=dict(t=20,b=20))
        st.plotly_chart(fig,use_container_width=True)
        if person:
            e,se=eap(x,known)
            st.write(f"**EAP mit N(0,1)-Prior:** η = {e:.3f}, Posterior-SD = {se:.3f}. Auch bei Extremwerten endlich.")
    if st.session_state.get("show_formula",False):
        st.latex(r"L=\prod_i P_i^{x_i}(1-P_i)^{1-x_i}")
        st.latex(r"\ell=\sum_i[x_i\log P_i+(1-x_i)\log(1-P_i)]")
    st.caption("Im Raschmodell mit festen bekannten Gegenparametern genügt der Rohsummenwert zur ML-Schätzung. Tauschen Sie Antworten bei konstantem Summenwert und vergleichen Sie die Lage (nicht zwingend die Höhe) des Maximums.")


def joint_fit(x):
    n,m=x.shape
    # beta is parametrized by m-1 coordinates; last is minus their sum.
    def unpack(q):
        return q[:n],np.r_[q[n:],-q[n:].sum()]
    def fun(q):
        eta,beta=unpack(q)
        ll=rasch_loglik(x,eta[:,None],beta[None,:]).sum()
        resid=x-expit(eta[:,None]-beta[None,:])
        grad_b=resid.sum(axis=0)
        return -float(ll),np.r_[-resid.sum(axis=1),grad_b[:-1]-grad_b[-1]]
    fit=minimize(fun,np.zeros(n+m-1),jac=True,method="BFGS",options={"gtol":1e-7,"maxiter":400})
    if not np.isfinite(fit.fun) or np.linalg.norm(fit.jac,np.inf)>1e-5:
        raise ValueError("Numerische Referenzoptimierung nicht konvergiert.")
    return (*unpack(fit.x),-float(fit.fun))


def joint_lab():
    st.subheader("C · Gemeinsame Personen- und Itemparameter")
    st.info("Erklären Sie eine gesamte Lösungsmatrix. Verändern Sie die sechs Personenfähigkeiten und fünf Itemschwierigkeiten, bis die gemeinsame Log-Likelihood möglichst gross ist.")
    st.dataframe(pd.DataFrame(MATRIX,index=PERSONS,columns=ITEMS).assign(Summenwert=MATRIX.sum(axis=1)),use_container_width=True)
    left,right=st.columns(2)
    with left:
        st.markdown("**Personenparameter η**")
        eta=np.array([st.slider(p,-4.,4.,0.,.25,key=f"irt_joint_eta_{j}") for j,p in enumerate(PERSONS)])
    with right:
        st.markdown("**Itemparameter β**")
        raw=np.array([st.slider(i,-4.,4.,0.,.25,key=f"irt_joint_beta_{j}") for j,i in enumerate(ITEMS)])
    beta=raw-raw.mean()
    st.caption("Die eingegebenen Itemparameter werden automatisch auf Σβᵢ=0 zentriert. Alle Berechnungen verwenden diese zentrierten Werte.")
    z=eta[:,None]-beta[None,:]
    p=expit(z)
    ll=rasch_loglik(MATRIX,eta[:,None],beta[None,:])
    total=float(ll.sum())
    try:
        ref_eta,ref_beta,ref_ll=joint_fit(MATRIX)
        rel=float(np.exp(min(0.,total-ref_ll)))
    except ValueError:
        ref_eta=ref_beta=None
        ref_ll=rel=np.nan
    c=st.columns(3)
    c[0].metric("Log-Likelihood",f"{total:.3f}")
    c[1].metric("Likelihood",f"{np.exp(total):.3e}")
    c[2].metric("L / Referenzmaximum",f"{rel:.1%}" if np.isfinite(rel) else "–")
    if np.isfinite(rel):
        st.progress(rel)
    st.dataframe(pd.DataFrame([beta],index=["Zentrierte β"],columns=ITEMS).round(2))
    view=st.radio("Matrixdarstellung",["P(richtig)","P(beobachtete Antwort)","Log-Likelihood-Beiträge"],horizontal=True,key="irt_joint_view")
    matrix=p if view=="P(richtig)" else np.exp(ll) if view=="P(beobachtete Antwort)" else ll
    fig=go.Figure(go.Heatmap(z=matrix,x=ITEMS,y=PERSONS,text=matrix.round(3),
        texttemplate="%{text}",colorscale="Blues" if view!="Log-Likelihood-Beiträge" else "Viridis",
        zmin=0 if view!="Log-Likelihood-Beiträge" else None,zmax=1 if view!="Log-Likelihood-Beiträge" else None))
    fig.update_layout(height=340,yaxis=dict(autorange="reversed"),margin=dict(t=20,b=20))
    st.plotly_chart(fig,use_container_width=True)
    if st.checkbox("Numerisch optimierte Referenzlösung anzeigen",key="irt_joint_show") and ref_eta is not None:
        st.metric("Maximale Log-Likelihood der Beispieldaten",f"{ref_ll:.3f}")
        st.dataframe(pd.DataFrame({"Person":PERSONS,"Summenwert":MATRIX.sum(axis=1),"η (JML)":ref_eta}).round(3),hide_index=True)
        st.dataframe(pd.DataFrame({"Item":ITEMS,"Lösungshäufigkeit":MATRIX.sum(axis=0),"β (JML)":ref_beta}).round(3),hide_index=True)
        st.caption("Joint Maximum Likelihood (JML) für diese kleine feste Matrix; keine Empfehlung zur unverzerrten Itemkalibrierung. JML kann bei kurzen Tests verzerrt sein.")
    shift=st.slider("Gedankenexperiment: beide Parametersätze gleichzeitig verschieben (c)",-3.,3.,0.,.5,key="irt_joint_shift")
    shifted=float(rasch_loglik(MATRIX,(eta+shift)[:,None],(beta+shift)[None,:]).sum())
    st.write(f"Nach gemeinsamer Verschiebung: ℓ = {shifted:.3f} (unverändert). Der Skalenursprung ist ohne Restriktion nicht identifiziert.")
    if st.session_state.get("show_formula",False):
        st.latex(r"\ell(\boldsymbol\eta,\boldsymbol\beta)=\sum_v\sum_i [x_{vi}(\eta_v-\beta_i)-\log(1+e^{\eta_v-\beta_i})]")
        st.latex(r"\sum_i\beta_i=0")


def cml_fit(x):
    """Exact conditional likelihood for a small, complete dichotomous matrix."""
    x=np.asarray(x,dtype=int)
    m=x.shape[1]
    scores=x.sum(axis=1)
    patterns=np.array(list(product((0,1),repeat=m)),dtype=float)
    informative=(scores>0)&(scores<m)
    x=x[informative]; scores=scores[informative]
    if not len(x) or np.any(x.sum(axis=0)==0) or np.any(x.sum(axis=0)==len(x)):
        raise ValueError("Zu wenige informative Antwortmuster oder extremes Item.")
    totals=x.sum(axis=0)
    groups=[(int(np.sum(scores==r)),patterns[patterns.sum(axis=1)==r]) for r in range(1,m)]
    def fun(q):
        b=np.r_[q,-q.sum()]
        value=float(totals@b)
        grad=totals.astype(float)
        for count,pat in groups:
            if not count: continue
            logw=-pat@b
            norm=logsumexp(logw)
            value+=count*norm
            grad-=count*(np.exp(logw-norm)@pat)
        return value,grad[:-1]-grad[-1]
    fit=minimize(fun,np.zeros(m-1),jac=True,method="BFGS",options={"gtol":1e-7,"maxiter":400})
    if not np.isfinite(fit.fun) or np.linalg.norm(fit.jac,np.inf)>1e-5 or np.max(np.abs(fit.x))>20:
        raise ValueError("CML-Schätzung nicht stabil konvergiert.")
    return np.r_[fit.x,-fit.x.sum()],-float(fit.fun),int(informative.sum())


def invariance_lab():
    st.subheader("D · Rasch-Homogenität und spezifische Objektivität")
    st.info("Unterschiedliche Gruppen können unterschiedliche Lösungshäufigkeiten haben, obwohl die Itemparameter invariant sind. Prüfen Sie dies mit simulierten Daten und einem exakten bedingten Rasch-Likelihood-Vergleich.")
    col=st.columns(3)
    n=col[0].select_slider("Personen je Gruppe",[100,250,500,1000],value=250,key="irt_dif_n")
    mean=col[1].slider("Fähigkeitsmittel Gruppe B",-2.,2.,1.,.25,key="irt_dif_mean")
    dif=col[2].slider("DIF: β von I3 in Gruppe B verändern",-2.,2.,0.,.25,key="irt_dif_shift")
    if "irt_dif_seed" not in st.session_state: st.session_state.irt_dif_seed=2026
    if st.button("Neue Stichprobe ziehen",key="irt_dif_new"):
        st.session_state.irt_dif_seed+=1
    rng=np.random.default_rng(st.session_state.irt_dif_seed)
    eta_a=rng.normal(0.,1.,n); eta_b=rng.normal(mean,1.,n)
    b_a=BETA.copy(); b_b=BETA.copy(); b_b[2]+=dif
    x_a=(rng.random((n,5))<expit(eta_a[:,None]-b_a)).astype(int)
    x_b=(rng.random((n,5))<expit(eta_b[:,None]-b_b)).astype(int)
    st.markdown("**1. Aggregierte Lösungsanteile**")
    fig=go.Figure()
    fig.add_bar(x=ITEMS,y=x_a.mean(axis=0),name="Gruppe A")
    fig.add_bar(x=ITEMS,y=x_b.mean(axis=0),name="Gruppe B")
    fig.update_layout(barmode="group",height=290,yaxis=dict(title="Lösungsanteil",range=[0,1]),margin=dict(t=15,b=20))
    st.plotly_chart(fig,use_container_width=True)
    st.caption("Die Anteile hängen sowohl von den Personenfähigkeiten als auch von den Itemschwierigkeiten ab. Sie allein sind kein DIF-Test.")
    st.markdown("**2. Itemparameter getrennt schätzen (CML)**")
    try:
        ba,la,na=cml_fit(x_a); bb,lb,nb=cml_fit(x_b)
        _,l0,_=cml_fit(np.vstack([x_a,x_b]))
    except ValueError as error:
        st.warning(str(error)); return
    fig=go.Figure(go.Scatter(x=ba,y=bb,text=ITEMS,mode="markers+text",textposition="top center",
                             marker=dict(size=12),name="CML-Parameter"))
    lo=min(-2.5,float(min(ba.min(),bb.min()))-.3); hi=max(2.5,float(max(ba.max(),bb.max()))+.3)
    fig.add_scatter(x=[lo,hi],y=[lo,hi],mode="lines",line=dict(dash="dash",color="#888"),name="Identität")
    fig.update_layout(height=380,xaxis=dict(title="β Gruppe A",range=[lo,hi]),
                      yaxis=dict(title="β Gruppe B",range=[lo,hi],scaleanchor="x",scaleratio=1),margin=dict(t=15,b=20))
    st.plotly_chart(fig,use_container_width=True)
    st.dataframe(pd.DataFrame({"Item":ITEMS,"β A (CML)":ba,"β B (CML)":bb,"Differenz B−A":bb-ba,
        "Wahres β A (zentriert)":b_a-b_a.mean(),"Wahres β B (zentriert)":b_b-b_b.mean()}).round(3),hide_index=True)
    st.caption("Beide Gruppen werden separat auf Σβ=0 zentriert. Ein DIF-Shift eines Items verschiebt daher auch die relativen Parameter der übrigen Items. Das ist eine Folge der gewählten Identifikation.")
    stat=max(0.,2*(la+lb-l0)); df=len(BETA)-1; p=chi2.sf(stat,df)
    st.markdown("**3. Andersen-Likelihood-Quotienten-Test (Gruppierung nach A/B)**")
    cols=st.columns(3)
    cols[0].metric("χ²",f"{stat:.3f}")
    cols[1].metric("df",str(df))
    cols[2].metric("p",f"{p:.4g}")
    st.caption(f"Informative Personen: A={na}, B={nb}. Rohwerte 0 und {len(BETA)} tragen keine Information zur bedingten Itemschätzung bei. Asymptotischer χ²-Test, keine Garantie für Modellpassung bei nicht signifikantem Ergebnis.")
    if st.session_state.get("show_formula",False):
        st.latex(r"P(\mathbf X=\mathbf x\mid R=r,\boldsymbol\beta)=\frac{\exp(-\sum_i x_i\beta_i)}{\sum_{\mathbf z:\,\sum z_i=r}\exp(-\sum_i z_i\beta_i)}")
        st.latex(r"LR=2[\ell_{C,A}+\ell_{C,B}-\ell_{C,\mathrm{gesamt}}],\quad df=k-1")
    st.write("**Aufgabe:** Lassen Sie DIF zunächst auf 0 und verändern Sie nur den Fähigkeitsmittelwert. Danach erzeugen Sie DIF bei Item 3. Vergleichen Sie Lösungsanteile, grafischen Modelltest und LR-Test.")


def simulate_cat(eta_true, betas, uniforms, n, adaptive):
    used=[]; answers=[]; means=[0.]; sds=[1.]
    fixed=np.argsort(np.abs(betas),kind="stable")
    for j in range(n):
        remaining=[i for i in range(len(betas)) if i not in used]
        index=min(remaining,key=lambda i:(abs(betas[i]-means[-1]),i)) if adaptive else int(fixed[j])
        correct=int(uniforms[index]<expit(eta_true-betas[index]))
        used.append(index); answers.append(correct)
        e,se=eap(np.array(answers),betas[used])
        means.append(e); sds.append(se)
    return used,answers,means,sds


def cat_lab():
    st.subheader("E · Adaptives Testen und Messpräzision")
    st.info("Vergleichen Sie zwei simulierte Tests derselben Person mit gleicher Testlänge: Auswahl nach aktueller EAP-Schätzung versus feste, auf η=0 ausgerichtete Itemauswahl.")
    true=st.slider("Wahre Fähigkeit der simulierten Person η",-3.,3.,1.5,.25,key="irt_cat_true")
    n=st.slider("Anzahl Items",2,20,12,key="irt_cat_n")
    if "irt_cat_seed" not in st.session_state: st.session_state.irt_cat_seed=42
    if st.button("Neue Antworten simulieren",key="irt_cat_new"):
        st.session_state.irt_cat_seed+=1
    betas=np.linspace(-4.,4.,41)
    uniforms=np.random.default_rng(st.session_state.irt_cat_seed).random(len(betas))
    adaptive=simulate_cat(true,betas,uniforms,n,True)
    fixed=simulate_cat(true,betas,uniforms,n,False)
    c=st.columns(2)
    c[0].metric("EAP adaptiv",f"{adaptive[2][-1]:.3f}",f"SD {adaptive[3][-1]:.3f}",delta_color="off")
    c[1].metric("EAP fest",f"{fixed[2][-1]:.3f}",f"SD {fixed[3][-1]:.3f}",delta_color="off")
    plot_lines(np.arange(n+1),[("Adaptiv",adaptive[2]),("Fest",fixed[2]),("Wahre Fähigkeit",[true]*(n+1))],
               "Anzahl beantworteter Items","Fähigkeitsschätzung η")
    plot_lines(np.arange(n+1),[("Adaptiv",adaptive[3]),("Fest",fixed[3])],"Anzahl beantworteter Items","Posterior-SD")
    info_a=icc(GRID[:,None],betas[adaptive[0]][None,:])[1].sum(axis=1)
    info_f=icc(GRID[:,None],betas[fixed[0]][None,:])[1].sum(axis=1)
    plot_lines(GRID,[("Adaptiver Test",info_a),("Fester Test",info_f)],"Fähigkeit η","Testinformation",mark=true)
    st.dataframe(pd.DataFrame({"Schritt":np.arange(1,n+1),"β adaptiv":betas[adaptive[0]],"Antwort adaptiv":adaptive[1],
                               "β fest":betas[fixed[0]],"Antwort fest":fixed[1]}).round(3),hide_index=True)
    st.caption("Für dasselbe Item wird in beiden Varianten dieselbe Zufallszahl verwendet. Die EAP-Schätzung verwendet N(0,1) als Prior. Dies ist eine didaktische Einzelpersonensimulation, kein Beweis genereller CAT-Überlegenheit und nicht die produktive FLAPS-Auswahl mit Inhaltsrestriktionen.")
    if st.session_state.get("show_formula",False):
        st.latex(r"I_{\mathrm{Test}}(\eta)=\sum_i I_i(\eta),\qquad SE_{\mathrm{ML}}(\eta)\approx \frac{1}{\sqrt{I_{\mathrm{Test}}(\eta)}}")
        st.caption("Posterior-SD und approximativer informationsbasierter ML-Standardfehler sind unterschiedliche Unsicherheitsmasse.")


def module_irt():
    st.title("10 · Item-Response-Theorie")
    source=st.radio("Datenquelle",["Simulierte Beispieldaten","Empirische Daten des FLAPS-Kompetenztests"],horizontal=True,key="irt_data_source")
    if source=="Empirische Daten des FLAPS-Kompetenztests":
        from flaps_cat.live_analysis import render_live_analysis
        render_live_analysis("irt")
        return
    st.caption("IRT-Labor · fiktive Daten · keine Speicherung in Supabase")
    sections={
        "A · Itemcharakteristiken":model_lab,
        "B · Likelihood-Spiel":likelihood_lab,
        "C · Gemeinsame Schätzung":joint_lab,
        "D · Rasch-Homogenität":invariance_lab,
        "E · Adaptives Testen":cat_lab,
    }
    selection=st.radio("Experiment auswählen",list(sections),index=1,key="irt_section")
    sections[selection]()
