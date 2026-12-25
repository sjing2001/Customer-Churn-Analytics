"""Customer Churn Analytics | Streamlit portfolio, UCI Iranian Churn."""
from pathlib import Path
import sys, json
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"src"))
from data import load_data, FEATURES, LABELS

st.set_page_config(page_title="Customer Churn Analytics",page_icon="📊",layout="wide",initial_sidebar_state="expanded")
NAVY="#19374B"; TEAL="#16878A"; BLUE="#5278BA"; CORAL="#D66A5C"; GOLD="#D5A14B"; SLATE="#8C9BAA"; LIGHT="#EEF3F6"
COLORS={"Retained":TEAL,"Churned":CORAL}
MODEL_COLORS={"No-skill baseline":SLATE,"Logistic regression":BLUE,"Decision tree":GOLD,"Random forest":TEAL}
st.markdown("""
<style>
.block-container {max-width: 1470px; padding: 1.7rem 2.7rem 3rem}
[data-testid="stSidebar"] {background:#EAF0F3}
[data-testid="stSidebar"] h2 {font-size:1.2rem;color:#19374B}
[data-testid="stSidebar"] [role="radiogroup"] {gap:.40rem}
[data-testid="stSidebar"] label {color:#254456;}
[data-testid="stMetric"] {background:white;border:1px solid #DCE5E9;border-radius:13px;padding:15px 18px;min-height:110px;box-shadow:0 2px 4px #19374b08}
[data-testid="stMetricLabel"] {color:#506674;font-weight:550}
[data-testid="stMetricValue"] {color:#19374B;font-weight:680;font-size:1.94rem}
[data-testid="stVerticalBlockBorderWrapper"] {border-color:#DFE7EA!important;border-radius:14px!important;background:#FFF}
h1,h2,h3 {color:#19374B;letter-spacing:-.025em}
.hero {background:linear-gradient(115deg,#18394D 0%,#22566B 100%);border-radius:17px;padding:25px 29px;color:#fff;margin:0 0 17px 0}
.hero h1 {color:white;margin:0;padding:0;font-size:2rem;letter-spacing:-.025em;line-height:1.3}
.hero p {color:#D2E5EB;margin:7px 0 0;font-size:.99rem}
.eyebrow {font-size:.72rem;color:#9AE5D9;font-weight:700;letter-spacing:.13em;text-transform:uppercase;margin-bottom:7px}
.note {background:#E9F4F3;border-left:4px solid #16878A;padding:12px 15px;border-radius:5px 10px 10px 5px;color:#244A55;margin-bottom:10px;font-size:.92rem}
.small {font-size:.82rem;color:#5C7281}
[data-testid="stCaptionContainer"] {color:#607684}
@media(max-width:800px){.block-container{padding:1.2rem 1rem 2rem}.hero{padding:20px}.hero h1{font-size:1.65rem}}
</style>
""",unsafe_allow_html=True)
@st.cache_data
def dataset():
    data,quality=load_data()
    data["outcome"]=data.churn.map({0:"Retained",1:"Churned"})
    data["complaint_label"]=data.complaint.map({0:"No complaint",1:"Complaint"})
    data["status_label"]=data.status.map({1:"Active",2:"Non-active"})
    data["plan_label"]=data.plan.map({1:"Pay-as-you-go",2:"Contract"})
    data["age_label"]=data.age_group.map({1:"Group 1",2:"Group 2",3:"Group 3",4:"Group 4",5:"Group 5"})
    data["tenure_band"]=pd.cut(data.tenure,[-1,11,23,35,np.inf],labels=["0–11","12–23","24–35","36+"])
    data["failure_band"]=pd.cut(data.call_failures,[-1,0,5,10,20,np.inf],labels=["0","1–5","6–10","11–20","21+"])
    return data,quality
@st.cache_data
def results(): return json.loads((ROOT/"outputs/model_results.json").read_text(encoding="utf8"))
D,Q=dataset(); R=results()
PAGES=["Executive overview","Customer segments","Service & usage","Model performance","Risk simulator","Retention planning","Data & methodology"]
PAGE_INFO=[
 ("Customer churn analytics","Explore churn patterns across a nine-month observation window and a later outcome."),
 ("Customer segments","Compare tenure, tariff plans and age-group patterns without assuming causality."),
 ("Service & usage","Examine complaints, call failures, activity status and customer value."),
 ("Model performance","Training-only cross-validation, independent grouped holdout and threshold analysis."),
 ("Risk simulator","Score a hypothetical customer profile with the selected model."),
 ("Retention planning","Explore how a limited contact list captures recorded churn on the held-out sample."),
 ("Data & methodology","Audit the input, evaluation protocol, source and limitations.")
]
with st.sidebar:
    st.markdown("## CHURN ANALYTICS")
    st.caption("TELECOM · UCI CASE STUDY")
    page=st.radio("Navigate",PAGES,label_visibility="collapsed",key="page")
    st.divider()
    if page in PAGES[:3]:
        st.markdown("### Filter records")
        filters={}
        for col,label in [("plan_label","Tariff plan"),("status_label","Activity status"),("complaint_label","Complaints"),("age_label","Age group")]:
            options=list(D[col].drop_duplicates().sort_values())
            filters[col]=st.multiselect(label,options,default=options,key="f_"+col)
        tenure=st.slider("Subscription months",int(D.tenure.min()),int(D.tenure.max()),(int(D.tenure.min()),int(D.tenure.max())),key="tenure_filter")
        def reset():
            for c in filters: st.session_state.pop("f_"+c,None)
            st.session_state.pop("tenure_filter",None)
        st.button("Reset filters",on_click=reset,use_container_width=True)
        F=D[D.tenure.between(*tenure)].copy()
        for col,vals in filters.items(): F=F[F[col].isin(vals)]
        st.caption(f"{len(F):,} / {len(D):,} records shown")
    else:
        F=D
        st.caption("Evaluation pages use the fixed held-out sample. Source-data filters do not alter model evaluation.")
    st.divider()
    st.markdown("[Source: UCI Iranian Churn](https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset)")
    st.caption("Independent educational portfolio • CC BY 4.0")
def hero(title,sub):
    st.markdown(f'<div class="hero"><div class="eyebrow">Telecom retention analysis</div><h1>{title}</h1><p>{sub}</p></div>',unsafe_allow_html=True)
def note(t): st.markdown(f'<div class="note">{t}</div>',unsafe_allow_html=True)
def chart(fig,height=320):
    fig.update_layout(height=height,margin=dict(l=10,r=20,t=12,b=16),paper_bgcolor="#FFFFFF",plot_bgcolor="#FFFFFF",
        font=dict(family="Arial",size=12,color=NAVY),legend=dict(orientation="h",yanchor="bottom",y=1.02,x=0),
        hoverlabel=dict(bgcolor="white",font_color=NAVY),coloraxis_colorbar=dict(thickness=13))
    fig.update_xaxes(gridcolor="#E9EDF0",zerolinecolor="#DDE3E8",automargin=True)
    fig.update_yaxes(gridcolor="#E9EDF0",zerolinecolor="#DDE3E8",automargin=True)
    st.plotly_chart(fig,use_container_width=True,theme=None,config={"displaylogo":False,"modeBarButtonsToRemove":["lasso2d","select2d"]})
def group(df,col):
    t=df.groupby(col,observed=True,dropna=False).churn.agg(records="size",churned="sum",rate="mean").reset_index()
    t["rate_pct"]=t.rate*100; t["retained"]=t.records-t.churned; t[col]=t[col].astype(str)
    return t
def rate_chart(df,col,order=None):
    t=group(df,col)
    if order:
        t[col]=pd.Categorical(t[col],categories=order,ordered=True);t=t.sort_values(col)
    fig=go.Figure(go.Bar(x=t[col],y=t.rate_pct,text=[f"{r:.1f}%" for r in t.rate_pct],textposition="outside",cliponaxis=False,
        marker_color=CORAL,customdata=np.stack([t.records,t.churned],axis=-1),hovertemplate="%{x}<br>Churn: %{y:.1f}%<br>Records: %{customdata[0]}<br>Churned: %{customdata[1]}<extra></extra>"))
    fig.update_yaxes(title="Churn rate",ticksuffix="%",range=[0,max(12,float(t.rate_pct.max())*1.22)])
    fig.update_xaxes(title=None)
    return fig
def counts_chart(df,col,order=None):
    t=group(df,col)
    if order:
        t[col]=pd.Categorical(t[col],categories=order,ordered=True);t=t.sort_values(col)
    fig=go.Figure([go.Bar(x=t[col],y=t.retained,name="Retained",marker_color=TEAL),
                   go.Bar(x=t[col],y=t.churned,name="Churned",marker_color=CORAL)])
    fig.update_layout(barmode="stack");fig.update_yaxes(title="Records");return fig
def box_chart(df,col):
    fig=px.box(df,x="outcome",y=col,color="outcome",color_discrete_map=COLORS,category_orders={"outcome":["Retained","Churned"]},points=False,labels={"outcome":"Outcome",col:LABELS[col]})
    fig.update_layout(showlegend=False);return fig
def card(title,caption=None):
    c=st.container(border=True)
    with c:
        st.markdown(f"#### {title}")
        if caption: st.caption(caption)
    return c
def kpi(items):
    cols=st.columns(len(items))
    for col,(label,val) in zip(cols,items):
        col.metric(label,val)
def pct(x): return f"{x*100:.1f}%"
def threshold_stats(y,p,t):
    y=np.asarray(y);pred=np.asarray(p)>=t
    tp=int(((y==1)&pred).sum());fp=int(((y==0)&pred).sum());fn=int(((y==1)&~pred).sum());tn=int(((y==0)&~pred).sum())
    prec=tp/(tp+fp) if tp+fp else 0.;rec=tp/(tp+fn) if tp+fn else 0.
    return {"tn":tn,"fp":fp,"fn":fn,"tp":tp,"precision":prec,"recall":rec,"accuracy":(tp+tn)/len(y),"f1":2*prec*rec/(prec+rec) if prec+rec else 0.}
def predict(obj,values):
    x=np.asarray(values,dtype=float)
    if obj["type"]=="logistic":
        z=obj["intercept"]+np.dot((x-np.asarray(obj["mean"]))/obj["scale"],obj["coef"])
        return float(1/(1+np.exp(-np.clip(z,-700,700))))
    scores=[]
    for tree in obj["trees"]:
        n=0
        while tree["left"][n]!=-1:
            n=tree["left"][n] if np.float32(x[tree["feature"][n]])<=tree["threshold"][n] else tree["right"][n]
        scores.append(tree["prob"][n])
    return float(np.mean(scores))
def heat(df,x,y, x_order=None,y_order=None):
    a=df.groupby([y,x],observed=True).churn.agg(rate="mean",n="size").reset_index()
    z=a.pivot(index=y,columns=x,values="rate")*100
    n=a.pivot(index=y,columns=x,values="n").reindex_like(z)
    if x_order:z=z.reindex(columns=x_order);n=n.reindex(columns=x_order)
    if y_order:z=z.reindex(index=y_order);n=n.reindex(index=y_order)
    txt=np.array([[f"{v:.1f}%<br>n={int(n.iloc[i,j])}" if pd.notna(v) else "—" for j,v in enumerate(row)] for i,row in enumerate(z.to_numpy())])
    fig=go.Figure(go.Heatmap(z=z.values,x=z.columns.astype(str),y=z.index.astype(str),text=txt,texttemplate="%{text}",customdata=n.values,
         colorscale=[[0,"#EAF4F2"],[.5,"#8ABFC1"],[1,"#176D78"]],zmin=0,zmax=100,
         hovertemplate="%{x} | %{y}<br>Churn rate: %{z:.1f}%<br>Records: %{customdata}<extra></extra>",colorbar=dict(ticksuffix="%")))
    return fig
i=PAGES.index(page);hero(*PAGE_INFO[i])
if i<3:
    st.caption(f"Active filters · {len(F):,} source records · descriptive sample rates, not population estimates")
    if F.empty:
        st.warning("No records match the selected filters. Choose at least one value in every category or reset filters.")
        st.stop()
if i==0:
    kpi([("Customer records",f"{len(F):,}"),("Churned records",f"{F.churn.sum():,}"),("Churn rate",f"{F.churn.mean():.2%}"),("Avg. subscription",f"{F.tenure.mean():.1f} mo")])
    a,b=st.columns([1,1.4])
    with a:
        with card("Outcome distribution","Share of observed records"):
            outcome=F.outcome.value_counts().reindex(["Retained","Churned"],fill_value=0)
            fig=go.Figure(go.Pie(labels=outcome.index,values=outcome.values,hole=.72,sort=False,marker_colors=[TEAL,CORAL],textinfo="percent",hovertemplate="%{label}: %{value:,} (%{percent})<extra></extra>"))
            fig.update_layout(annotations=[dict(text=f"<b>{F.churn.mean():.1%}</b><br>churn rate",x=.5,y=.5,font_size=17,showarrow=False)])
            chart(fig)
    with b:
        with card("Churn by activity status","Observed churn rate and record counts on hover"):
            chart(rate_chart(F,"status_label",["Active","Non-active"]))
    a,b=st.columns(2)
    with a:
        with card("Complaints & churn","Compare complaint and non-complaint groups"):
            chart(rate_chart(F,"complaint_label",["No complaint","Complaint"]),295)
    with b:
        with card("Subscription tenure","Churn rate by observed subscription months"):
            chart(rate_chart(F,"tenure_band",["0–11","12–23","24–35","36+"]),295)
    st.markdown("### What stands out")
    values=group(F,"complaint_label").set_index("complaint_label")
    if {"Complaint","No complaint"}<=set(values.index):
        gap=values.loc["Complaint","rate_pct"]-values.loc["No complaint","rate_pct"]
        note(f"Complaint records show <b>{values.loc['Complaint','rate_pct']:.1f}%</b> churn versus <b>{values.loc['No complaint','rate_pct']:.1f}%</b> without complaints ({gap:+.1f} percentage points). This is an association, not evidence of a causal effect.")
    st.caption("The dataset uses customer records without unique identifiers; repeated profiles are retained as observations.")
elif i==1:
    a,b=st.columns(2)
    with a:
        with card("Age group · churn rate","Ordinal age bands, not demographic targeting"):
            chart(rate_chart(F,"age_label",[f"Group {i}" for i in range(1,6)]))
    with b:
        with card("Tariff plan · customer mix","Absolute record counts by outcome"):
            chart(counts_chart(F,"plan_label",["Pay-as-you-go","Contract"]))
    a,b=st.columns(2)
    with a:
        with card("Tenure distribution","Retained versus churned records"):
            chart(box_chart(F,"tenure"))
    with b:
        with card("Plan × tenure","Churn rate; n = records in each cell"):
            chart(heat(F,"tenure_band","plan_label",["0–11","12–23","24–35","36+"],["Pay-as-you-go","Contract"]))
    with card("Customer value index by outcome","This is an index, not revenue, income or monetary loss"):
        chart(box_chart(F,"customer_value"))
    st.caption("Age Group maps exactly onto the provided Age field in this file. Both are excluded from the prediction model; age bands remain descriptive.")
elif i==2:
    a,b=st.columns(2)
    with a:
        with card("Call failure bands","Rates and sample counts by failure frequency"):
            chart(rate_chart(F,"failure_band",["0","1–5","6–10","11–20","21+"]))
    with b:
        with card("Complaint × activity","Churn rates and sample sizes for service-risk combinations"):
            chart(heat(F,"complaint_label","status_label",["No complaint","Complaint"],["Active","Non-active"]))
    a,b=st.columns(2)
    with a:
        with card("Call frequency by outcome"):
            chart(box_chart(F,"calls"))
    with b:
        with card("SMS frequency by outcome"):
            chart(box_chart(F,"sms"))
    with card("Usage & outcome correlations","Pearson correlation on numeric fields; ordinal coding affects interpretation."):
        cols=["call_failures","tenure","seconds","calls","sms","distinct_numbers","customer_value","charge_band","complaint","status","churn"]
        corr=F[cols].corr()
        fig=px.imshow(corr,x=[LABELS[k] for k in cols],y=[LABELS[k] for k in cols],zmin=-1,zmax=1,aspect="auto",color_continuous_scale=["#D66A5C","#F6F7FA","#16878A"],text_auto=".2f")
        fig.update_layout(margin=dict(l=12,r=12,t=10,b=80));fig.update_xaxes(tickangle=-40)
        chart(fig,465)
    note("Service complaints and activity status are strong descriptive signals. Do not infer that changing a single signal would necessarily reduce churn.")
elif i==3:
    m=pd.DataFrame(R["metrics"]); winner=R["winner"]; w=m[m.model==winner].iloc[0]
    kpi([("Training records",f"{R['train_n']:,}"),("Holdout records",f"{R['test_n']:,}"),("Winner · CV AP",f"{w.cv_ap:.3f}"),("Winner · test ROC-AUC",f"{w.auc:.3f}")])
    note(f"<b>Selected model: {winner}.</b> Highest mean average precision in four training-only grouped CV folds. Exact predictor profiles never cross train/test groups. Held-out metrics below are not used to select the winner.")
    a,b=st.columns(2)
    with a:
        with card("ROC curves","True positive rate vs false positive rate"):
            fig=go.Figure()
            for name,v in R["curves"].items():
                arr=np.asarray(v["roc"]);row=m[m.model==name].iloc[0]
                fig.add_trace(go.Scatter(x=arr[:,0],y=arr[:,1],mode="lines",name=f"{name} · {row.auc:.3f}",line=dict(color=MODEL_COLORS[name],width=2.4,dash="dash" if name=="No-skill baseline" else "solid")))
            fig.update_xaxes(title="False positive rate",range=[0,1]);fig.update_yaxes(title="True positive rate",range=[0,1.03]);chart(fig,350)
    with b:
        with card("Precision–recall curves","Average precision (AP); especially useful for imbalanced outcomes"):
            fig=go.Figure()
            for name,v in R["curves"].items():
                if name=="No-skill baseline":continue
                arr=np.asarray(v["pr"]);row=m[m.model==name].iloc[0]
                fig.add_trace(go.Scatter(x=arr[:,0],y=arr[:,1],mode="lines",name=f"{name} · {row.ap:.3f}",line=dict(color=MODEL_COLORS[name],width=2)))
            fig.add_hline(y=R["test_positive"]/R["test_n"],line_dash="dash",line_color=SLATE,annotation_text="Holdout prevalence")
            fig.update_xaxes(title="Recall",range=[0,1]);fig.update_yaxes(title="Precision",range=[0,1.03]);chart(fig,350)
    with card("Model comparison","CV AP is the selection metric. All other values use the independent holdout and threshold 0.50 where applicable."):
        table=m[["model","cv_ap","accuracy","precision","recall","f1","auc","ap","brier"]].rename(columns={"model":"Model","cv_ap":"CV AP","accuracy":"Accuracy","precision":"Precision","recall":"Recall","f1":"F1","auc":"ROC-AUC","ap":"Test AP","brier":"Brier loss"})
        st.dataframe(table,hide_index=True,use_container_width=True,column_config={c:st.column_config.NumberColumn(format="%.3f") for c in table.columns if c!="Model"})
        st.caption("Baseline predicts the training prevalence for every row; threshold 0.50 classifies all as retained.")
    st.markdown("### Interactive threshold explorer")
    a,b=st.columns([1,1.8])
    with a:
        choice=st.selectbox("Evaluation model",m.model.tolist(),index=m.model.tolist().index(winner))
        thr=st.slider("Decision threshold",.05,.95,.50,.05)
        stats=threshold_stats(R["labels"],R["predictions"][choice],thr)
        st.metric("Precision",pct(stats["precision"]));st.metric("Recall",pct(stats["recall"]));st.metric("F1",f"{stats['f1']:.3f}")
    with b:
        with card("Confusion matrix",f"Independent holdout · {choice} · threshold {thr:.2f}"):
            mat=[[stats["tn"],stats["fp"]],[stats["fn"],stats["tp"]]]
            fig=go.Figure(go.Heatmap(z=mat,x=["Predicted retained","Predicted churned"],y=["Actual retained","Actual churned"],text=mat,texttemplate="%{text}",textfont=dict(size=20),colorscale=[[0,"#E5F3F2"],[1,TEAL]],showscale=False))
            fig.update_yaxes(autorange="reversed");chart(fig,300)
    with card("Permutation importance · selected model","Mean decrease in holdout average precision after shuffling one feature; error bars show variation across eight repeats."):
        p=pd.DataFrame(R["importance"]).sort_values("mean")
        fig=go.Figure(go.Bar(x=p["mean"],y=p.feature,orientation="h",marker_color=TEAL,error_x=dict(type="data",array=p.sd,color=SLATE),hovertemplate="%{y}<br>AP decrease: %{x:.3f}<extra></extra>"))
        fig.update_xaxes(title="Average precision decrease");chart(fig,425)
    st.caption("The threshold explorer is descriptive. Do not choose a production threshold using the test set. Tune on validation data and validate again on a future sample. Importance is not causal.")
elif i==4:
    note("This simulator uses the frozen model trained on the UCI case study, not a production-grade calibrated probability estimator. Inputs must stay within observed ranges.")
    st.markdown("### Enter a hypothetical customer profile")
    cat_options={"complaint":{0:"No complaint",1:"Complaint"},"plan":{1:"Pay-as-you-go",2:"Contract"},"status":{1:"Active",2:"Non-active"}}
    with st.form("risk_form"):
        columns=st.columns(3);values={}
        for j,f in enumerate(R["schema"]):
            key=f["key"]
            with columns[j%3]:
                if key in cat_options:
                    opts=list(cat_options[key])
                    values[key]=st.selectbox(f["label"],opts,index=opts.index(int(f["default"])),format_func=lambda x,k=key:cat_options[k][x])
                elif key=="customer_value":
                    values[key]=st.number_input(f["label"],min_value=f["min"],max_value=f["max"],value=f["default"],step=1.0,format="%.2f")
                else:
                    values[key]=st.number_input(f["label"],min_value=int(f["min"]),max_value=int(f["max"]),value=int(f["default"]),step=1)
        thr=st.slider("Illustrative classification threshold",.05,.95,.50,.05)
        submitted=st.form_submit_button("Estimate churn risk",type="primary",use_container_width=True)
    if submitted:
        p=predict(R["model"],[values[k] for k in FEATURES])
        a,b=st.columns([1,1.2])
        with a:
            with card("Estimated model score"):
                fig=go.Figure(go.Indicator(mode="gauge+number",value=p*100,number={"suffix":"%","font":{"size":42}},gauge={"axis":{"range":[0,100]},"bar":{"color":CORAL if p>=thr else TEAL},"threshold":{"line":{"color":NAVY,"width":3},"value":thr*100},"steps":[{"range":[0,thr*100],"color":"#E0F1EF"},{"range":[thr*100,100],"color":"#F8E8E4"}]}))
                chart(fig,260)
        with b:
            with card("Model classification"):
                st.subheader("Above threshold" if p>=thr else "Below threshold")
                st.write(f"{R['winner']} · decision threshold {thr:.0%}")
                st.write("Investigate the profile and use service feedback for follow-up. Do not use the model to restrict access, pricing, or eligibility.")
                st.caption("A score is not a causal estimate or a guaranteed probability; hypothetical input combinations may be unlike observed customers.")
    else:
        st.info("Adjust the profile and press Estimate churn risk. Age variables are deliberately excluded from scoring.")
elif i==5:
    m=R["winner"];y=np.asarray(R["labels"]);p=np.asarray(R["predictions"][m])
    order=np.argsort(-p,kind="stable");n=len(y)
    st.caption(f"Independent holdout · {m} · {n:,} records · {int(y.sum())} recorded churn cases")
    share=st.slider("Outreach capacity (% of held-out records)",5,50,20,5)
    k=int(np.ceil(n*share/100));picked=y[order[:k]];hits=int(picked.sum());rec=hits/int(y.sum());precision=hits/k;baseline=y.mean();lift=precision/baseline
    kpi([("Records contacted",f"{k:,}"),("Observed churn cases captured",f"{hits}"),("Capture rate",pct(rec)),("Lift vs random",f"{lift:.2f}×")])
    a,b=st.columns(2)
    with a:
        with card("Cumulative gains","Fraction of churn cases captured vs fraction of records contacted"):
            xs=np.arange(0,n+1)/n*100;ys=np.r_[0,np.cumsum(y[order])]/y.sum()*100
            fig=go.Figure([go.Scatter(x=xs,y=ys,mode="lines",name=m,line=dict(color=TEAL,width=3)),go.Scatter(x=[0,100],y=[0,100],mode="lines",name="Random ranking",line=dict(color=SLATE,dash="dash"))])
            fig.add_trace(go.Scatter(x=[k/n*100],y=[rec*100],mode="markers",name="Selected capacity",marker=dict(size=12,color=CORAL)))
            fig.update_xaxes(title="Records contacted (%)");fig.update_yaxes(title="Churn captured (%)");chart(fig,350)
    with b:
        with card("Campaign targeting precision","Historical held-out outcomes; no treatment effect measured"):
            fig=go.Figure(go.Bar(x=["Random expectation","Selected high-score list"],y=[baseline*100,precision*100],marker_color=[SLATE,TEAL],text=[pct(baseline),pct(precision)],textposition="outside",cliponaxis=False))
            fig.update_yaxes(ticksuffix="%",title="Observed churn share",range=[0,min(125,max(40,precision*100*1.2))]);chart(fig,350)
    st.markdown("### Business recommendations")
    c=group(D,"complaint_label").set_index("complaint_label")
    st.write(f"**Improve service recovery.** Complaint records have {c.loc['Complaint','rate_pct']:.1f}% observed churn versus {c.loc['No complaint','rate_pct']:.1f}% for non-complaint records. Prioritize investigating unresolved service issues.")
    st.write("**Validate proactive outreach.** Run a randomized or controlled pilot comparing retention offers or support follow-up against a suitable control group. Track incremental retention, customer satisfaction and costs.")
    st.write("**Monitor reliability and fairness.** Recheck feature timestamps, calibration, drift and subgroup performance on a new time period. Age is excluded from the predictor, but proxy effects may remain.")
    st.caption("Capture rate and lift describe historical ranking. They do not estimate customers saved, ROI, incremental lift or guaranteed future performance.")
elif i==6:
    kpi([("Source rows",f"{Q['records']:,}"),("Source fields",str(Q["fields"])),("Missing cells",str(Q["null_cells"])),("Identical rows*",str(Q["identical_rows"]))])
    st.markdown("### Dataset audit")
    st.dataframe(pd.DataFrame([
      ["Complete duplicate rows",str(Q["identical_rows"]),"Retained: no unique customer ID."],
      ["Distinct predictor profiles",str(Q["distinct_model_profiles"]),"Same-profile rows grouped across all splits."],
      ["Profiles with conflicting outcomes",str(Q["conflicting_profiles"]),"Retained; identical observed features may have different labels."],
      ["Age + age group","Redundant","Both excluded from scoring; descriptive age bands only."],
      ["Charge band maximum",str(Q["charge_band_max"]),"Observed max differs from UCI description (0–9); preserved as recorded."],
      ["Train/test profile overlap",str(R["group_overlap"]),"Verified zero."]
      ],columns=["Check","Result","Handling"]),hide_index=True,use_container_width=True)
    st.caption("*Additional identical full rows beyond the first occurrence; not confirmed duplicate customers.")
    st.markdown("### Study design")
    st.write("UCI documents a 12-month case: predictor features summarize the first nine months, and the churn label is observed at month 12. There are no individual timestamps, so a true time-based split cannot be verified. The Activity status field is used as an observation-period feature; production deployment would require independent confirmation of its availability at scoring time.")
    st.write(f"Three models compared by mean cross-validation average precision (4 folds). A fifth group-aware fold is reserved as the holdout ({R['test_n']:,} records, {R['test_positive']} positives). Training / holdout are {R['train_n']:,} / {R['test_n']:,} records. Groups are exact predictor vectors, excluding all age variables and the label.")
    st.write("The dataset is historical and from one Iranian telecom provider. No unique IDs or transaction timestamps, no literal monetary revenue field, no causal outcomes or observed effect of retention interventions. The score simulator is an educational example, not a calibrated production model.")
    st.markdown("### Source & reproducibility")
    st.markdown("Iranian Churn [Dataset] (2020), UCI Machine Learning Repository. [DOI 10.24432/C5JW3Z](https://doi.org/10.24432/C5JW3Z) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Source file supplied by the project owner; variable names normalized for analysis.")
    st.download_button("Download normalized source dataset",D[list(LABELS)].to_csv(index=False).encode("utf-8"),file_name="customer_churn_normalized.csv",mime="text/csv")
    st.download_button("Download model metrics CSV",(ROOT/"outputs/model_metrics.csv").read_bytes(),file_name="model_metrics.csv",mime="text/csv")
    st.download_button("Download SQL analysis",(ROOT/"sql/analysis.sql").read_bytes(),file_name="analysis.sql",mime="text/plain")
    with st.expander("Preview source records"):
        st.dataframe(D[list(LABELS)].head(100),hide_index=True,use_container_width=True)
st.divider()
st.caption("Independent analytics portfolio · historical UCI case study · descriptive associations and held-out evaluation")
