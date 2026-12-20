"""Ejecuta los cuatro experimentos de la evaluación U3 y genera evidencias."""
from pathlib import Path
import hashlib
import json
import platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.cluster import KMeans
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import IsolationForest, RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, completeness_score,
    confusion_matrix, f1_score, homogeneity_score, mean_squared_error, precision_score,
    r2_score, recall_score, roc_auc_score, silhouette_score)
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "datos"
OUT = ROOT / "resultados"
OUT.mkdir(exist_ok=True)
SEED = 42
plt.rcParams.update({"figure.facecolor": "white", "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 10})
NAVY, TEAL, GRAY = "#193452", "#16817A", "#9AA9B5"

def save(fig, name):
    fig.tight_layout(pad=1.5)
    fig.savefig(OUT / (name + ".png"), dpi=180, bbox_inches="tight")
    plt.close(fig)

def load(name, features, target, target_kind):
    path = DATA / name
    data = pd.read_csv(path)
    required = features + [target]
    if set(required) - set(data):
        raise ValueError(f"Faltan columnas de {name}: {set(required) - set(data)}")
    data = data[required].apply(pd.to_numeric, errors="raise")
    if data[target].isna().any():
        raise ValueError(f"El objetivo {target} tiene valores ausentes")
    if target_kind == "binary" and set(data[target].unique()) != {0, 1}:
        raise ValueError(f"Se esperaban etiquetas 0 y 1 en {target}")
    x = data[features]
    q1, q3 = x.quantile(.25), x.quantile(.75)
    iqr = q3 - q1
    outliers = (x.lt(q1-1.5*iqr) | x.gt(q3+1.5*iqr)).sum()
    desc = data.describe().T
    desc["faltantes"] = data.isna().sum()
    desc["fuera_rango_iqr"] = outliers
    desc.to_csv(OUT / f"eda_{path.stem}.csv", index_label="variable")
    meta = dict(archivo=name, filas=len(data), variables=features, objetivo=target,
                faltantes=int(data.isna().sum().sum()), duplicados_exactos=int(data.duplicated().sum()),
                extremos_iqr={k:int(v) for k,v in outliers.items()},
                distribucion={str(int(k)):int(v) for k,v in data[target].value_counts().sort_index().items()}
                if target_kind in ("binary", "cluster") else None,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    return x, data[target], meta

def pipeline(model, scale=True):
    steps = [SimpleImputer(strategy="median")]
    if scale:
        steps.append(StandardScaler())
    return make_pipeline(*steps, model)

def grid(model, params, x, y, cv, score, name):
    search = GridSearchCV(model, params, scoring=score, cv=cv, refit=True,
                          return_train_score=False, error_score="raise")
    search.fit(x, y)
    results = pd.DataFrame(search.cv_results_)[["params","mean_test_score","std_test_score","rank_test_score"]]
    results.to_csv(OUT / f"cv_{name}.csv", index=False)
    return search

def regress():
    x,y,m = load("ventas.csv", ["publicidad_clp_miles","visitas","precio_miles"], "ventas_unidades", "continuous")
    xt,xs,yt,ys = train_test_split(x,y,test_size=.25,random_state=SEED)
    cv = KFold(5, shuffle=True, random_state=SEED)
    base = grid(pipeline(DummyRegressor()), {}, xt, yt, cv, "neg_root_mean_squared_error", "reg_media")
    ridge = grid(pipeline(Ridge()), {"ridge__alpha":[.01,.1,1,10,100]}, xt, yt, cv,
                 "neg_root_mean_squared_error", "reg_ridge")
    rf = grid(pipeline(RandomForestRegressor(n_estimators=150, random_state=SEED, n_jobs=1), False),
              {"randomforestregressor__max_depth":[4,8,None],
               "randomforestregressor__min_samples_leaf":[2,5]}, xt,yt,cv,
              "neg_root_mean_squared_error","reg_bosque")
    options = {"Media":base,"Ridge":ridge,"Bosque aleatorio":rf}
    table = []
    for name,model in options.items():
        p = model.predict(xs)
        mse = mean_squared_error(ys,p)
        table.append(dict(modelo=name, rmse_cv=-model.best_score_, mse=mse, rmse=mse**.5, r2=r2_score(ys,p)))
    winner = max(["Ridge","Bosque aleatorio"],key=lambda k:options[k].best_score_)
    pred=options[winner].predict(xs)
    pd.DataFrame({"fila_original":xs.index,"real":ys,"estimado":pred,"residuo":ys-pred}).to_csv(OUT/"pred_regresion.csv",index=False)
    pd.DataFrame(table).to_csv(OUT/"metricas_regresion.csv",index=False)
    fig,axs=plt.subplots(1,2,figsize=(9,3.65))
    lo=min(ys.min(),pred.min()); hi=max(ys.max(),pred.max())
    axs[0].scatter(ys,pred,color=TEAL,alpha=.78); axs[0].plot([lo,hi],[lo,hi],color=GRAY,ls="--")
    axs[0].set(xlabel="Ventas reales (unidades)",ylabel="Ventas estimadas (unidades)",title="Observado y estimado")
    axs[1].scatter(pred,ys-pred,color=NAVY,alpha=.72); axs[1].axhline(0,color=GRAY,ls="--")
    axs[1].set(xlabel="Ventas estimadas (unidades)",ylabel="Residuo (unidades)",title="Residuos en prueba")
    save(fig,"01_regresion")
    return dict(eda=m,n_train=len(xt),n_test=len(xs),winner=winner,params=options[winner].best_params_,
                correlaciones={k:float(v) for k,v in xt.assign(ventas=yt).corr()["ventas"].drop("ventas").items()},table=table)

def classification():
    features = ["distancia","carga","demanda","trafico","clima"]
    x,y,m = load("pedidos.csv",features,"retraso","binary")
    xt,xs,yt,ys=train_test_split(x,y,test_size=.30,random_state=SEED,stratify=y)
    cv=StratifiedKFold(4,shuffle=True,random_state=SEED)
    base=grid(pipeline(DummyClassifier(strategy="most_frequent")),{},xt,yt,cv,"f1","cl_base")
    lr=grid(pipeline(LogisticRegression(max_iter=2000,random_state=SEED)),
            {"logisticregression__C":[.01,.1,1.,10.],"logisticregression__class_weight":[None,"balanced"]},
            xt,yt,cv,"f1","cl_logistica")
    rf=grid(pipeline(RandomForestClassifier(n_estimators=150,random_state=SEED,n_jobs=1),False),
            {"randomforestclassifier__max_depth":[4,8,None],"randomforestclassifier__class_weight":[None,"balanced"]},
            xt,yt,cv,"f1","cl_bosque")
    options={"Clase mayoritaria":base,"Regresión logística":lr,"Bosque aleatorio":rf}
    winner=max(["Regresión logística","Bosque aleatorio"],key=lambda k:options[k].best_score_)
    table=[]
    for name,model in options.items():
        p=model.predict(xs); prob=model.predict_proba(xs)[:,1]
        tn,fp,fn,tp=confusion_matrix(ys,p,labels=[0,1]).ravel()
        table.append(dict(modelo=name,f1_cv=model.best_score_,precision=precision_score(ys,p,zero_division=0),
                          recall=recall_score(ys,p),f1=f1_score(ys,p),roc_auc=roc_auc_score(ys,prob),
                          tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp)))
    model=options[winner]; pred=model.predict(xs); prob=model.predict_proba(xs)[:,1]
    pd.DataFrame(table).to_csv(OUT/"metricas_clasificacion.csv",index=False)
    pd.DataFrame({"fila_original":xs.index,"real":ys,"prediccion":pred,"prob_retraso":prob}).to_csv(OUT/"pred_clasificacion.csv",index=False)
    fig,ax=plt.subplots(figsize=(6.4,3.7))
    vc=y.value_counts().sort_index()
    bars=ax.bar(["A tiempo","Con retraso"],vc.values,color=[NAVY,TEAL],width=.54)
    ax.bar_label(bars,padding=4); ax.set(ylim=(0,max(vc)*1.18),ylabel="Número de pedidos",title="Distribución de la variable objetivo")
    save(fig,"00_eda_pedidos")
    fig,axs=plt.subplots(1,2,figsize=(9,3.8))
    ConfusionMatrixDisplay.from_predictions(ys,pred,labels=[0,1],display_labels=["A tiempo","Retraso"],
        colorbar=False,cmap="Blues",ax=axs[0])
    axs[0].set(xlabel="Clase predicha",ylabel="Clase real",title="Matriz de confusión")
    RocCurveDisplay.from_predictions(ys,prob,name=winner,ax=axs[1],color=TEAL)
    axs[1].plot([0,1],[0,1],ls="--",color=GRAY); axs[1].set(title="Curva ROC",xlabel="Tasa de falsos positivos",ylabel="Tasa de verdaderos positivos")
    save(fig,"02_clasificacion")
    return dict(eda=m,n_train=len(xt),n_test=len(xs),n_test_pos=int(ys.sum()),winner=winner,
                params=model.best_params_,table=table)

def three_way(x,y,stratify=False):
    xt,xh,yt,yh=train_test_split(x,y,test_size=.40,random_state=SEED,stratify=y if stratify else None)
    xv,xs,yv,ys=train_test_split(xh,yh,test_size=.50,random_state=SEED,stratify=yh if stratify else None)
    return xt,xv,xs,yt,yv,ys

def cluster():
    features=["frecuencia_normalizada","gasto_normalizado"]
    x,y,m=load("clientes.csv",features,"segmento_referencia","cluster")
    xt,xv,xs,_,_,ys=three_way(x,y)
    transform=make_pipeline(SimpleImputer(strategy="median"),StandardScaler()).fit(xt)
    zt,zv,zs=(transform.transform(z) for z in (xt,xv,xs))
    table=[]; models={}
    for k in range(2,7):
        model=KMeans(n_clusters=k,n_init=20,random_state=SEED).fit(zt)
        labels=model.predict(zv)
        score=silhouette_score(zv,labels) if 2 <= len(np.unique(labels)) < len(labels) else float("-inf")
        models[k]=model; table.append({"k":k,"silueta_validacion":score})
    k=max(table,key=lambda row:row["silueta_validacion"])["k"]
    p=models[k].predict(zs)
    stats=dict(k=k,silhouette=silhouette_score(zs,p),homogeneidad=homogeneity_score(ys,p),completitud=completeness_score(ys,p))
    profiles=xs.assign(grupo=p).groupby("grupo").agg(n=(features[0],"size"),
                frecuencia=(features[0],"mean"),gasto=(features[1],"mean")).reset_index()
    profiles.to_csv(OUT/"perfiles_clientes.csv",index=False)
    pd.DataFrame(table).to_csv(OUT/"cv_agrupamiento.csv",index=False)
    pd.DataFrame([stats]).to_csv(OUT/"metricas_agrupamiento.csv",index=False)
    pd.DataFrame({"fila_original":xs.index,"referencia":ys,"grupo":p}).to_csv(OUT/"pred_agrupamiento.csv",index=False)
    fig,axs=plt.subplots(1,2,figsize=(9,3.65))
    axs[0].plot([r["k"] for r in table],[r["silueta_validacion"] for r in table],marker="o",color=TEAL)
    axs[0].set(xlabel="Número de grupos",ylabel="Silueta",title="Selección con validación",xticks=list(range(2,7)))
    for group in sorted(set(p)):
        sel=xs.loc[p==group]; axs[1].scatter(sel[features[0]],sel[features[1]],label=f"Grupo {group}",s=26,alpha=.8)
    axs[1].set(xlabel="Frecuencia normalizada",ylabel="Gasto normalizado",title="Grupos en prueba")
    axs[1].legend(frameon=False,fontsize=8)
    save(fig,"03_agrupamiento")
    return dict(eda=m,n_train=len(xt),n_val=len(xv),n_test=len(xs),table=table,stats=stats,
                profiles=profiles.to_dict("records"))

def anomaly():
    x,y,m=load("operaciones.csv",["importe_relativo","frecuencia_relativa","horario_relativo"],"anomalia_real","binary")
    xt,xv,xs,_,yv,ys=three_way(x,y,True)
    transform=SimpleImputer(strategy="median").fit(xt)
    zt,zv,zs=(transform.transform(z) for z in (xt,xv,xs))
    table=[]; models={}
    for q in (.025,.05,.075,.10,.125,.15):
        model=IsolationForest(n_estimators=200,contamination=q,random_state=SEED,n_jobs=1).fit(zt)
        p=(model.predict(zv)==-1).astype(int)
        table.append(dict(contaminacion=q,f1_validacion=f1_score(yv,p,zero_division=0)))
        models[q]=model
    q=max(table,key=lambda row:row["f1_validacion"])["contaminacion"]
    p=(models[q].predict(zs)==-1).astype(int)
    tn,fp,fn,tp=confusion_matrix(ys,p,labels=[0,1]).ravel()
    stats=dict(contaminacion=q,deteccion=tp/(tp+fn),fpr=fp/(fp+tn),f1=f1_score(ys,p),
               tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp))
    pd.DataFrame(table).to_csv(OUT/"cv_anomalias.csv",index=False)
    pd.DataFrame([stats]).to_csv(OUT/"metricas_anomalias.csv",index=False)
    scores=-models[q].decision_function(zs)
    pd.DataFrame({"fila_original":xs.index,"real":ys,"alerta":p,"puntaje":scores}).to_csv(OUT/"pred_anomalias.csv",index=False)
    fig,axs=plt.subplots(1,2,figsize=(9,3.6))
    axs[0].plot([v["contaminacion"] for v in table],[v["f1_validacion"] for v in table],color=TEAL,marker="o")
    axs[0].set(xlabel="Contaminación",ylabel="F1",title="Comparación en validación")
    for label,color in [(0,NAVY),(1,TEAL)]:
        s=scores[ys.to_numpy()==label]
        axs[1].scatter(s,np.full(len(s),label),label=["Normal","Anomalía"][label],color=color,alpha=.67)
    axs[1].axvline(0,ls="--",color=GRAY,label="Umbral")
    axs[1].set(xlabel="Puntaje de anomalía",yticks=[0,1],yticklabels=["Normal","Anomalía"],title="Puntaje en prueba")
    save(fig,"04_anomalias")
    return dict(eda=m,n_train=len(xt),n_val=len(xv),n_test=len(xs),table=table,stats=stats)

def main():
    result=dict(semilla=SEED,python=platform.python_version(),sklearn=sklearn.__version__,
                numpy=np.__version__,pandas=pd.__version__,matplotlib=matplotlib.__version__,
                regresion=regress(),clasificacion=classification(),agrupamiento=cluster(),anomalias=anomaly())
    (OUT/"resumen.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    print(f"Evidencias generadas en {OUT}")

if __name__ == "__main__":
    main()

