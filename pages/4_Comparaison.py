import pandas as pd
import streamlit as st

from components import charts
from components.sidebar import render_sidebar
from components.tables import html_table, wilson_interval
from components.ui import callout, md, page_header, section, setup_page, show_chart
from config import PALETTE, REPRESENTATIONS, STUDENTS
from utils import integration
from utils.content import COMPARABILITY_NOTE, METHODS

setup_page("Comparaison")
render_sidebar()
page_header("Analyse comparative", "Ce que les chiffres permettent de dire sur les quatre représentations, et ce qu'ils ne "
                                   "permettent pas de dire.")

df, extras, warns = integration.get_results()
if df.empty:
    callout("Aucun résultat disponible.")
    st.stop()
test = df[df["protocol"] == "Test"].copy()
callout(COMPARABILITY_NOTE)
md("<div style='height:.6rem'></div>")

t1, t2, t3, t4 = st.tabs(["Performance globale", "Forces et limites", "Problème OOV", "Conclusions"])
pct = lambda v: f"{v * 100:.1f} %"

# ------------------------------------------------------------------ performance globale
with t1:
    g = test.groupby("representation", observed=True).agg(
        acc_moy=("accuracy", "mean"), f1_moy=("f1", "mean"), f1_min=("f1", "min"), f1_max=("f1", "max"),
        n_test=("n_test", "first")).reset_index()
    rows = []
    for _, r in g.iterrows():
        best_acc = float(test[test["representation"] == r["representation"]]["accuracy"].max())
        n = int(r["n_test"])
        lo, hi = wilson_interval(round(best_acc * n), n)
        rows.append({"Représentation": REPRESENTATIONS[r["representation"]]["label"], "_k": r["representation"],
                     "Étudiant": f"S{REPRESENTATIONS[r['representation']]['student']}",
                     "Accuracy moyenne": r["acc_moy"], "F1 moyenne": r["f1_moy"], "F1 min": r["f1_min"], "F1 max": r["f1_max"],
                     "Meilleure accuracy": best_acc, "IC 95 %": f"{lo * 100:.0f} à {hi * 100:.0f} %"})
    summary = pd.DataFrame(rows)
    a, b = st.columns(2, gap="large")
    with a:
        show_chart(charts.mean_with_spread(test, "f1", "F1 moyenne ± écart-type"), key="g_f1")
    with b:
        show_chart(charts.mean_with_spread(test, "accuracy", "Accuracy moyenne ± écart-type"), key="g_acc")
    colors = {r["Représentation"]: PALETTE[r["_k"]] for r in rows}
    html_table(summary.drop(columns="_k"),
               num={c: "{:.3f}".format for c in ("Accuracy moyenne", "F1 moyenne", "F1 min", "F1 max", "Meilleure accuracy")},
               bars={"F1 moyenne": (0, 1)}, dot_col="Représentation", dot_colors=colors, muted=("Étudiant", "IC 95 %"))
    st.caption("IC 95 % : intervalle de Wilson sur la meilleure accuracy, pour 16 livres de test. Sa largeur, de l'ordre de "
               "±20 points, montre que des représentations proches ne se distinguent pas statistiquement.")

    section("Écarts à une représentation de référence", "F1 de chaque représentation moins celle de la référence, classifieur par classifieur, en points.")
    ref = st.selectbox("Référence", list(REPRESENTATIONS), index=0, format_func=lambda k: REPRESENTATIONS[k]["label"])
    base = test[test["representation"] == ref].assign(model=lambda d: d["model"].astype(str)).set_index("model")["f1"]
    diff = test.assign(ref=test["model"].astype(str).map(base).astype(float))
    diff["Écart"] = (diff["f1"] - diff["ref"]) * 100
    pv = diff[diff["representation"] != ref].pivot_table(index="model", columns="rep_label", values="Écart", observed=True)
    if pv.empty:
        st.info("Pas d'autre représentation à comparer.")
    else:
        pv = pv.reset_index().rename(columns={"model": "Classifieur"})
        pv["Classifieur"] = pv["Classifieur"].astype(str)
        html_table(pv, num={c: "{:+.1f}".format for c in pv.columns if c != "Classifieur"})
        st.caption("Corpus différents : à lire comme une description, pas comme l'effet de la méthode.")

# ------------------------------------------------------------------ forces et limites
with t2:
    st.caption("Caractéristiques de chaque méthode d'après son principe et son implémentation, indépendamment des scores.")
    cols = st.columns(2, gap="medium")
    for i, key in enumerate(["wordcount", "tfidf", "word2vec", "hybrid"]):
        m = METHODS[key]
        with cols[i % 2]:
            md(f'<div class="spine" style="--accent:{PALETTE[key]};margin-bottom:1rem"><h4>{m["title"]}</h4>'
               '<div class="pn-title" style="margin-top:.8rem">Forces</div><ul style="margin:0;padding-left:1.1rem">'
               + "".join(f"<li style='color:#9CA5BD;font-size:.9rem'>{x}</li>" for x in m["strengths"]) +
               '</ul><div class="pn-title" style="margin-top:.8rem">Limites</div><ul style="margin:0;padding-left:1.1rem">'
               + "".join(f"<li style='color:#9CA5BD;font-size:.9rem'>{x}</li>" for x in m["limits"]) + "</ul></div>")

# ------------------------------------------------------------------ OOV
with t3:
    md('<p style="max-width:70ch">Un mot <b>OOV</b> (hors vocabulaire) est un mot du test absent du vocabulaire appris sur le train. '
       "En arabe, la flexion et les clitiques (articles, prépositions, pronoms collés au mot) multiplient les formes de surface : "
       "beaucoup de formes du test n'ont jamais été vues. Word Count, TF-IDF et Word2Vec ignorent ces mots. FastText les "
       "décompose en n-grammes de caractères et peut leur donner un vecteur.</p>")
    oov_rows = []
    for s in (1, 2, 3):
        o = (extras.get(s) or {}).get("oov")
        if not o:
            continue
        rep = {1: "wordcount", 2: "tfidf", 3: "word2vec"}[s]
        oov_rows.append({"Représentation": REPRESENTATIONS[rep]["label"], "_k": rep, "Étudiant": f"S{s}",
                         "Vocabulaire du train": o.get("vocabulary_size"),
                         "Tokens du test hors vocabulaire (%)": None if o.get("oov_token_rate") is None else o["oov_token_rate"] * 100,
                         "OOV moyen par livre (%)": None if o.get("oov_doc_mean") is None else o["oov_doc_mean"] * 100,
                         "Origine": o["source"]})
    oov_rows.append({"Représentation": "FastText / Hybride", "_k": "hybrid", "Étudiant": "S4", "Vocabulaire du train": None,
                     "Tokens du test hors vocabulaire (%)": None, "OOV moyen par livre (%)": None,
                     "Origine": "indisponible : le dépôt ne contient ni vocabulaire ni tokens"})
    odf = pd.DataFrame(oov_rows)
    ocol = {r["Représentation"]: PALETTE[r["_k"]] for r in oov_rows}
    f2 = lambda v: f"{v:.2f}"
    html_table(odf.drop(columns="_k"), num={"Vocabulaire du train": lambda v: f"{int(v):,}".replace(",", " "),
                                           "Tokens du test hors vocabulaire (%)": f2, "OOV moyen par livre (%)": f2},
               dot_col="Représentation", dot_colors=ocol, muted=("Étudiant", "Origine"))
    chart_rows = [{"label": f"{r['Représentation']} ({r['Étudiant']})", "color": PALETTE[r["_k"]],
                   "value": (r["OOV moyen par livre (%)"] if r["OOV moyen par livre (%)"] is not None
                             else r["Tokens du test hors vocabulaire (%)"]) / 100}
                  for r in oov_rows if r["Étudiant"] != "S4"]
    md("<div style='height:1rem'></div>")
    show_chart(charts.oov_bars(chart_rows, "Taux OOV moyen par livre, jeu de test"), key="oov")
    callout("<b>Définitions.</b> « OOV moyen par livre » : moyenne, sur les livres du test, de la part de tokens absents du "
            "vocabulaire du train (définition de S3). « Tokens du test hors vocabulaire » : part globale. Les valeurs de S1 et S2 "
            "sont calculées par l'interface avec la même règle, ce ne sont pas des chiffres des étudiants. Corpus et prétraitement "
            "diffèrent : les taux ne se comparent qu'à titre indicatif.", "info")
    section("Ce que montrent les résultats de S4, et ce qu'ils ne montrent pas")
    s4 = test[test["student"] == 4]
    if not s4.empty:
        show_chart(charts.grouped_bars(s4, "accuracy", "representation", "S4 : FastText seul et hybride"), key="s4")
    callout("Sur son corpus (économie / science-fiction, 16 livres de test), S4 obtient 100 % avec la plupart des classifieurs. "
            "Cela ne démontre pas que les sous-mots réduisent l'effet OOV : il n'y a pas d'expérience sans sous-mots sur le même "
            "corpus, le taux OOV de S4 n'est pas mesuré, et ce corpus est peut-être simplement plus facile à séparer. "
            "Preuve attendue : comparer Word2Vec et FastText sur le même corpus et le même découpage, et mesurer l'OOV.")

# ------------------------------------------------------------------ conclusions
with t4:
    best_rep = test.groupby("representation", observed=True)["f1"].mean().sort_values(ascending=False)
    section("Constats chiffrés", "Jeu de test, moyenne sur les cinq classifieurs.")
    rows = [{"Représentation": REPRESENTATIONS[k]["label"], "_k": k,
             "Étudiant": f"S{REPRESENTATIONS[k]['student']}",
             "Thèmes": " / ".join(STUDENTS[REPRESENTATIONS[k]["student"]]["themes"]), "F1 moyenne": float(v)}
            for k, v in best_rep.items()]
    ct = pd.DataFrame(rows)
    html_table(ct.drop(columns="_k"), num={"F1 moyenne": pct}, bars={"F1 moyenne": (0, 1)}, dot_col="Représentation",
               dot_colors={r["Représentation"]: PALETTE[r["_k"]] for r in rows}, muted=("Étudiant", "Thèmes"))
    mx = test.groupby("representation", observed=True)["accuracy"].max()
    a, b = st.columns(2, gap="large")
    with a:
        md('<div class="panel"><h4>Ce qui est établi</h4><ul>'
           "<li>Meilleure accuracy par représentation : " + ", ".join(f"{REPRESENTATIONS[k]['label']} {v * 100:.1f} %" for k, v in mx.items())
           + ". Le hasard donne 50 % (deux thèmes équilibrés).</li>"
           "<li>Les écarts entre classifieurs d'une même représentation tiennent souvent à une ou deux erreurs de classement.</li>"
           "<li>Les résultats de S1 et S4 sont recalculés par l'interface avec les mêmes classifieurs ; ceux de S2 et S3 sont lus "
           "dans leurs fichiers.</li></ul></div>")
    with b:
        md('<div class="panel"><h4>Ce qui n\'est pas établi</h4><ul>'
           "<li>Aucune méthode ne peut être déclarée meilleure : les quatre corpus sont différents.</li>"
           "<li>L'apport de FastText contre l'OOV n'est pas mesuré.</li>"
           "<li>Avec 16 livres de test, les intervalles de confiance se chevauchent largement.</li></ul></div>")
    md("<div style='height:1rem'></div>")
    callout("<b>Pour conclure proprement</b> : réévaluer les quatre représentations sur un corpus commun avec le même découpage, "
            "puis les comparer, par exemple avec une validation croisée répétée et un test de significativité.", "info")
    for w in warns:
        st.warning(w)
