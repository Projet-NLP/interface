# Interface Streamlit — Classification thématique de livres arabes

Tableau de bord du mini-projet NLP (Master 2 HPC) : corpus de livres arabes de safahat.org, quatre représentations
textuelles (Word Count, TF-IDF, Word2Vec, FastText/Hybride) et cinq classifieurs (SVM, Decision Tree, Random Forest, KNN,
Logistic Regression), d'après Sabri, El Beggar et Kissi (2022).

> **Règle d'or** : tout le code de l'interface est dans `interface/`. Aucun fichier, algorithme ou jeu de données des
> étudiants n'est modifié ; l'interface les **lit seulement**. Les seules écritures sont dans `interface/cache/`.

## Organisation attendue

```
Projet Nlp/
├── github/
│   ├── Saidoun-Ikram/     # Étudiant 1 — Word Count
│   ├── Boussaidi-raouf/   # Étudiant 3 — Word2Vec
│   └── Boumia_athmane/    # Étudiant 4 — FastText / Hybride
├── (Chibane-ramzi : Étudiant 2 — TF-IDF, voir ci-dessous)
└── interface/             # ce dossier
```

Les chemins sont définis dans `config.py`. Pour l'étudiant 2, l'interface cherche d'abord
`github/Chibane-ramzi`, puis le dossier voisin `../Chibane-ramzi`. Vous pouvez aussi imposer un chemin avec des variables
d'environnement : `NLP_S1_DIR`, `NLP_S2_DIR`, `NLP_S3_DIR`, `NLP_S4_DIR`.

## Installation

```bash
cd "Projet Nlp"
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS : source .venv/bin/activate
pip install -r interface/requirements.txt
```

## Lancement

Depuis le dossier qui contient `interface/` :

```bash
streamlit run interface/app.py
```

(Pour le thème sombre natif, vous pouvez aussi lancer depuis `interface/` : `streamlit run app.py`. Le thème est de toute
façon appliqué par la feuille de style `assets/style.css`.)

## Direction visuelle

Palette « encre et papier » : fond bleu nuit, texte blanc papier, une teinte par méthode (Word Count bleu azur,
TF-IDF safran, Word2Vec turquoise, FastText violet, Hybride rose garance), reprise partout comme légende (barre latérale,
tuiles, graphiques, tableaux). Les classifieurs et les métriques, qui ne sont pas des méthodes, utilisent une rampe
bleu-gris neutre. Typographie : Newsreader (titres), IBM Plex Sans (interface et chiffres), Amiri (livres arabes, RTL).
Les polices viennent de Google Fonts ; hors ligne, l'interface retombe sur Georgia et Segoe UI. L'origine des chiffres
est signalée par la forme de la pastille (pleine = sauvegardé, demi-pleine en pointillé = recalculé, vide = indisponible),
jamais par la couleur seule. Tous les tableaux sont en HTML thématique (RTL automatique pour l'arabe).

## Pages

| Page | Contenu |
|---|---|
| Accueil | Description, chiffres clés, équipe et contributions, visuels du corpus, aperçu des résultats |
| Corpus | Tableau filtrable, recherche, détail d'un livre (texte arabe RTL, texte prétraité), statistiques, prétraitement |
| Méthodes | Word Count, TF-IDF, Word2Vec et nouvelle représentation : principe, paramètres, résultats, OOV |
| Résultats | 5 classifieurs × représentations : Accuracy, Precision, Recall, F1, matrices de confusion, comparaisons Plotly |
| Comparaison | Performance globale avec intervalles de confiance, forces/limites, analyse OOV, conclusions prudentes |

## D'où viennent les chiffres

| Étudiant | Représentation | Source des métriques | Mention affichée |
|---|---|---|---|
| S1 | Word Count | Non sauvegardées par S1 : **réévaluées** à partir de `data/processed/books_preprocessed.jsonl` | recalculé |
| S2 | TF-IDF | `results/tables/student_2_tfidf_*.csv` | sauvegardé |
| S3 | Word2Vec Skip-gram et CBOW | `results/tables/student_3_word2vec_*.csv` et `student_3_word2vec_cbow_*.csv` | sauvegardé |
| S4 | FastText, Hybride | Non sauvegardées par S4 : **réévaluées** à partir de `data/vectorized/*.npy/.npz` | recalculé |

Le recalcul réutilise les mêmes classifieurs et paramètres que les scripts des étudiants (SVC linéaire, arbre,
forêt de 100 arbres, KNN k=5, régression logistique `max_iter=1000`, graine 42). Il prend quelques secondes la première
fois, puis le résultat est mis en cache dans `interface/cache/*.json` (bouton « Recalculer S1 et S4 » dans la barre
latérale pour le refaire). Les différences de version de scikit-learn peuvent faire varier légèrement certains
scores (surtout la forêt aléatoire).

Si un fichier manque, la valeur est affichée comme « indisponible » : **aucun résultat n'est inventé**.
Les taux OOV des quatre étudiants sont calculés avec la même définition (vocabulaire = tokens du train ; OOV = tokens du
test absents de ce vocabulaire) à partir de leur fichier prétraité (`data/processed/…`). Ces fichiers ne sont pas sur GitHub :
un étudiant qui les possède lance `python interface/tools/compute_oov.py` (par exemple S4) et commite le fichier créé dans
`interface/oov_snapshots/` pour que les autres le voient. Sans fichier ni instantané, la valeur reste « indisponible »
(S3 retombe sur le taux enregistré dans son CSV).

## Points d'attention scientifiques

- Les quatre étudiants ont des **thèmes différents** : leurs scores ne sont pas directement comparables.
- Le test contient 16 livres : une erreur = 6,25 points d'accuracy. Les intervalles de confiance sont larges.
- S4 utilise des métriques pondérées (identiques à l'accuracy sur un test équilibré) ; S1, S2, S3 des métriques binaires.
- Les textes de S3 et S4 ne sont pas dans leurs dépôts : la page Corpus ne montre que ce qui existe localement.

## Structure du code

```
interface/
├── app.py                # Accueil
├── config.py             # chemins, étudiants, palette
├── pages/                # 1_Corpus, 2_Methodes, 3_Resultats, 4_Comparaison
├── components/           # ui, sidebar, metrics, charts (Plotly), tables
├── utils/
│   ├── data_loader.py    # lecture des corpus
│   ├── results_loader.py # lecture/harmonisation des résultats, cache
│   ├── recompute.py      # réévaluation S1 / S4 (sans toucher à leur code)
│   ├── integration.py    # façade mise en cache pour les pages
│   └── content.py        # textes descriptifs des méthodes
├── tools/compute_oov.py  # instantanés OOV (à lancer par l'étudiant qui a les données)
├── oov_snapshots/        # résultats de compute_oov.py (à commiter)
├── assets/style.css      # thème sombre, support de l'arabe (RTL)
└── requirements.txt
```
