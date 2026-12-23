# 🛍️ Analyse des comportements clients — Segmentation avec K-Means

**Projet réalisé dans le cadre du module Python pour Data Science**

**Réalisé par :**
- Hajar Farid
- Mohammed Tchichi

**Groupe :** 6

---

## 📌 1. Présentation du projet

Ce projet consiste à analyser les comportements d'achat des clients d'une boutique en ligne et à identifier automatiquement des groupes de clients ayant des habitudes similaires grâce à l'algorithme de Machine Learning **K-Means**.

L'objectif est d'exploiter les données transactionnelles pour mieux comprendre les différents profils de clients et proposer des stratégies marketing adaptées à chaque segment.

Le projet repose sur une approche de **Machine Learning non supervisé**, utilisant les indicateurs RFM (Recency, Frequency, Monetary).

## 🎯 2. Objectifs du projet

- Explorer et comprendre un dataset transactionnel.
- Nettoyer et préparer les données.
- Construire les indicateurs comportementaux RFM.
- Analyser et visualiser les distributions des variables.
- Appliquer une transformation logarithmique et une standardisation.
- Utiliser K-Means pour segmenter les clients.
- Évaluer les résultats avec Elbow Method et Silhouette Score.
- Interpréter les segments et proposer des recommandations marketing.
- Développer une application interactive avec Streamlit.

## 📊 3. Dataset utilisé

Nous avons utilisé le dataset **Online Retail**, qui contient les transactions d'une boutique en ligne.

### Caractéristiques initiales

| Caractéristique | Valeur |
|---|---:|
| Nombre de transactions | 541 909 |
| Nombre de variables | 8 |
| Nombre de pays | 38 |
| Période | 01/12/2010 – 09/12/2011 |

### Variables principales

| Variable | Description |
|---|---|
| InvoiceNo | Numéro de facture |
| StockCode | Code du produit |
| Description | Description du produit |
| Quantity | Quantité achetée |
| InvoiceDate | Date de la facture |
| UnitPrice | Prix unitaire |
| CustomerID | Identifiant du client |
| Country | Pays du client |

## 🧹 4. Préparation et nettoyage des données

Plusieurs opérations ont été réalisées pour obtenir une base de données exploitable :

- Suppression des doublons exacts.
- Exclusion des transactions sans identifiant client.
- Exclusion des factures annulées.
- Suppression des quantités nulles ou négatives.
- Suppression des prix nuls ou négatifs.
- Création de la variable `TotalPrice`.

La variable TotalPrice est calculée comme suit :

\[
TotalPrice = Quantity \times UnitPrice
\]

### Résultat après nettoyage

| Caractéristique | Résultat |
|---|---:|
| Transactions conservées | 392 692 |
| Colonnes | 9 |
| Clients identifiés | 4 338 |
| Valeurs manquantes restantes | 0 |
| Doublons restants | 0 |

**Remarque :** les retours et les annulations ont été exclus. L'analyse porte donc sur les achats positifs et non sur les dépenses nettes après déduction des retours.

## 📈 5. Construction des indicateurs RFM

Pour analyser les comportements des clients, nous avons construit trois indicateurs :

**R — Recency**

Nombre de jours écoulés depuis le dernier achat du client. Plus cette valeur est faible, plus le client a acheté récemment.

**F — Frequency**

Nombre de factures distinctes effectuées par le client.

**M — Monetary**

Montant total dépensé par le client, calculé à partir de TotalPrice.

La date de référence utilisée pour calculer Recency est le 10 décembre 2011.

Après agrégation des transactions par `CustomerID`, nous obtenons un tableau contenant une seule ligne par client et trois variables RFM.

## ⚙️ 6. Préparation des variables

Avant d'appliquer K-Means, plusieurs opérations ont été réalisées.

### Analyse exploratoire (EDA)

Nous avons utilisé :
- Histogrammes pour étudier les distributions.
- Boxplots pour détecter les valeurs extrêmes.
- Skewness pour mesurer l'asymétrie.

### Transformation logarithmique

Une transformation logarithmique a été appliquée pour réduire l'asymétrie positive des variables.

\[
X' = \log(1+X)
\]

Par exemple, le Skewness de Frequency est passé de 12,07 à 1,21.

### Standardisation

Nous avons utilisé `StandardScaler` pour mettre les variables sur une échelle comparable.

\[
Z = \frac{X-\mu}{\sigma}
\]

Après standardisation, les moyennes sont proches de 0 et les écarts-types sont égaux à 1.

## 🤖 7. Modélisation avec K-Means

Nous avons utilisé l'algorithme **K-Means**, appartenant à la catégorie du Machine Learning non supervisé.

Son fonctionnement repose sur :

1. Le choix du nombre de clusters.
2. L'initialisation des centroïdes.
3. L'affectation des clients au centroïde le plus proche.
4. Le recalcul des centroïdes.
5. La répétition jusqu'à stabilisation.

### Choix du nombre de clusters

Deux méthodes ont été utilisées :

- **Elbow Method :** pour étudier la diminution de l'inertie et identifier le coude.
- **Silhouette Score :** pour évaluer la cohésion et la séparation des groupes.

Le meilleur Silhouette Score a été obtenu pour K = 2, avec une valeur de **0,4328**.

Cependant, nous avons retenu **K = 4**, avec un score de **0,3375**, afin d'obtenir une segmentation plus détaillée et des profils commerciaux plus faciles à interpréter.

| K | Silhouette Score |
|---:|---:|
| 2 | 0.4328 |
| 3 | 0.3365 |
| 4 | 0.3375 |
| 5 | 0.3162 |
| 6 | 0.3124 |
| 7 | 0.3092 |
| 8 | 0.3033 |
| 9 | 0.2811 |
| 10 | 0.2767 |

### Paramètres du modèle final

```python
KMeans(
    n_clusters=4,
    random_state=42,
    n_init=10
)
```

## 🧩 8. Résultats de la segmentation

Le modèle final a identifié quatre segments parmi les 4 338 clients.

| Cluster | Nombre de clients | Pourcentage |
|---|---:|---:|
| 0 | 713 | 16.44 % |
| 1 | 1 622 | 37.39 % |
| 2 | 837 | 19.29 % |
| 3 | 1 166 | 26.88 % |

### Interprétation des segments

**Cluster 0 — Clients fidèles à forte valeur**

- Recency médiane : 8 jours.
- Frequency médiane : 10 commandes.
- Monetary médian : 3 722,82.

Recommandation : programmes de fidélité et avantages VIP.

**Cluster 1 — Clients peu actifs**

- Recency médiane : 174,5 jours.
- Frequency médiane : 1 commande.
- Monetary médian : 296,09.

Recommandation : campagnes de réactivation et offres ciblées.

**Cluster 2 — Clients récents et occasionnels**

- Recency médiane : 17 jours.
- Frequency médiane : 2 commandes.
- Monetary médian : 480,31.

Recommandation : encourager les achats répétés et proposer des produits complémentaires.

**Cluster 3 — Clients réguliers à valeur intermédiaire**

- Recency médiane : 57 jours.
- Frequency médiane : 4 commandes.
- Monetary médian : 1 345,20.

Recommandation : offres personnalisées et actions de fidélisation.

## ✅ 9. Évaluation de la stabilité

Nous avons utilisé l'**Adjusted Rand Index (ARI)** pour comparer les segmentations obtenues avec différentes initialisations de K-Means.

Les scores obtenus sont compris entre :

- ARI minimum : 0,9223.
- ARI maximum : 1,0000.

Ces résultats indiquent une forte similarité entre les segmentations testées. Ils évaluent la stabilité liée aux initialisations sur les mêmes données, et non la stabilité sur d'autres périodes.

## 💻 10. Application interactive avec Streamlit

Pour rendre les résultats accessibles et faciles à explorer, nous avons développé une application avec **Streamlit**.

L'application propose quatre sections principales :

| Section | Fonctionnalités |
|---|---|
| Dashboard | Indicateurs clés et répartition des clients |
| Analyse des segments | Exploration des profils RFM et des clients |
| Visualisations | Graphiques interactifs et comparaison des clusters |
| Recommandations | Suggestions marketing adaptées aux segments |

## 🛠️ 11. Technologies et bibliothèques utilisées

| Technologie | Utilisation |
|---|---|
| Python | Langage principal |
| Pandas | Manipulation des données |
| NumPy | Calculs numériques |
| Matplotlib | Visualisation |
| Seaborn | Analyse statistique |
| Scikit-learn | Standardisation et K-Means |
| Plotly | Graphiques interactifs |
| Streamlit | Interface web |
| Openpyxl | Lecture du fichier Excel |

## 📁 12. Structure du projet

```text
Customer_Segmentation/
│
├── .venv/
│
├── data/
│   ├── cleaning_funnel.csv
│   ├── Online_Retail.xlsx
│   └── rfm_clean.csv
│
├── notebooks/
│   └── customer_segmentation.ipynb
│
└── results/
│
├── app.py
│
├── Presentation_Customer_Segmentation.pptx
├── Demo_Streamlit.mp4
├── requirements.txt
└── README.md
```

## 🚀 13. Installation et exécution

### Prérequis

- Python installé.
- Git.
- Visual Studio Code recommandé.

### 1. Cloner le repository

```bash
git clone https://github.com/Marienabiie/Analyse-des-comportements-clients.git
```

```bash
cd Customer_Segmentation
```

### 2. Créer un environnement virtuel

```bash
python -m venv .venv
```

### 3. Activer l'environnement

**Windows PowerShell :**

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Installer les dépendances

```bash
python -m pip install -r requirements.txt
```

### 5. Vérifier le dataset

Placer le fichier `Online_Retail.xlsx` dans le dossier `data/`.

### 6. Lancer l'application Streamlit

```bash
python -m streamlit run app.py
```

L'application sera accessible à l'adresse :

```text
http://localhost:8501
```

## 🎥 14. Démonstration de l'application

Une vidéo de démonstration présente le fonctionnement de notre application Streamlit et ses différentes fonctionnalités.

[▶️ Voir la démonstration Streamlit](./Projet_Python_CustomerSegmentation/streamlit_record.mp4)

## 📽️ 15. Présentation du projet

La présentation PowerPoint utilisée lors de notre soutenance est disponible ci-dessous.

[📥 Télécharger la présentation PowerPoint](./Projet_Python_CustomerSegmentation/Presentation_Customer_Segmentation.pptx)

## ⚠️ 16. Limites et perspectives

Malgré les résultats obtenus, notre approche présente quelques limites :

- Les données sont historiques et couvrent la période 2010–2011.
- Les transactions sans identifiant client ont été exclues.
- Les retours et les annulations ne sont pas intégrés dans le calcul des dépenses nettes.
- La segmentation repose uniquement sur les trois variables RFM.
- K-Means dépend du choix du nombre de clusters, de l'échelle des variables et des valeurs extrêmes.

### Perspectives d'amélioration

- Ajouter d'autres variables comportementales.
- Comparer K-Means avec d'autres algorithmes de clustering.
- Tester la stabilité sur plusieurs périodes et échantillons.
- Utiliser des données plus récentes.
- Améliorer et enrichir l'application interactive.

## 🎓 17. Conclusion

Ce projet nous a permis de mettre en pratique les principales étapes d'un travail de Data Science : exploration, nettoyage, préparation, modélisation, évaluation et interprétation.

Grâce aux indicateurs RFM et à l'algorithme K-Means, nous avons identifié quatre groupes de clients ayant des comportements d'achat différents.

Le développement de l'application Streamlit permet de rendre ces résultats plus accessibles et de proposer des stratégies marketing adaptées à chaque segment.

---

**Réalisé par : Hajar Farid & Mohammed Tchichi**

**Groupe 6 — Module Python pour Data Science**

Merci pour votre intérêt !
