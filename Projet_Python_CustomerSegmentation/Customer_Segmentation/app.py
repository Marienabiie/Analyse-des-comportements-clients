import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# ---------------------------------------------------------
# 1. CONFIGURATION DE LA PAGE
# ---------------------------------------------------------
st.set_page_config(
    page_title="Customer Segmentation RFM",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
RFM_PATH = BASE_DIR / "data" / "rfm_clean.csv"
FUNNEL_PATH = BASE_DIR / "data" / "cleaning_funnel.csv"

SEGMENT_COLORS = {
    "Clients fidèles à forte valeur": "#10B981",  # Vert émeraude
    "Clients réguliers": "#3B82F6",               # Bleu
    "Clients récents et occasionnels": "#F59E0B", # Ambre
    "Clients peu actifs": "#EF4444"               # Rouge
}

# ---------------------------------------------------------
# 2. CHARGEMENT LÉGER & MODÉLISATION K-MEANS
# ---------------------------------------------------------
@st.cache_data(show_spinner="Chargement des segments RFM...")
def load_and_cluster(rfm_path, funnel_path):
    # Chargement ultra-rapide (< 0.1s, ~150 Ko en mémoire)
    rfm = pd.read_csv(rfm_path)
    cleaning_funnel = pd.read_csv(funnel_path)

    reference_date = pd.to_datetime(rfm["ReferenceDate"].iloc[0])
    rfm = rfm.set_index("CustomerID")[["Recency", "Frequency", "Monetary"]]

    # Transformation Logarithmique & Standardisation
    variables = ["Recency", "Frequency", "Monetary"]
    rfm_log = np.log1p(rfm[variables])
    scaler = StandardScaler()
    rfm_scaled = scaler.fit_transform(rfm_log)
    rfm_scaled_df = pd.DataFrame(rfm_scaled, index=rfm.index, columns=variables)

    # Évaluation Elbow & Silhouette (k = 2 à 8) sur 4 338 lignes (< 0.3s)
    eval_metrics = []
    for k in range(2, 9):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        lbls = km.fit_predict(rfm_scaled)
        eval_metrics.append({
            "k": k,
            "Inertia": km.inertia_,
            "Silhouette": silhouette_score(rfm_scaled, lbls)
        })
    eval_df = pd.DataFrame(eval_metrics)

    # Modèle final k = 4
    model = KMeans(n_clusters=4, random_state=42, n_init=10)
    labels = model.fit_predict(rfm_scaled)

    rfm_final = rfm.copy()
    rfm_final["Cluster"] = labels

    # Attribution dynamique des noms de segments
    cluster_stats = rfm_final.groupby("Cluster").agg(
        Recency=("Recency", "median"),
        Frequency=("Frequency", "median"),
        Monetary=("Monetary", "median")
    )
    sorted_by_spend = cluster_stats.sort_values("Monetary", ascending=False).index.tolist()
    best_cluster = sorted_by_spend[0]
    second_cluster = sorted_by_spend[1]
    remaining = sorted_by_spend[2:]
    recent_cluster = cluster_stats.loc[remaining].sort_values("Recency", ascending=True).index[0]
    inactive_cluster = [c for c in remaining if c != recent_cluster][0]

    dynamic_names = {
        best_cluster: "Clients fidèles à forte valeur",
        second_cluster: "Clients réguliers",
        recent_cluster: "Clients récents et occasionnels",
        inactive_cluster: "Clients peu actifs"
    }

    rfm_final["Segment"] = rfm_final["Cluster"].map(dynamic_names)
    rfm_scaled_df["Segment"] = rfm_final["Segment"]
    score = silhouette_score(rfm_scaled, labels)

    # Profils agrégés + Part du Chiffre d'Affaires
    total_revenue = rfm_final["Monetary"].sum()
    profiles = rfm_final.groupby(["Cluster", "Segment"]).agg(
        Nombre_Clients=("Recency", "count"),
        Recency_Mediane=("Recency", "median"),
        Frequency_Mediane=("Frequency", "median"),
        Monetary_Mediane=("Monetary", "median"),
        CA_Total=("Monetary", "sum")
    ).reset_index()

    profiles["Pct_Clients"] = profiles["Nombre_Clients"] / len(rfm_final) * 100
    profiles["Pct_CA"] = profiles["CA_Total"] / total_revenue * 100
    profiles = profiles.sort_values("CA_Total", ascending=False)

    return (
        rfm_final, rfm_log, rfm_scaled_df,
        profiles, score, reference_date, cleaning_funnel, eval_df
    )


if not RFM_PATH.exists() or not FUNNEL_PATH.exists():
    st.error("Fichiers `rfm_clean.csv` ou `cleaning_funnel.csv` introuvables dans `data/`.")
    st.stop()

try:
    (
        rfm_final, rfm_log, rfm_scaled_df,
        profiles, score, reference_date, cleaning_funnel, eval_df
    ) = load_and_cluster(str(RFM_PATH), str(FUNNEL_PATH))
except Exception as error:
    st.error(f"Erreur lors du chargement : {error}")
    st.stop()

# ---------------------------------------------------------
# 3. BARRE LATÉRALE (NAVIGATION)
# ---------------------------------------------------------
st.sidebar.title("🛍️ Customer Analytics")
st.sidebar.caption("Segmentation RFM & Clustering K-Means")

page = st.sidebar.radio(
    "NAVIGATION DU PROJET",
    [
        "1. Vue d'ensemble (KPIs)",
        "2. Méthodologie & Validation ML",
        "3. Visualisations Avancées",
        "4. Explorateur de Segments",
        "5. Plan d'Action Marketing"
    ]
)

st.sidebar.divider()
st.sidebar.markdown("### 📌 Résumé du Modèle")
st.sidebar.success("**Algorithme :** K-Means ($k=4$)")
st.sidebar.info(f"**Silhouette Score :** `{score:.4f}`")
st.sidebar.write(f"**Clients actifs :** `{len(rfm_final):,}`")
st.sidebar.write(f"**Chiffre d'affaires :** `£{rfm_final['Monetary'].sum():,.0f}`")

# =========================================================
# PAGE 1 : VUE D'ENSEMBLE (DASHBOARD EXÉCUTIF)
# =========================================================
if page == "1. Vue d'ensemble (KPIs)":
    st.title("🛍️ Segmentation Client & Analyse RFM")
    st.caption(f"Date de référence : **{reference_date.strftime('%d/%m/%Y')}** | Dataset : *UCI Online Retail*")
    st.divider()

    raw_rows = int(cleaning_funnel.iloc[0]["Lignes"])
    clean_rows = int(cleaning_funnel.iloc[-1]["Lignes"])

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Transactions brutes", f"{raw_rows:,}")
    c2.metric("Transactions valides", f"{clean_rows:,}", f"-{100 - (clean_rows/raw_rows*100):.1f}% bruit")
    c3.metric("Clients segmentés", f"{len(rfm_final):,}")
    c4.metric("Chiffre d'affaires total", f"£{rfm_final['Monetary'].sum():,.0f}")
    c5.metric("Panier moyen client", f"£{rfm_final['Monetary'].median():,.0f}", "Médiane")

    st.divider()

    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Part des Clients vs Part du Chiffre d'Affaires (%)")
        pareto_df = profiles.melt(
            id_vars="Segment",
            value_vars=["Pct_Clients", "Pct_CA"],
            var_name="Métrique",
            value_name="Pourcentage"
        )
        pareto_df["Métrique"] = pareto_df["Métrique"].map({
            "Pct_Clients": "% des Clients",
            "Pct_CA": "% du Chiffre d'Affaires"
        })

        fig_pareto = px.bar(
            pareto_df,
            x="Segment",
            y="Pourcentage",
            color="Métrique",
            barmode="group",
            text_auto=".1f",
            color_discrete_sequence=["#94A3B8", "#10B981"]
        )
        fig_pareto.update_layout(xaxis_title="", yaxis_title="Pourcentage (%)", legend_title="")
        st.plotly_chart(fig_pareto, use_container_width=True)

    with col_right:
        st.subheader("Contribution au Chiffre d'Affaires (£)")
        fig_rev = px.pie(
            profiles,
            names="Segment",
            values="CA_Total",
            hole=0.5,
            color="Segment",
            color_discrete_map=SEGMENT_COLORS
        )
        fig_rev.update_traces(textposition="inside", textinfo="percent+label")
        st.plotly_chart(fig_rev, use_container_width=True)

    st.subheader("Tableau Synthétique des Profils RFM")
    display_profiles = profiles[[
        "Segment", "Nombre_Clients", "Pct_Clients",
        "Recency_Mediane", "Frequency_Mediane", "Monetary_Mediane", "CA_Total", "Pct_CA"
    ]].copy()
    display_profiles.columns = [
        "Segment", "Clients", "% Clients",
        "Recency Méd. (j)", "Frequency Méd.", "Monetary Méd. (£)", "CA Total (£)", "% CA"
    ]
    st.dataframe(
        display_profiles.style.format({
            "Clients": "{:,}",
            "% Clients": "{:.1f}%",
            "Recency Méd. (j)": "{:.0f}",
            "Frequency Méd.": "{:.0f}",
            "Monetary Méd. (£)": "£{:,.2f}",
            "CA Total (£)": "£{:,.2f}",
            "% CA": "{:.1f}%"
        }),
        use_container_width=True,
        hide_index=True
    )

# =========================================================
# PAGE 2 : MÉTHODOLOGIE & VALIDATION ML
# =========================================================
elif page == "2. Méthodologie & Validation ML":
    st.title("🔬 Pipeline Data Science & Validation du Modèle")
    st.write("Démonstration des étapes de préparation des données, correction de l'asymétrie et choix optimal du nombre de clusters.")
    st.divider()

    st.subheader("1. Entonnoir de Nettoyage des Données (Data Cleaning)")
    col_f1, col_f2 = st.columns([2, 1])
    with col_f1:
        fig_funnel = px.funnel(
            cleaning_funnel,
            x="Lignes",
            y="Étape",
            color_discrete_sequence=["#3B82F6"]
        )
        st.plotly_chart(fig_funnel, use_container_width=True)
    with col_f2:
        st.info(
            "**Règles appliquées :**\n"
            "- Suppression des doublons exacts\n"
            "- Exclusion des `CustomerID` manquants\n"
            "- Filtrage des factures annulées (`C...`)\n"
            "- Suppression des quantités/prix $\le 0$"
        )
        st.dataframe(cleaning_funnel, use_container_width=True, hide_index=True)

    st.divider()

    st.subheader("2. Correction de l'Asymétrie (Skewness) : Brut vs Log(1+x)")
    selected_var = st.selectbox("Choisir une variable RFM à inspecter :", ["Monetary", "Frequency", "Recency"])

    col_s1, col_s2 = st.columns(2)
    with col_s1:
        skew_raw = rfm_final[selected_var].skew()
        fig_raw = px.histogram(
            rfm_final, x=selected_var, nbins=50,
            title=f"{selected_var} Brut (Skewness = {skew_raw:.2f})",
            color_discrete_sequence=["#EF4444"]
        )
        st.plotly_chart(fig_raw, use_container_width=True)

    with col_s2:
        skew_log = rfm_log[selected_var].skew()
        fig_log = px.histogram(
            rfm_log, x=selected_var, nbins=50,
            title=f"{selected_var} après np.log1p() (Skewness = {skew_log:.2f})",
            color_discrete_sequence=["#10B981"]
        )
        st.plotly_chart(fig_log, use_container_width=True)

    st.divider()

    st.subheader("3. Justification du Choix k = 4 (Méthode du Coude & Silhouette)")
    col_k1, col_k2 = st.columns(2)

    with col_k1:
        fig_elbow = px.line(
            eval_df, x="k", y="Inertia", markers=True,
            title="Méthode du Coude (Inertie / WCSS)"
        )
        fig_elbow.add_vline(x=4, line_dash="dash", line_color="green", annotation_text="k = 4 retenu")
        st.plotly_chart(fig_elbow, use_container_width=True)

    with col_k2:
        fig_sil = px.line(
            eval_df, x="k", y="Silhouette", markers=True,
            title="Score de Silhouette par nombre de clusters"
        )
        fig_sil.add_vline(x=4, line_dash="dash", line_color="green", annotation_text="k = 4 retenu")
        st.plotly_chart(fig_sil, use_container_width=True)

# =========================================================
# PAGE 3 : VISUALISATIONS AVANCÉES
# =========================================================
elif page == "3. Visualisations Avancées":
    st.title("📊 Exploration Visuelle des Clusters")
    plot_data = rfm_final.reset_index()

    st.subheader("1. Représentation 3D des Segments (Recency × Frequency × Monetary)")
    st.caption("Faites pivoter et zoomez sur le graphique pour observer la séparation des 4 groupes dans l'espace RFM.")
    fig_3d = px.scatter_3d(
        plot_data,
        x="Recency",
        y="Frequency",
        z="Monetary",
        color="Segment",
        color_discrete_map=SEGMENT_COLORS,
        hover_name="CustomerID",
        log_y=True,
        log_z=True,
        opacity=0.7,
        height=600
    )
    fig_3d.update_traces(marker=dict(size=4))
    st.plotly_chart(fig_3d, use_container_width=True)

    st.divider()

    col_v1, col_v2 = st.columns(2)

    with col_v1:
        st.subheader("2. Snake Plot (Profils Standardisés)")
        snake_df = rfm_scaled_df.groupby("Segment")[["Recency", "Frequency", "Monetary"]].mean().reset_index()
        snake_melted = snake_df.melt(id_vars="Segment", var_name="Variable", value_name="Score_Z")

        fig_snake = px.line(
            snake_melted,
            x="Variable",
            y="Score_Z",
            color="Segment",
            markers=True,
            color_discrete_map=SEGMENT_COLORS
        )
        fig_snake.add_hline(y=0, line_dash="dot", line_color="gray")
        fig_snake.update_layout(yaxis_title="Écart à la moyenne (Z-score)")
        st.plotly_chart(fig_snake, use_container_width=True)

    with col_v2:
        st.subheader("3. Heatmap des Profils RFM (Z-Scores)")
        variables = ["Recency", "Frequency", "Monetary"]
        median_profiles = rfm_final.groupby("Segment")[variables].median()
        median_log = np.log1p(median_profiles)
        heatmap_data = (median_log - rfm_log.mean()) / rfm_log.std(ddof=0)

        fig_heat = go.Figure(
            data=go.Heatmap(
                z=heatmap_data.values,
                x=variables,
                y=heatmap_data.index.tolist(),
                colorscale="RdBu",
                zmid=0,
                text=np.round(heatmap_data.values, 2),
                texttemplate="%{text}"
            )
        )
        st.plotly_chart(fig_heat, use_container_width=True)

    st.divider()

    col_b1, col_b2 = st.columns(2)
    with col_b1:
        st.subheader("4. Recency vs Monetary (Échelle Log)")
        fig_scat = px.scatter(
            plot_data,
            x="Recency",
            y="Monetary",
            color="Segment",
            color_discrete_map=SEGMENT_COLORS,
            hover_name="CustomerID",
            hover_data=["Frequency"],
            log_x=True,
            log_y=True,
            opacity=0.6
        )
        st.plotly_chart(fig_scat, use_container_width=True)

    with col_b2:
        st.subheader("5. Distribution des Dépenses par Segment")
        fig_box = px.box(
            plot_data,
            x="Segment",
            y="Monetary",
            color="Segment",
            color_discrete_map=SEGMENT_COLORS,
            log_y=True
        )
        fig_box.update_layout(showlegend=False, xaxis_title="")
        st.plotly_chart(fig_box, use_container_width=True)

# =========================================================
# PAGE 4 : EXPLORATEUR DE SEGMENTS & RECHERCHE CLIENT
# =========================================================
elif page == "4. Explorateur de Segments":
    st.title("👥 Explorateur de Segments & Fiche Client")

    st.subheader("🔍 Rechercher un client spécifique")
    customer_ids = sorted(rfm_final.index.tolist())
    searched_id = st.selectbox("Entrez ou sélectionnez un CustomerID :", options=customer_ids)

    cust_row = rfm_final.loc[searched_id]
    st.info(
        f"**Client #{searched_id}** → Appartient au segment **{cust_row['Segment']}** | "
        f"Dernier achat il y a **{int(cust_row['Recency'])} jours** | "
        f"**{int(cust_row['Frequency'])} commandes** | "
        f"Total dépensé : **£{cust_row['Monetary']:,.2f}**"
    )

    st.divider()

    st.subheader("📂 Filtrer la base par Segment")
    selected_segment = st.selectbox(
        "Choisir un segment :",
        options=profiles["Segment"].tolist()
    )

    profile = profiles[profiles["Segment"] == selected_segment].iloc[0]
    customers = rfm_final[rfm_final["Segment"] == selected_segment].reset_index()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Clients dans ce segment", f"{int(profile['Nombre_Clients']):,}", f"{profile['Pct_Clients']:.1f}% du total")
    c2.metric("Recency médiane", f"{profile['Recency_Mediane']:.0f} jours")
    c3.metric("Frequency médiane", f"{profile['Frequency_Mediane']:.0f} achats")
    c4.metric("Monetary médian", f"£{profile['Monetary_Mediane']:,.2f}")

    st.dataframe(customers.sort_values("Monetary", ascending=False), use_container_width=True, hide_index=True)

    csv = customers.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        f"📥 Télécharger la liste CSV ({selected_segment})",
        data=csv,
        file_name=f"segment_{selected_segment.lower().replace(' ', '_')}.csv",
        mime="text/csv"
    )

# =========================================================
# PAGE 5 : PLAN D'ACTION MARKETING
# =========================================================
elif page == "5. Plan d'Action Marketing":
    st.title("💡 Recommandations Stratégiques & CRM")
    st.write("Activation marketing ciblée selon la valeur et le cycle de vie de chaque segment.")
    st.divider()

    strategy_cards = {
        "Clients fidèles à forte valeur": {
            "objectif": "Rétention & Effet Ambassadeur (VIP)",
            "actions": [
                "Créer un programme VIP exclusif (livraison gratuite illimitée, accès anticipé aux nouvelles collections).",
                "Mettre en place un système de parrainage récompensé.",
                "Solliciter leurs avis produits et études de satisfaction."
            ],
            "canal": "Email personnalisé + Invitations privées"
        },
        "Clients réguliers": {
            "objectif": "Montée en gamme (Up-sell & Cross-sell)",
            "actions": [
                "Recommander des produits complémentaires basés sur l'historique d'achat.",
                "Proposer des paliers de fidélité pour augmenter le panier moyen.",
                "Offrir des remises sur volume ou packs groupés."
            ],
            "canal": "Newsletter ciblée + Recommandations site web"
        },
        "Clients récents et occasionnels": {
            "objectif": "Onboarding & Deuxième achat rapide",
            "actions": [
                "Envoyer une séquence d'emails de bienvenue avec bon de réduction sur la 2e commande.",
                "Mettre en avant les best-sellers et garanties client.",
                "Créer un sentiment d'urgence (offre valable 14 jours)."
            ],
            "canal": "Automatisation Email (Marketing Automation)"
        },
        "Clients peu actifs": {
            "objectif": "Réactivation (Win-back) ou nettoyage de base",
            "actions": [
                "Lancer une campagne 'Vous nous manquez' avec offre promotionnelle agressive.",
                "Envoyer un court questionnaire pour comprendre les raisons du départ.",
                "Désinscrire les inactifs prolongés pour préserver la délivrabilité email."
            ],
            "canal": "Campagne Email de réactivation + Retargeting Ads"
        }
    }

    for _, row in profiles.iterrows():
        seg = row["Segment"]
        info = strategy_cards[seg]
        with st.expander(f"🎯 {seg} — {int(row['Nombre_Clients']):,} clients ({row['Pct_CA']:.1f}% du CA)", expanded=True):
            col_m1, col_m2 = st.columns([1, 2])
            with col_m1:
                st.markdown(f"**Objectif :** {info['objectif']}")
                st.markdown(f"**Canal prioritaire :** `{info['canal']}`")
                st.markdown(f"**Panier médian :** `£{row['Monetary_Mediane']:,.2f}`")
            with col_m2:
                st.markdown("**Actions recommandées :**")
                for act in info["actions"]:
                    st.write(f"✅ {act}")