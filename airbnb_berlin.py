# %% [markdown]
# # Airbnb Data Intelligence – Berlín
# **Pregunta de negocio:** ¿Qué tipo de alojamiento adquirir, en qué zonas invertir y qué características incorporar?

# %% Librerías y carga del dataset
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "kagglehub", "folium"])

import os, glob, re, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import kagglehub
import warnings
warnings.filterwarnings("ignore")   # oculta avisos de versiones (no afectan los resultados)

sns.set_theme(style="whitegrid")
pd.set_option("display.max_columns", 60)

path = kagglehub.dataset_download("mahmoudkhater99/berlin-airbnb-dataset")
csvs = glob.glob(os.path.join(path, "**", "*.csv"), recursive=True)
print(csvs)

# Elegimos el CSV que tenga precio y coordenadas (el de listings)
raw = None
for f in csvs:
    cols = pd.read_csv(f, nrows=0).columns
    if {"price", "latitude", "longitude"}.issubset(cols):
        if raw is None or os.path.getsize(f) > os.path.getsize(chosen):
            chosen = f
            raw = pd.read_csv(f, low_memory=False)
print("Archivo usado:", chosen)
# Si no cargó bien, súbelo manualmente:
# from google.colab import files; files.upload(); raw = pd.read_csv("listings.csv")

# %% [markdown]
# ## FASE I – Preparación y transformación de datos
# ### Actividad 1. Identificación de dimensiones

# %% Dimensiones, tipos, estadísticas y nulos
print("Dimensiones (filas, columnas):", raw.shape)
print("\nTipos de datos:\n", raw.dtypes.value_counts())
display(raw.dtypes.to_frame("tipo").T)
display(raw.describe().T)
nulos = (raw.isna().mean() * 100).sort_values(ascending=False).round(2)
display(nulos[nulos > 0].to_frame("% nulos"))
plt.figure(figsize=(8, 6))
nulos[nulos > 0].head(20).sort_values().plot.barh(color="tomato")
plt.title("Top 20 columnas con valores nulos (%)"); plt.xlabel("% nulos"); plt.show()

# %% [markdown]
# ### Actividad 2. Limpieza de información

# %% Limpieza
df = raw.copy()
n0 = len(df)

# 1) Duplicados
df = df.drop_duplicates()
if "id" in df: df = df.drop_duplicates(subset="id")

# 2) Precio a numérico ("$1,234.00" -> 1234.0)
df["price"] = pd.to_numeric(df["price"].astype(str).str.replace(r"[^0-9.]", "", regex=True), errors="coerce")

# 3) Fechas
for c in ["host_since", "last_review", "first_review", "last_scraped"]:
    if c in df: df[c] = pd.to_datetime(df[c], errors="coerce")

# 4) Columnas con >60% de nulos se eliminan
drop_cols = nulos[nulos > 60].index.tolist()
df = df.drop(columns=[c for c in drop_cols if c in df and c not in ("last_review",)])

# 5) Imputación de variables de capacidad con la mediana
for c in ["bedrooms", "beds", "bathrooms", "accommodates"]:
    if c in df: df[c] = df[c].fillna(df[c].median())

# 6) Precios inválidos, estancias largas y outliers
df = df[df["price"].notna() & (df["price"] > 0)]
print("Sin precio:", n0 - len(df), "| con minimum_nights > 30 (no turísticos):", (df["minimum_nights"] > 30).sum())
df = df[df["minimum_nights"] <= 30]          # alquileres turísticos (no estancias largas)
p99 = df["price"].quantile(0.99)
df = df[df["price"] <= p99].copy()
print(f"Filas: {n0} -> {len(df)} | corte de outliers (p99) = {p99:.0f}")

# Nombres de columnas según el dataset
NB = "neighbourhood_cleansed" if "neighbourhood_cleansed" in df else "neighbourhood"
if "neighbourhood_group_cleansed" in df: print("Distritos:", df["neighbourhood_group_cleansed"].nunique())
print("Columna de barrio:", NB)

# %% [markdown]
# ### Actividad 3. Ingeniería de características

# %% Variables nuevas
def parse_amenities(x):
    if pd.isna(x): return []
    s = str(x).strip()
    try: return [a.strip().lower() for a in json.loads(s)]
    except Exception:
        return [a.strip(' "\'').lower() for a in s.strip("{}[]").split(",") if a.strip()]

ref = df["last_scraped"].max() if "last_scraped" in df else df["last_review"].max()
print("Fecha de referencia:", ref)

# 1) amenities_count
df["amenities_list"] = df["amenities"].apply(parse_amenities) if "amenities" in df else [[]] * len(df)
df["amenities_count"] = df["amenities_list"].str.len()

# 2) host_experience_years
if "host_since" in df:
    df["host_experience_years"] = ((ref - df["host_since"]).dt.days / 365.25).clip(lower=0)

# 3) review_recency (meses desde la última reseña)
if "last_review" in df:
    df["review_recency"] = (ref - df["last_review"]).dt.days / 30.44

# 4) price_segment (terciles de precio)
df["price_segment"] = pd.qcut(df["price"], 3, labels=["Económico", "Intermedio", "Premium"])

# 5) host_portfolio
hl = next((c for c in ["calculated_host_listings_count", "host_total_listings_count", "host_listings_count"] if c in df), None)
if hl is None and "host_id" in df:
    df["_hl"] = df.groupby("host_id")["id"].transform("size"); hl = "_hl"
df["host_portfolio"] = pd.cut(df[hl], [0, 1, 5, np.inf], labels=["Individual (1)", "Pequeño (2-5)", "Profesional (6+)"])

# 6) price_per_person
df["price_per_person"] = df["price"] / df["accommodates"].replace(0, np.nan)

# 7) Ingreso anual estimado (modelo tipo "San Francisco" de Inside Airbnb):
#    reservas ≈ reseñas últimos 12 meses / 0.5 ; ocupación = reservas × estancia / 365 (tope 70%)
df["est_occupancy"] = ((df["number_of_reviews_ltm"] / 0.5) * df["minimum_nights"].clip(lower=3) / 365).clip(upper=0.7)
df["est_revenue"] = df["price"] * 365 * df["est_occupancy"]

nuevas = ["amenities_count", "host_experience_years", "review_recency", "price_segment", "host_portfolio", "price_per_person", "est_occupancy", "est_revenue"]
display(df[[c for c in nuevas if c in df]].describe(include="all").T)

# %% [markdown]
# ## FASE II – Análisis estadístico y visualización
# ### Actividad 4. Distribución y comportamiento de los precios

# %% Distribución de precios
fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
sns.histplot(df["price"], bins=50, kde=True, ax=ax[0], color="steelblue")
ax[0].axvline(df["price"].median(), color="red", ls="--", label=f"Mediana {df['price'].median():.0f}")
ax[0].set_title("Distribución del precio por noche"); ax[0].legend()
sns.histplot(np.log1p(df["price"]), bins=50, kde=True, ax=ax[1], color="seagreen")
ax[1].set_title("Precio (escala log)")
plt.tight_layout(); plt.show()
display(df["price"].describe().to_frame().T)

# %% Precio por tipo de alojamiento
order = df.groupby("room_type")["price"].median().sort_values(ascending=False).index
plt.figure(figsize=(10, 5))
sns.boxplot(data=df, x="room_type", y="price", order=order, palette="Set2")
plt.title("Precio por noche según tipo de alojamiento"); plt.xticks(rotation=15); plt.show()
display(df.groupby("room_type")["price"].agg(["count", "median", "mean", "std"]).round(1))

# %% [markdown]
# ### Actividad 5. Comparación de características

# %% Capacidad vs precio
fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
sns.scatterplot(data=df.sample(min(5000, len(df)), random_state=1), x="accommodates", y="price", alpha=.3, ax=ax[0])
ax[0].set_title("Capacidad vs precio")
(df.groupby("accommodates")["price"].median().loc[:10]).plot(kind="bar", ax=ax[1], color="darkorange")
ax[1].set_title("Precio mediano por capacidad"); ax[1].set_ylabel("Precio mediano")
plt.tight_layout(); plt.show()

# %% Amenities
fig, ax = plt.subplots(1, 2, figsize=(14, 4.5))
sns.scatterplot(data=df.sample(min(5000, len(df)), random_state=1), x="amenities_count", y="price", alpha=.3, ax=ax[0])
ax[0].set_title("Cantidad de amenities vs precio")
df["amen_bin"] = pd.qcut(df["amenities_count"], 4, duplicates="drop")
df.groupby("amen_bin", observed=True)["price"].median().plot(kind="bar", ax=ax[1], color="teal")
ax[1].set_title("Precio mediano por cuartil de amenities")
plt.tight_layout(); plt.show()

# Amenities específicos que más se asocian a mayor precio
from collections import Counter
cnt = Counter(a for l in df["amenities_list"] for a in set(l))
cand = [a for a, k in cnt.items() if 0.10 * len(df) < k < 0.90 * len(df)]
res = []
for a in cand:
    tiene = df["amenities_list"].apply(lambda l: a in l)
    res.append((a, tiene.mean() * 100, df.loc[tiene, "price"].median(), df.loc[~tiene, "price"].median()))
am = pd.DataFrame(res, columns=["amenity", "% propiedades", "mediana_con", "mediana_sin"])
am["prima_precio"] = am["mediana_con"] - am["mediana_sin"]
top_am = am.sort_values("prima_precio", ascending=False).head(15)
display(top_am.round(1))
plt.figure(figsize=(9, 5))
sns.barplot(data=top_am, y="amenity", x="prima_precio", color="slateblue")
plt.title("Amenities asociados a mayor precio mediano (€ extra)"); plt.show()

# %% Anfitriones
fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
sns.boxplot(data=df, x="host_portfolio", y="price", ax=ax[0], palette="Pastel1"); ax[0].set_title("Precio según portafolio del anfitrión")
ax[0].tick_params(axis="x", rotation=15)
if "host_is_superhost" in df:
    sns.boxplot(data=df, x="host_is_superhost", y="price", ax=ax[1], palette="Pastel2"); ax[1].set_title("Superhost vs precio")
if "host_experience_years" in df:
    sns.regplot(data=df.sample(min(4000, len(df)), random_state=1), x="host_experience_years", y="price", scatter_kws={"alpha": .2}, line_kws={"color": "red"}, ax=ax[2])
    ax[2].set_title("Experiencia del anfitrión vs precio")
plt.tight_layout(); plt.show()
display(df.groupby("host_portfolio", observed=True)["price"].agg(["count", "median"]))

# %% [markdown]
# ## FASE III – Análisis avanzado
# ### Matriz de correlaciones

# %% Correlaciones
num = [c for c in ["price", "accommodates", "bedrooms", "beds", "bathrooms", "amenities_count", "host_experience_years",
                   "review_recency", "number_of_reviews", "review_scores_rating", "reviews_per_month", "availability_365",
                   "minimum_nights", hl] if c in df]
plt.figure(figsize=(10, 8))
sns.heatmap(df[num].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Matriz de correlaciones"); plt.show()

# %% [markdown]
# ### Análisis geoespacial

# %% Mapa de densidad y mapa de precios (estáticos, aptos para el informe)
fig, ax = plt.subplots(1, 2, figsize=(16, 7))
hb = ax[0].hexbin(df["longitude"], df["latitude"], gridsize=45, cmap="YlOrRd", mincnt=1)
plt.colorbar(hb, ax=ax[0], label="N° de propiedades"); ax[0].set_title("Densidad geográfica de propiedades")
sc = ax[1].scatter(df["longitude"], df["latitude"], c=df["price"], cmap="viridis", s=5, alpha=.6,
                   vmax=df["price"].quantile(0.95))
plt.colorbar(sc, ax=ax[1], label="Precio por noche"); ax[1].set_title("Mapa geográfico de precios")
for a in ax: a.set_xlabel("Longitud"); a.set_ylabel("Latitud")
plt.tight_layout(); plt.show()

# %% Mapas interactivos (opcional)
import folium
from folium.plugins import HeatMap
m = folium.Map(location=[df["latitude"].mean(), df["longitude"].mean()], zoom_start=11, tiles="CartoDB positron")
HeatMap(df[["latitude", "longitude"]].sample(min(8000, len(df)), random_state=1).values.tolist(), radius=8).add_to(m)
m

# %% Análisis de competencia: top 10 barrios
top10 = df[NB].value_counts().head(10)
tab10 = df[df[NB].isin(top10.index)].groupby(NB).agg(propiedades=("price", "size"), precio_mediano=("price", "median"))\
          .sort_values("propiedades", ascending=False)
display(tab10)
fig, ax = plt.subplots(1, 2, figsize=(15, 5))
top10.sort_values().plot.barh(ax=ax[0], color="indianred"); ax[0].set_title("Top 10 barrios con más propiedades")
tab10["precio_mediano"].sort_values().plot.barh(ax=ax[1], color="steelblue"); ax[1].set_title("Precio mediano en esos barrios")
plt.tight_layout(); plt.show()

# %% [markdown]
# ## FASE IV – Decisión empresarial: oportunidades de inversión

# %% Score de oportunidad por barrio
demanda = "reviews_per_month" if "reviews_per_month" in df else "number_of_reviews"
g = df.groupby(NB).agg(propiedades=("price", "size"), precio_mediano=("price", "median"),
                       ingreso_anual_est=("est_revenue", "median"), ocupacion_est=("est_occupancy", "mean"),
                       rating=("review_scores_rating", "mean"))
g = g[g["propiedades"] >= 50].copy()   # solo barrios con muestra suficiente
r = g.rank(pct=True)
# Más ingreso estimado, mejor rating, más precio y MENOS competencia = mejor oportunidad
g["score"] = (0.50 * r["ingreso_anual_est"] + 0.20 * r["rating"] + 0.15 * r["precio_mediano"] + 0.15 * (1 - r["propiedades"])).round(3)
ranking = g.sort_values("score", ascending=False)
display(ranking.head(10).round(2))
plt.figure(figsize=(9, 5))
ranking.head(10)["score"].sort_values().plot.barh(color="seagreen")
plt.title("Top 10 barrios con mayor score de oportunidad"); plt.show()

# %% Qué tipo de propiedad comprar
df["bedrooms_r"] = df["bedrooms"].clip(upper=4)
tipo = df.groupby(["room_type", "bedrooms_r"]).agg(n=("price", "size"), precio_mediano=("price", "median"),
        precio_por_persona=("price_per_person", "median"), ocupacion_est=("est_occupancy", "mean"),
        ingreso_anual_est=("est_revenue", "median")).reset_index()
tipo = tipo[tipo["n"] >= 50].sort_values("ingreso_anual_est", ascending=False)
display(tipo.head(10).round(2))
plt.figure(figsize=(9, 5))
t = tipo.head(8).assign(config=lambda d: d["room_type"] + " · " + d["bedrooms_r"].astype(int).astype(str) + " hab")
sns.barplot(data=t, y="config", x="ingreso_anual_est", color="goldenrod"); plt.title("Ingreso anual estimado mediano por tipo de propiedad"); plt.show()

# Segmento Premium: ¿qué lo diferencia?
display(df.groupby("price_segment", observed=True)[["accommodates", "bedrooms", "bathrooms", "amenities_count",
        "review_scores_rating", "est_occupancy", "est_revenue"]].mean().round(2))

# %% [markdown]
# ## 5. STORYTELLING – Interpretación obligatoria
# Para CADA gráfico escribe (3-4 líneas): **qué se observa → por qué ocurre → qué implica para la inversión**,
# citando números de las tablas (medianas, correlaciones, % de diferencia).
