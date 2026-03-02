"""
Pipeline Preditivo Industrial - Análise Exploratória de Dados (EDA)
=====================================================================
Criado por André Leardine

EDA é o processo de "conhecer seus dados" antes de modelar.
Assim como um engenheiro visita a obra antes de projetar,
um cientista de dados EXPLORA os dados antes de criar modelos.

O objetivo é responder:
- Como os dados estão distribuídos?
- Quais variáveis mais influenciam a produtividade?
- Existem padrões ou anomalias?
- Quais correlações existem entre as variáveis?
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Backend sem GUI (para rodar em servidor)
import matplotlib.pyplot as plt
import seaborn as sns
import os


# Configuração visual
plt.style.use("seaborn-v0_8-whitegrid")
sns.set_palette("husl")
FIGSIZE = (14, 6)
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "visualizations")


def ensure_output_dir():
    os.makedirs(OUTPUT_DIR, exist_ok=True)


def plot_productivity_timeline(df: pd.DataFrame):
    """
    Gráfico 1: Linha do tempo da produtividade.
    Mostra a evolução da produtividade ao longo da obra,
    com a meta como linha de referência.
    """
    ensure_output_dir()
    fig, ax = plt.subplots(figsize=(16, 6))
    
    # Produtividade diária
    ax.plot(df["data"], df["produtividade_soldas_hh"], 
            alpha=0.4, linewidth=0.8, color="steelblue", label="Diária")
    
    # Média móvel de 10 dias (suaviza o ruído)
    rolling = df["produtividade_soldas_hh"].rolling(window=10, min_periods=1).mean()
    ax.plot(df["data"], rolling, linewidth=2, color="darkblue", label="Média Móvel (10 dias)")
    
    # Linha da meta
    ax.axhline(y=2.5, color="red", linestyle="--", linewidth=1.5, label="Meta (2.5 soldas/Hh)")
    
    # Colorir fases
    phases = df["fase_obra"].unique()
    colors = plt.cm.Pastel1(np.linspace(0, 1, len(phases)))
    for phase, color in zip(phases, colors):
        mask = df["fase_obra"] == phase
        if mask.any():
            ax.axvspan(df.loc[mask, "data"].iloc[0], df.loc[mask, "data"].iloc[-1],
                       alpha=0.15, color=color, label=f"Fase: {phase}")
    
    ax.set_xlabel("Data", fontsize=12)
    ax.set_ylabel("Produtividade (soldas/Hh)", fontsize=12)
    ax.set_title("Evolução da Produtividade ao Longo da Obra", fontsize=14, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8, ncol=2)
    
    plt.tight_layout()
    filepath = os.path.join(OUTPUT_DIR, "01_produtividade_timeline.png")
    fig.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {filepath}")
    return filepath


def plot_productivity_by_phase(df: pd.DataFrame):
    """
    Gráfico 2: Boxplot da produtividade por fase da obra.
    Mostra a distribuição (mediana, quartis, outliers) de cada fase.
    """
    ensure_output_dir()
    fig, ax = plt.subplots(figsize=FIGSIZE)
    
    order = ["Mobilização", "Tubulação Primária", "Tubulação Secundária",
             "Montagem Equipamentos", "Testes e Comissionamento", "Desmobilização"]
    
    sns.boxplot(data=df, x="fase_obra", y="produtividade_soldas_hh",
                order=order, ax=ax, palette="coolwarm")
    
    ax.axhline(y=2.5, color="red", linestyle="--", linewidth=1.5, label="Meta")
    ax.set_xlabel("Fase da Obra", fontsize=12)
    ax.set_ylabel("Produtividade (soldas/Hh)", fontsize=12)
    ax.set_title("Distribuição da Produtividade por Fase", fontsize=14, fontweight="bold")
    ax.tick_params(axis="x", rotation=20)
    ax.legend()
    
    plt.tight_layout()
    filepath = os.path.join(OUTPUT_DIR, "02_produtividade_por_fase.png")
    fig.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {filepath}")
    return filepath


def plot_correlation_heatmap(df: pd.DataFrame):
    """
    Gráfico 3: Mapa de calor de correlações.
    Mostra quais variáveis estão mais correlacionadas entre si.
    Correlação forte = a variável influencia a produtividade.
    """
    ensure_output_dir()
    
    numeric_cols = [
        "semana_projeto", "tamanho_equipe", "temperatura_c", "chuva",
        "horas_extras", "material_disponivel_pct", "produtividade_soldas_hh",
        "abaixo_da_meta"
    ]
    
    corr = df[numeric_cols].corr()
    
    fig, ax = plt.subplots(figsize=(10, 8))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
                center=0, ax=ax, square=True, linewidths=0.5,
                cbar_kws={"shrink": 0.8})
    
    ax.set_title("Correlação entre Variáveis", fontsize=14, fontweight="bold")
    
    plt.tight_layout()
    filepath = os.path.join(OUTPUT_DIR, "03_correlacao_heatmap.png")
    fig.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {filepath}")
    return filepath


def plot_weather_impact(df: pd.DataFrame):
    """
    Gráfico 4: Impacto do clima na produtividade.
    Dois subplots: temperatura e chuva.
    """
    ensure_output_dir()
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Subplot 1: Temperatura vs Produtividade
    scatter = axes[0].scatter(df["temperatura_c"], df["produtividade_soldas_hh"],
                              c=df["abaixo_da_meta"], cmap="RdYlGn_r", alpha=0.5, s=20)
    axes[0].axhline(y=2.5, color="red", linestyle="--", alpha=0.7)
    axes[0].axvline(x=20, color="green", linestyle=":", alpha=0.5, label="Faixa ideal")
    axes[0].axvline(x=28, color="green", linestyle=":", alpha=0.5)
    axes[0].set_xlabel("Temperatura (°C)", fontsize=11)
    axes[0].set_ylabel("Produtividade (soldas/Hh)", fontsize=11)
    axes[0].set_title("Temperatura vs Produtividade", fontweight="bold")
    axes[0].legend()
    
    # Subplot 2: Chuva vs Produtividade
    rain_labels = {0: "Sem Chuva", 1: "Chuva Leve", 2: "Chuva Forte"}
    df_rain = df.copy()
    df_rain["chuva_label"] = df_rain["chuva"].map(rain_labels)
    
    sns.boxplot(data=df_rain, x="chuva_label", y="produtividade_soldas_hh",
                order=["Sem Chuva", "Chuva Leve", "Chuva Forte"],
                ax=axes[1], palette=["skyblue", "steelblue", "darkblue"])
    axes[1].axhline(y=2.5, color="red", linestyle="--", alpha=0.7)
    axes[1].set_xlabel("Condição de Chuva", fontsize=11)
    axes[1].set_ylabel("Produtividade (soldas/Hh)", fontsize=11)
    axes[1].set_title("Impacto da Chuva na Produtividade", fontweight="bold")
    
    plt.tight_layout()
    filepath = os.path.join(OUTPUT_DIR, "04_impacto_clima.png")
    fig.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {filepath}")
    return filepath


def plot_advance_curve(df: pd.DataFrame):
    """
    Gráfico 5: Curva S de avanço físico.
    A famosa "Curva S" usada em gestão de projetos.
    Compara o avanço real vs o planejado.
    """
    ensure_output_dir()
    fig, ax = plt.subplots(figsize=FIGSIZE)
    
    # Avanço real
    ax.plot(df["data"], df["avanco_fisico_pct"], linewidth=2, 
            color="darkblue", label="Avanço Real")
    
    # Avanço planejado (linear — simplificação)
    planned = np.linspace(0, 100, len(df))
    ax.plot(df["data"], planned, linewidth=2, linestyle="--",
            color="gray", label="Avanço Planejado (linear)")
    
    # Área entre real e planejado
    ax.fill_between(df["data"], df["avanco_fisico_pct"], planned,
                    where=(df["avanco_fisico_pct"] >= planned),
                    alpha=0.2, color="green", label="Adiantado")
    ax.fill_between(df["data"], df["avanco_fisico_pct"], planned,
                    where=(df["avanco_fisico_pct"] < planned),
                    alpha=0.2, color="red", label="Atrasado")
    
    ax.set_xlabel("Data", fontsize=12)
    ax.set_ylabel("Avanço Físico (%)", fontsize=12)
    ax.set_title("Curva S — Avanço Físico da Obra", fontsize=14, fontweight="bold")
    ax.legend(fontsize=10)
    ax.set_ylim(0, 105)
    
    plt.tight_layout()
    filepath = os.path.join(OUTPUT_DIR, "05_curva_s_avanco.png")
    fig.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {filepath}")
    return filepath


def plot_day_of_week_analysis(df: pd.DataFrame):
    """
    Gráfico 6: Produtividade por dia da semana.
    Confirma a hipótese de que segundas são menos produtivas.
    """
    ensure_output_dir()
    fig, ax = plt.subplots(figsize=(10, 6))
    
    order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
    labels = ["Segunda", "Terça", "Quarta", "Quinta", "Sexta"]
    
    means = df.groupby("dia_semana")["produtividade_soldas_hh"].mean().reindex(order)
    colors = ["#e74c3c" if v < 2.5 else "#2ecc71" for v in means.values]
    
    bars = ax.bar(labels, means.values, color=colors, edgecolor="white", linewidth=1.5)
    ax.axhline(y=2.5, color="red", linestyle="--", linewidth=1.5, label="Meta")
    
    # Adiciona valores nas barras
    for bar, val in zip(bars, means.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.03,
                f"{val:.2f}", ha="center", fontsize=11, fontweight="bold")
    
    ax.set_ylabel("Produtividade Média (soldas/Hh)", fontsize=12)
    ax.set_title("Produtividade Média por Dia da Semana", fontsize=14, fontweight="bold")
    ax.legend()
    
    plt.tight_layout()
    filepath = os.path.join(OUTPUT_DIR, "06_produtividade_dia_semana.png")
    fig.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {filepath}")
    return filepath


def run_eda(df: pd.DataFrame) -> list:
    """
    Executa toda a análise exploratória e gera todas as visualizações.
    
    Returns:
        list: Caminhos dos gráficos gerados
    """
    print("\n" + "=" * 60)
    print("  ANÁLISE EXPLORATÓRIA DE DADOS (EDA)")
    print("=" * 60)
    
    # Estatísticas descritivas
    print("\n--- Estatísticas Descritivas ---")
    print(df.describe().round(2).to_string())
    
    # Distribuição do target
    print(f"\n--- Distribuição do Target ---")
    target_dist = df["abaixo_da_meta"].value_counts()
    total = len(df)
    print(f"  Acima da meta: {target_dist.get(0, 0)} dias ({target_dist.get(0, 0)/total*100:.1f}%)")
    print(f"  Abaixo da meta: {target_dist.get(1, 0)} dias ({target_dist.get(1, 0)/total*100:.1f}%)")
    
    # Gera gráficos
    print(f"\n--- Gerando Visualizações ---")
    charts = [
        plot_productivity_timeline(df),
        plot_productivity_by_phase(df),
        plot_correlation_heatmap(df),
        plot_weather_impact(df),
        plot_advance_curve(df),
        plot_day_of_week_analysis(df),
    ]
    
    print(f"\n✓ EDA completa! {len(charts)} gráficos gerados.")
    return charts
