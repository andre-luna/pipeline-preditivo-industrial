"""
Pipeline Preditivo Industrial - Gerador de Dataset
=====================================================
Criado por André Leardine

Este script gera um dataset REALISTA simulando dados de acompanhamento
de obras industriais de refrigeração. Os dados são baseados na experiência
real de gestão de obras, incluindo:

- Produtividade de soldas (soldas/hora-homem)
- Avanço físico diário
- Condições que afetam a produtividade
- Indicadores de atraso

O PROBLEMA QUE VAMOS RESOLVER:
===============================
"Dado o histórico de uma obra (condições climáticas, tamanho da equipe,
fase da obra, etc.), PREVER se o dia terá produtividade ABAIXO da meta."

Por que isso é útil?
- Se você consegue PREVER que amanhã a produtividade vai cair,
  pode tomar ações PREVENTIVAS (realocar equipe, ajustar cronograma).
- Isso é a essência da análise preditiva: transformar dados históricos
  em decisões futuras.

Conceitos importantes:
- Dataset: Uma tabela de dados organizada em linhas (registros) e colunas (variáveis)
- Features: As variáveis de entrada (o que o modelo "vê")
- Target: A variável que queremos prever (produtividade abaixo da meta? Sim/Não)
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import os


def generate_industrial_dataset(n_days: int = 365, seed: int = 42) -> pd.DataFrame:
    """
    Gera um dataset simulando 1 ano de dados de uma obra industrial.
    
    Cada linha representa UM DIA de obra, com todas as variáveis
    que influenciam a produtividade.
    
    Args:
        n_days: Número de dias de obra a simular
        seed: Semente para reprodutibilidade (mesmo seed = mesmos dados)
        
    Returns:
        pd.DataFrame: Dataset completo
    """
    np.random.seed(seed)
    
    # ============================================================
    # DATAS (dias úteis de obra)
    # ============================================================
    start_date = datetime(2025, 1, 6)  # Segunda-feira
    dates = []
    current = start_date
    while len(dates) < n_days:
        if current.weekday() < 5:  # Seg a Sex (dias úteis)
            dates.append(current)
        current += timedelta(days=1)
    
    # ============================================================
    # FEATURES (variáveis de entrada)
    # ============================================================
    
    # 1. Fase da obra (afeta muito a produtividade)
    # Obras industriais têm fases distintas
    phases = []
    for i in range(n_days):
        progress = i / n_days
        if progress < 0.15:
            phases.append("Mobilização")
        elif progress < 0.35:
            phases.append("Tubulação Primária")
        elif progress < 0.60:
            phases.append("Tubulação Secundária")
        elif progress < 0.80:
            phases.append("Montagem Equipamentos")
        elif progress < 0.92:
            phases.append("Testes e Comissionamento")
        else:
            phases.append("Desmobilização")
    
    # 2. Tamanho da equipe (varia por fase e por dia)
    base_team = {
        "Mobilização": 8,
        "Tubulação Primária": 18,
        "Tubulação Secundária": 22,
        "Montagem Equipamentos": 15,
        "Testes e Comissionamento": 10,
        "Desmobilização": 6,
    }
    team_size = [
        max(3, base_team[p] + np.random.randint(-3, 4))
        for p in phases
    ]
    
    # 3. Temperatura ambiente (afeta rendimento dos trabalhadores)
    # Simula variação sazonal (começa no verão brasileiro)
    day_of_year = [(dates[i] - datetime(2025, 1, 1)).days for i in range(n_days)]
    temperature = [
        28 - 10 * np.cos(2 * np.pi * d / 365) + np.random.normal(0, 3)
        for d in day_of_year
    ]
    temperature = [round(max(5, min(42, t)), 1) for t in temperature]
    
    # 4. Chuva (0=sem chuva, 1=chuva leve, 2=chuva forte)
    rain = []
    for t in temperature:
        if t > 28:  # Verão = mais chuva
            rain.append(np.random.choice([0, 0, 0, 1, 1, 2]))
        elif t > 20:
            rain.append(np.random.choice([0, 0, 0, 0, 1]))
        else:
            rain.append(np.random.choice([0, 0, 0, 0, 0, 1]))
    
    # 5. Horas extras (0=não, 1=sim)
    overtime = [
        1 if np.random.random() < 0.25 else 0
        for _ in range(n_days)
    ]
    
    # 6. Material disponível (0-100% — às vezes falta material)
    material_availability = []
    for i in range(n_days):
        # Simula atrasos de fornecedores (clusters de dias com material baixo)
        if i > 0 and material_availability[-1] < 70:
            # Se ontem teve problema, hoje provavelmente também
            material_availability.append(
                min(100, max(30, material_availability[-1] + np.random.normal(10, 15)))
            )
        else:
            material_availability.append(
                min(100, max(30, np.random.normal(90, 12)))
            )
    material_availability = [round(m, 1) for m in material_availability]
    
    # 7. Dia da semana (segunda costuma ser menos produtiva)
    day_of_week = [dates[i].strftime("%A") for i in range(n_days)]
    day_number = [dates[i].weekday() for i in range(n_days)]
    
    # 8. Semana do projeto (para capturar curva de aprendizado)
    week_number = [(i // 5) + 1 for i in range(n_days)]
    
    # ============================================================
    # TARGET: Produtividade (soldas por hora-homem)
    # ============================================================
    # A produtividade é influenciada por TODAS as features acima
    
    meta_produtividade = 2.5  # Meta: 2.5 soldas/Hh
    
    productivity = []
    for i in range(n_days):
        # Base por fase
        phase_base = {
            "Mobilização": 1.5,
            "Tubulação Primária": 2.8,
            "Tubulação Secundária": 3.0,
            "Montagem Equipamentos": 2.2,
            "Testes e Comissionamento": 1.8,
            "Desmobilização": 1.0,
        }
        base = phase_base[phases[i]]
        
        # Efeito da temperatura (muito quente ou muito frio = ruim)
        temp_effect = -0.02 * abs(temperature[i] - 24)  # Ideal = 24°C
        
        # Efeito da chuva
        rain_effect = {0: 0, 1: -0.3, 2: -0.8}[rain[i]]
        
        # Efeito do tamanho da equipe (equipe muito grande = perda de coordenação)
        optimal_team = base_team[phases[i]]
        team_effect = -0.05 * abs(team_size[i] - optimal_team)
        
        # Efeito de horas extras (cansaço reduz eficiência)
        overtime_effect = -0.15 if overtime[i] else 0
        
        # Efeito de material
        material_effect = -0.5 * (1 - material_availability[i] / 100)
        
        # Efeito do dia da semana (segunda = -10%)
        monday_effect = -0.2 if day_number[i] == 0 else 0
        friday_effect = -0.1 if day_number[i] == 4 else 0
        
        # Curva de aprendizado (melhora com o tempo, até um ponto)
        learning = min(0.3, 0.01 * week_number[i])
        
        # Calcula produtividade final
        prod = (
            base
            + temp_effect
            + rain_effect
            + team_effect
            + overtime_effect
            + material_effect
            + monday_effect
            + friday_effect
            + learning
            + np.random.normal(0, 0.25)  # Ruído aleatório
        )
        productivity.append(round(max(0.3, prod), 2))
    
    # ============================================================
    # MONTA O DATAFRAME
    # ============================================================
    df = pd.DataFrame({
        "data": dates,
        "semana_projeto": week_number,
        "dia_semana": day_of_week,
        "fase_obra": phases,
        "tamanho_equipe": team_size,
        "temperatura_c": temperature,
        "chuva": rain,
        "horas_extras": overtime,
        "material_disponivel_pct": material_availability,
        "produtividade_soldas_hh": productivity,
    })
    
    # Variável target: produtividade abaixo da meta?
    df["abaixo_da_meta"] = (df["produtividade_soldas_hh"] < meta_produtividade).astype(int)
    
    # Calcula avanço físico acumulado
    total_soldas_planejadas = 4500  # Total de soldas do projeto
    soldas_diarias = df["produtividade_soldas_hh"] * df["tamanho_equipe"] * 8  # 8h/dia
    df["soldas_dia"] = soldas_diarias.round(0).astype(int)
    df["soldas_acumuladas"] = df["soldas_dia"].cumsum()
    df["avanco_fisico_pct"] = (df["soldas_acumuladas"] / total_soldas_planejadas * 100).round(1)
    df["avanco_fisico_pct"] = df["avanco_fisico_pct"].clip(upper=100)
    
    return df


def main():
    """Gera e salva o dataset."""
    print("Gerando dataset de obra industrial...")
    df = generate_industrial_dataset(n_days=365)
    
    # Salva em CSV
    output_path = os.path.join(os.path.dirname(__file__), "obra_industrial.csv")
    df.to_csv(output_path, index=False)
    
    # Resumo
    print(f"\nDataset gerado com sucesso!")
    print(f"  Arquivo: {output_path}")
    print(f"  Registros: {len(df)} dias de obra")
    print(f"  Colunas: {len(df.columns)}")
    print(f"\nResumo das colunas:")
    print(df.dtypes.to_string())
    print(f"\nPrimeiras 5 linhas:")
    print(df.head().to_string())
    print(f"\nDistribuição do target (abaixo da meta):")
    print(df["abaixo_da_meta"].value_counts().to_string())
    print(f"\nProdutividade média: {df['produtividade_soldas_hh'].mean():.2f} soldas/Hh")
    print(f"Meta: 2.5 soldas/Hh")


if __name__ == "__main__":
    main()
