"""
Pipeline Preditivo Industrial - Pipeline de Dados
====================================================
Criado por André Leardine

Este módulo implementa as etapas de LIMPEZA e TRANSFORMAÇÃO dos dados.

Em qualquer projeto de IA/ML, os dados raramente chegam prontos para uso.
Eles precisam ser limpos, transformados e preparados. Esse processo é chamado
de "pipeline de dados" ou "ETL" (Extract, Transform, Load).

Conceitos importantes:
- Feature Engineering: Criar novas variáveis a partir das existentes
  para ajudar o modelo a aprender melhor.
- One-Hot Encoding: Transformar variáveis categóricas (texto) em números,
  porque modelos de ML só entendem números.
- Train/Test Split: Dividir os dados em treino (para o modelo aprender)
  e teste (para avaliar se aprendeu de verdade).
- Normalização: Colocar todas as variáveis na mesma escala para que
  nenhuma domine as outras por ter valores maiores.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_data(filepath: str) -> pd.DataFrame:
    """
    Carrega o dataset do CSV.
    
    Etapa 1 do pipeline: EXTRAÇÃO (o "E" do ETL).
    """
    df = pd.read_csv(filepath, parse_dates=["data"])
    print(f"✓ Dados carregados: {df.shape[0]} registros, {df.shape[1]} colunas")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Limpa os dados: trata valores ausentes, outliers e inconsistências.
    
    Etapa 2: LIMPEZA
    
    Em dados reais, é comum encontrar:
    - Valores nulos (alguém esqueceu de preencher)
    - Outliers (valores absurdos, como produtividade negativa)
    - Duplicatas (mesmo registro aparece 2 vezes)
    """
    print("\n--- Limpeza de Dados ---")
    
    # 1. Remove duplicatas
    n_before = len(df)
    df = df.drop_duplicates()
    n_removed = n_before - len(df)
    print(f"  Duplicatas removidas: {n_removed}")
    
    # 2. Trata valores nulos
    null_counts = df.isnull().sum()
    if null_counts.sum() > 0:
        print(f"  Valores nulos encontrados:\n{null_counts[null_counts > 0]}")
        # Preenche numéricos com a mediana (mais robusto que a média)
        for col in df.select_dtypes(include=[np.number]).columns:
            if df[col].isnull().any():
                df[col].fillna(df[col].median(), inplace=True)
    else:
        print("  Valores nulos: nenhum encontrado")
    
    # 3. Trata outliers na produtividade (valores impossíveis)
    # Produtividade não pode ser negativa nem absurdamente alta
    prod_col = "produtividade_soldas_hh"
    outliers = (df[prod_col] < 0) | (df[prod_col] > 10)
    n_outliers = outliers.sum()
    if n_outliers > 0:
        df.loc[outliers, prod_col] = df[prod_col].median()
        print(f"  Outliers corrigidos em produtividade: {n_outliers}")
    else:
        print("  Outliers: nenhum encontrado")
    
    print(f"✓ Dados limpos: {df.shape[0]} registros")
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cria novas features (variáveis) a partir das existentes.
    
    Etapa 3: FEATURE ENGINEERING
    
    Esta é uma das etapas mais importantes e criativas do ML.
    É onde o conhecimento de DOMÍNIO (sua experiência em obra) faz diferença.
    Um cientista de dados genérico não saberia criar essas features,
    mas um engenheiro de obra SIM.
    """
    print("\n--- Feature Engineering ---")
    
    # 1. Dia da semana como número (0=segunda, 4=sexta)
    df["dia_semana_num"] = df["data"].dt.weekday
    
    # 2. É segunda-feira? (flag binária — segundas são menos produtivas)
    df["eh_segunda"] = (df["dia_semana_num"] == 0).astype(int)
    
    # 3. É sexta-feira? (flag binária — sextas também tendem a cair)
    df["eh_sexta"] = (df["dia_semana_num"] == 4).astype(int)
    
    # 4. Temperatura está na faixa ideal? (20-28°C)
    df["temp_ideal"] = ((df["temperatura_c"] >= 20) & (df["temperatura_c"] <= 28)).astype(int)
    
    # 5. Desvio da temperatura ideal (quanto mais longe de 24°C, pior)
    df["desvio_temp"] = abs(df["temperatura_c"] - 24)
    
    # 6. Material crítico? (abaixo de 70% é problemático)
    df["material_critico"] = (df["material_disponivel_pct"] < 70).astype(int)
    
    # 7. Progresso da obra (% concluída até o dia anterior)
    total_soldas = 4500
    soldas_diarias = df["produtividade_soldas_hh"] * df["tamanho_equipe"] * 8
    df["progresso_acumulado"] = soldas_diarias.cumsum().shift(1).fillna(0) / total_soldas * 100
    df["progresso_acumulado"] = df["progresso_acumulado"].clip(upper=100).round(1)
    
    # 8. Dias desde o início da obra (maturidade do projeto)
    df["dias_obra"] = range(len(df))
    
    # 9. Equipe está acima ou abaixo do ideal para a fase?
    optimal = {"Mobilização": 8, "Tubulação Primária": 18, "Tubulação Secundária": 22,
               "Montagem Equipamentos": 15, "Testes e Comissionamento": 10, "Desmobilização": 6}
    df["desvio_equipe"] = df.apply(lambda r: abs(r["tamanho_equipe"] - optimal.get(r["fase_obra"], 10)), axis=1)
    
    # 10. Interação: chuva + temperatura alta (combinação perigosa)
    df["chuva_e_calor"] = ((df["chuva"] > 0) & (df["temperatura_c"] > 30)).astype(int)
    
    new_features = [
        "dia_semana_num", "eh_segunda", "eh_sexta", "temp_ideal",
        "desvio_temp", "material_critico", "progresso_acumulado",
        "dias_obra", "desvio_equipe", "chuva_e_calor"
    ]
    print(f"  Features criadas: {len(new_features)}")
    for f in new_features:
        print(f"    + {f}")
    
    print(f"✓ Total de colunas: {df.shape[1]}")
    return df


def prepare_for_model(df: pd.DataFrame, target_col: str = "abaixo_da_meta"):
    """
    Prepara os dados para o modelo de Machine Learning.
    
    Etapa 4: PREPARAÇÃO FINAL
    
    Inclui:
    - Seleção das features relevantes
    - One-Hot Encoding das variáveis categóricas
    - Divisão em treino/teste
    - Normalização
    
    Args:
        df: DataFrame com os dados limpos e features criadas
        target_col: Nome da coluna target (o que queremos prever)
        
    Returns:
        tuple: (X_train, X_test, y_train, y_test, feature_names, scaler)
    """
    print("\n--- Preparação para o Modelo ---")
    
    # 1. Seleciona features para o modelo
    # (exclui colunas que não devem entrar: data, target, e derivadas do target)
    exclude_cols = [
        "data", "dia_semana", target_col,
        "produtividade_soldas_hh",  # Não pode usar o target como feature!
        "soldas_dia", "soldas_acumuladas", "avanco_fisico_pct",  # Derivadas do target
        "progresso_acumulado",  # Derivada da produtividade acumulada
        "dias_obra",  # Proxy temporal que causa leakage
    ]
    
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    
    # 2. One-Hot Encoding para variáveis categóricas
    # Transforma "Tubulação Primária" em colunas binárias:
    # fase_obra_Tubulação Primária = 1, fase_obra_Mobilização = 0, etc.
    df_model = pd.get_dummies(df[feature_cols], drop_first=True)
    
    print(f"  Features selecionadas: {len(feature_cols)}")
    print(f"  Após One-Hot Encoding: {df_model.shape[1]} colunas")
    
    # 3. Separa X (features) e y (target)
    X = df_model.values
    y = df[target_col].values
    feature_names = df_model.columns.tolist()
    
    # 4. Divide em treino (80%) e teste (20%)
    # Usamos stratify para manter a proporção de classes igual nos dois conjuntos.
    # Em produção com dados reais em série temporal, usaríamos split temporal.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"  Dados de treino: {len(X_train)} registros ({len(X_train)/len(X)*100:.0f}%)")
    print(f"  Dados de teste: {len(X_test)} registros ({len(X_test)/len(X)*100:.0f}%)")
    
    # 5. Normalização (StandardScaler: média=0, desvio=1)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)  # Aprende e transforma no treino
    X_test = scaler.transform(X_test)        # Apenas transforma no teste (sem "aprender")
    
    print(f"✓ Dados prontos para o modelo!")
    
    return X_train, X_test, y_train, y_test, feature_names, scaler
