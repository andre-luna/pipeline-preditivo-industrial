#!/usr/bin/env python3
"""
Pipeline Preditivo Industrial
================================
Criado por André Leardine

Script principal que executa TODO o pipeline de ponta a ponta:
1. Gera/carrega os dados
2. Limpa e transforma os dados
3. Faz a análise exploratória (EDA)
4. Treina e avalia modelos de Machine Learning
5. Gera visualizações e relatório

Para executar:
    python main.py
"""

import sys
import os

# Adiciona o diretório do projeto ao path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.generate_dataset import generate_industrial_dataset
from pipeline.data_pipeline import load_data, clean_data, engineer_features, prepare_for_model
from pipeline.eda import run_eda
from models.predictor import (
    train_and_evaluate,
    plot_model_comparison,
    plot_confusion_matrix,
    plot_feature_importance,
    plot_roc_curve,
    save_results,
)


def main():
    print("=" * 60)
    print("  PIPELINE PREDITIVO INDUSTRIAL")
    print("  Previsão de Produtividade em Obras de Refrigeração")
    print("  Criado por André Leardine")
    print("=" * 60)
    
    # ============================================================
    # ETAPA 1: GERAÇÃO / CARREGAMENTO DOS DADOS
    # ============================================================
    print("\n\n📊 ETAPA 1: Geração dos Dados")
    print("-" * 40)
    
    data_path = os.path.join("data", "obra_industrial.csv")
    
    if not os.path.exists(data_path):
        print("Gerando dataset simulado...")
        df = generate_industrial_dataset(n_days=365)
        df.to_csv(data_path, index=False)
        print(f"Dataset salvo em: {data_path}")
    
    df = load_data(data_path)
    
    # ============================================================
    # ETAPA 2: LIMPEZA E TRANSFORMAÇÃO
    # ============================================================
    print("\n\n🧹 ETAPA 2: Limpeza e Transformação")
    print("-" * 40)
    
    df = clean_data(df)
    df = engineer_features(df)
    
    # ============================================================
    # ETAPA 3: ANÁLISE EXPLORATÓRIA (EDA)
    # ============================================================
    print("\n\n🔍 ETAPA 3: Análise Exploratória")
    print("-" * 40)
    
    eda_charts = run_eda(df)
    
    # ============================================================
    # ETAPA 4: PREPARAÇÃO PARA O MODELO
    # ============================================================
    print("\n\n⚙️ ETAPA 4: Preparação para o Modelo")
    print("-" * 40)
    
    X_train, X_test, y_train, y_test, feature_names, scaler = prepare_for_model(df)
    
    # ============================================================
    # ETAPA 5: TREINAMENTO E AVALIAÇÃO
    # ============================================================
    print("\n\n🤖 ETAPA 5: Treinamento e Avaliação")
    print("-" * 40)
    
    results, best_name = train_and_evaluate(X_train, X_test, y_train, y_test, feature_names)
    
    # ============================================================
    # ETAPA 6: VISUALIZAÇÕES DOS RESULTADOS
    # ============================================================
    print("\n\n📈 ETAPA 6: Gerando Visualizações dos Modelos")
    print("-" * 40)
    
    plot_model_comparison(results)
    plot_confusion_matrix(y_test, results[best_name]["y_pred"], best_name)
    plot_feature_importance(results[best_name]["model"], feature_names, best_name)
    plot_roc_curve(results, y_test)
    
    # ============================================================
    # ETAPA 7: SALVAR RESULTADOS
    # ============================================================
    print("\n\n💾 ETAPA 7: Salvando Resultados")
    print("-" * 40)
    
    save_results(results, best_name, feature_names)
    
    # ============================================================
    # RESUMO FINAL
    # ============================================================
    print("\n\n" + "=" * 60)
    print("  PIPELINE CONCLUÍDO COM SUCESSO!")
    print("=" * 60)
    print(f"\n  Melhor modelo: {best_name}")
    print(f"  F1-Score: {results[best_name]['f1']:.4f}")
    print(f"  Acurácia: {results[best_name]['accuracy']:.4f}")
    print(f"\n  Gráficos salvos em: visualizations/")
    print(f"  Resultados salvos em: outputs/")
    print(f"\n  Total de visualizações geradas: {len(eda_charts) + 4}")
    print("=" * 60)


if __name__ == "__main__":
    main()
