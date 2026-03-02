"""
Pipeline Preditivo Industrial - Modelo Preditivo
===================================================
Criado por André Leardine

Este módulo implementa o modelo de Machine Learning que PREVÊ
se a produtividade de um dia será abaixo da meta.

Conceitos importantes:
- Classificação Binária: O modelo responde SIM ou NÃO (abaixo da meta ou não).
- Random Forest: Um "comitê" de árvores de decisão que votam juntas.
  Imagine 100 engenheiros analisando os dados e votando: "vai atrasar ou não?"
  A maioria vence. Isso é um Random Forest.
- Métricas de avaliação:
  - Acurácia: % de previsões corretas (simples, mas pode enganar)
  - Precisão: Quando previu "abaixo da meta", quantas vezes acertou?
  - Recall: De todos os dias realmente abaixo da meta, quantos o modelo pegou?
  - F1-Score: Média harmônica entre Precisão e Recall (equilíbrio)
- Feature Importance: Quais variáveis mais influenciam a previsão?
  Isso é OURO para um gestor de obra — saber O QUE controlar.
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import os
import json

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_curve, auc
)

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "visualizations")
MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "outputs")


def train_and_evaluate(X_train, X_test, y_train, y_test, feature_names):
    """
    Treina 3 modelos diferentes e compara os resultados.
    
    Por que 3 modelos?
    Porque em ML, não existe "melhor modelo universal". Cada problema
    pode ter um modelo que funciona melhor. Comparar é boa prática.
    
    Modelos escolhidos:
    1. Regressão Logística: Simples e interpretável (a "baseline")
    2. Random Forest: Robusto e bom para dados tabulares
    3. Gradient Boosting: Mais sofisticado, geralmente o melhor em dados tabulares
    
    Returns:
        dict: Resultados de cada modelo
    """
    print("\n" + "=" * 60)
    print("  TREINAMENTO E AVALIAÇÃO DE MODELOS")
    print("=" * 60)
    
    models = {
        "Regressão Logística": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,  # 100 árvores no "comitê"
            max_depth=10,      # Profundidade máxima de cada árvore
            random_state=42,
            n_jobs=-1,         # Usa todos os núcleos do processador
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,  # Taxa de aprendizado
            random_state=42,
        ),
    }
    
    results = {}
    
    for name, model in models.items():
        print(f"\n--- {name} ---")
        
        # Treina o modelo
        model.fit(X_train, y_train)
        
        # Faz previsões no conjunto de teste
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None
        
        # Calcula métricas
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        
        print(f"  Acurácia:  {acc:.4f} ({acc*100:.1f}%)")
        print(f"  Precisão:  {prec:.4f}")
        print(f"  Recall:    {rec:.4f}")
        print(f"  F1-Score:  {f1:.4f}")
        
        results[name] = {
            "model": model,
            "y_pred": y_pred,
            "y_prob": y_prob,
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
        }
    
    # Identifica o melhor modelo
    best_name = max(results, key=lambda k: results[k]["f1"])
    print(f"\n★ Melhor modelo (por F1-Score): {best_name} ({results[best_name]['f1']:.4f})")
    
    return results, best_name


def plot_model_comparison(results: dict):
    """
    Gráfico 7: Comparação de performance dos modelos.
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    metrics = ["accuracy", "precision", "recall", "f1"]
    labels = ["Acurácia", "Precisão", "Recall", "F1-Score"]
    
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = np.arange(len(metrics))
    width = 0.25
    colors = ["#3498db", "#2ecc71", "#e74c3c"]
    
    for i, (name, res) in enumerate(results.items()):
        values = [res[m] for m in metrics]
        bars = ax.bar(x + i * width, values, width, label=name, color=colors[i], edgecolor="white")
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f"{val:.3f}", ha="center", fontsize=9, fontweight="bold")
    
    ax.set_xticks(x + width)
    ax.set_xticklabels(labels, fontsize=12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Comparação de Performance dos Modelos", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.set_ylim(0, 1.15)
    
    plt.tight_layout()
    filepath = os.path.join(OUTPUT_DIR, "07_comparacao_modelos.png")
    fig.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {filepath}")
    return filepath


def plot_confusion_matrix(y_test, y_pred, model_name: str):
    """
    Gráfico 8: Matriz de Confusão do melhor modelo.
    
    A matriz de confusão mostra:
    - Verdadeiros Positivos (VP): Previu "abaixo" e estava certo
    - Verdadeiros Negativos (VN): Previu "acima" e estava certo
    - Falsos Positivos (FP): Previu "abaixo" mas estava acima (alarme falso)
    - Falsos Negativos (FN): Previu "acima" mas estava abaixo (o pior erro!)
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    cm = confusion_matrix(y_test, y_pred)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["Acima da Meta", "Abaixo da Meta"],
                yticklabels=["Acima da Meta", "Abaixo da Meta"],
                annot_kws={"size": 16})
    
    ax.set_xlabel("Previsão do Modelo", fontsize=12)
    ax.set_ylabel("Valor Real", fontsize=12)
    ax.set_title(f"Matriz de Confusão — {model_name}", fontsize=14, fontweight="bold")
    
    plt.tight_layout()
    filepath = os.path.join(OUTPUT_DIR, "08_matriz_confusao.png")
    fig.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {filepath}")
    return filepath


def plot_feature_importance(model, feature_names: list, model_name: str):
    """
    Gráfico 9: Importância das Features.
    
    Este é o gráfico mais VALIOSO para um gestor de obra.
    Ele responde: "O que mais influencia a produtividade?"
    Com essa informação, você sabe ONDE agir para melhorar.
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    else:
        # Para Regressão Logística, usa os coeficientes
        importances = np.abs(model.coef_[0])
    
    # Ordena por importância
    indices = np.argsort(importances)[::-1][:15]  # Top 15
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    top_features = [feature_names[i] for i in indices]
    top_importances = importances[indices]
    
    colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(top_features)))
    
    bars = ax.barh(range(len(top_features)), top_importances, color=colors, edgecolor="white")
    ax.set_yticks(range(len(top_features)))
    ax.set_yticklabels(top_features, fontsize=11)
    ax.invert_yaxis()
    ax.set_xlabel("Importância", fontsize=12)
    ax.set_title(f"Top 15 Variáveis Mais Importantes — {model_name}",
                 fontsize=14, fontweight="bold")
    
    # Adiciona valores
    for bar, val in zip(bars, top_importances):
        ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height()/2,
                f"{val:.4f}", va="center", fontsize=10)
    
    plt.tight_layout()
    filepath = os.path.join(OUTPUT_DIR, "09_feature_importance.png")
    fig.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {filepath}")
    return filepath


def plot_roc_curve(results: dict, y_test):
    """
    Gráfico 10: Curva ROC de todos os modelos.
    
    A curva ROC mostra o trade-off entre:
    - Taxa de Verdadeiros Positivos (sensibilidade)
    - Taxa de Falsos Positivos (alarmes falsos)
    
    Quanto mais próxima do canto superior esquerdo, melhor o modelo.
    AUC (Area Under Curve) = 1.0 é perfeito, 0.5 é aleatório.
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    fig, ax = plt.subplots(figsize=(8, 8))
    colors = ["#3498db", "#2ecc71", "#e74c3c"]
    
    for (name, res), color in zip(results.items(), colors):
        if res["y_prob"] is not None:
            fpr, tpr, _ = roc_curve(y_test, res["y_prob"])
            roc_auc = auc(fpr, tpr)
            ax.plot(fpr, tpr, color=color, linewidth=2,
                    label=f"{name} (AUC = {roc_auc:.3f})")
    
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Aleatório (AUC = 0.500)")
    ax.set_xlabel("Taxa de Falsos Positivos", fontsize=12)
    ax.set_ylabel("Taxa de Verdadeiros Positivos", fontsize=12)
    ax.set_title("Curva ROC — Comparação de Modelos", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    
    plt.tight_layout()
    filepath = os.path.join(OUTPUT_DIR, "10_curva_roc.png")
    fig.savefig(filepath, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {filepath}")
    return filepath


def save_results(results: dict, best_name: str, feature_names: list):
    """Salva os resultados em JSON para referência."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    
    output = {
        "melhor_modelo": best_name,
        "resultados": {},
    }
    
    for name, res in results.items():
        output["resultados"][name] = {
            "accuracy": round(res["accuracy"], 4),
            "precision": round(res["precision"], 4),
            "recall": round(res["recall"], 4),
            "f1_score": round(res["f1"], 4),
        }
    
    # Feature importance do melhor modelo
    best_model = results[best_name]["model"]
    if hasattr(best_model, "feature_importances_"):
        importances = best_model.feature_importances_
        top_features = sorted(
            zip(feature_names, importances),
            key=lambda x: x[1], reverse=True
        )[:10]
        output["top_10_features"] = [
            {"feature": f, "importance": round(float(imp), 4)}
            for f, imp in top_features
        ]
    
    filepath = os.path.join(MODELS_DIR, "model_results.json")
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    
    print(f"\n✓ Resultados salvos em: {filepath}")
    return filepath
