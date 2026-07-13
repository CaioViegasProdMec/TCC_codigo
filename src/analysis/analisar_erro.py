import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

LOG_PATH = r"C:\Users\caiov\Linha_de_Produção\error_log.csv"

df = pd.read_csv(LOG_PATH)

# ============================================
# ESTATÍSTICAS
# ============================================
print("=" * 45)
print("  MÉTRICAS DE ERRO DE POSIÇÃO")
print("=" * 45)
print(f"  Amostras coletadas : {len(df)}")
print(f"  Erro médio         : {df['error_m'].mean():.4f} m")
print(f"  Erro mediano       : {df['error_m'].median():.4f} m")
print(f"  Desvio padrão      : {df['error_m'].std():.4f} m")
print(f"  Erro mínimo        : {df['error_m'].min():.4f} m")
print(f"  Erro máximo        : {df['error_m'].max():.4f} m")
print(f"  Erro < 0.1 m       : {(df['error_m'] < 0.1).mean()*100:.1f}% das amostras")
print(f"  Erro < 0.2 m       : {(df['error_m'] < 0.2).mean()*100:.1f}% das amostras")
print("=" * 45)

fig, axes = plt.subplots(2, 2, figsize=(14, 9))
fig.suptitle("Análise de Erro de Posição — Sombra Digital", fontsize=14)

# --- Gráfico 1: Erro ao longo do tempo ---
axes[0, 0].plot(df['timestamp_s'], df['error_m'], color='steelblue', linewidth=0.8)
axes[0, 0].axhline(df['error_m'].mean(), color='red', linestyle='--', label=f"Média: {df['error_m'].mean():.4f} m")
axes[0, 0].set_title("Erro Euclidiano ao Longo do Tempo")
axes[0, 0].set_xlabel("Tempo (s)")
axes[0, 0].set_ylabel("Erro (m)")
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# --- Gráfico 2: Histograma do erro ---
axes[0, 1].hist(df['error_m'], bins=30, color='steelblue', edgecolor='white')
axes[0, 1].axvline(df['error_m'].mean(), color='red', linestyle='--', label=f"Média: {df['error_m'].mean():.4f} m")
axes[0, 1].set_title("Distribuição do Erro de Posição")
axes[0, 1].set_xlabel("Erro (m)")
axes[0, 1].set_ylabel("Frequência")
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# --- Gráfico 3: Trajetória real vs sombreada (vista superior X×Z) ---
axes[1, 0].plot(df['real_x'],   df['real_z'],   label='RealCube',   color='red',      linewidth=1.5)
axes[1, 0].plot(df['shadow_x'], df['shadow_z'], label='ShadowCube', color='steelblue', linewidth=1.5, linestyle='--')
axes[1, 0].set_title("Trajetória: Cubo Real vs Sombreado (Vista Superior)")
axes[1, 0].set_xlabel("X (m)")
axes[1, 0].set_ylabel("Z (m)")
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

# --- Gráfico 4: Erro por posição X (ao longo da esteira) ---
axes[1, 1].scatter(df['real_x'], df['error_m'], s=5, color='steelblue', alpha=0.5)
axes[1, 1].set_title("Erro por Posição X na Esteira")
axes[1, 1].set_xlabel("Posição X do RealCube (m)")
axes[1, 1].set_ylabel("Erro (m)")
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(r"C:\Users\caiov\Linha_de_Produção\analise_erro.png", dpi=150)
plt.show()
print("\nGráfico salvo em: C:\\Users\\caiov\\Linha_de_Produção\\analise_erro.png")