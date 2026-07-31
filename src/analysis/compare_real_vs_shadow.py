import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import sys
import os

# ============================================
# CONFIGURAÇÕES — ajuste os caminhos se necessário
# ============================================
GABARITO_PATH = r"coord\gabarito.csv"
SHADOW_PATH = r"coord\sombra.csv"

def main():
    gabarito_path = sys.argv[1] if len(sys.argv) > 1 else GABARITO_PATH
    shadow_path = sys.argv[2] if len(sys.argv) > 2 else SHADOW_PATH

    for p in (gabarito_path, shadow_path):
        if not os.path.exists(p):
            print(f"❌ Arquivo não encontrado: {p}")
            sys.exit(1)

    real = pd.read_csv(gabarito_path)
    real.columns = [c.strip() for c in real.columns]

    shadow = pd.read_csv(shadow_path)
    shadow.columns = [c.strip() for c in shadow.columns]

    print(f"[Gabarito] {len(real)} amostras, "
          f"t = [{real['timestamp_s'].min():.3f}, {real['timestamp_s'].max():.3f}]s")
    print(f"[Shadow]   {len(shadow)} amostras, "
          f"t = [{shadow['timestamp_s'].min():.3f}, {shadow['timestamp_s'].max():.3f}]s")

    # ============================================
    # Interpola o GABARITO nos timestamps do SHADOW
    # ============================================
    t_shadow = shadow["timestamp_s"].values

    mask = (t_shadow >= real["timestamp_s"].min()) & (t_shadow <= real["timestamp_s"].max())
    t_shadow_valid = t_shadow[mask]
    shadow_valid = shadow.loc[mask].reset_index(drop=True)

    real_x_interp = np.interp(t_shadow_valid, real["timestamp_s"], real["real_x"])
    real_z_interp = np.interp(t_shadow_valid, real["timestamp_s"], real["real_z"])
    real_y_interp = np.interp(t_shadow_valid, real["timestamp_s"], real["real_y"])

    # 🆕 Erro em MÓDULO (valor absoluto), não mais assinado
    err_x = np.abs(shadow_valid["shadow_x"].values - real_x_interp)
    err_y = np.abs(shadow_valid["shadow_y"].values - real_y_interp)
    err_z = np.abs(shadow_valid["shadow_z"].values - real_z_interp)

    # ============================================
    # Métricas de erro (agora todas em módulo)
    # ============================================
    def stats(err, nome):
        mae = np.mean(err)            # erro médio absoluto (antes era "bias")
        rmse = np.sqrt(np.mean(err**2))
        std = np.std(err)
        maximo = err.max()
        print(f"\n--- Erro em módulo — {nome} ---")
        print(f"  MAE (erro médio absoluto): {mae:.4f}")
        print(f"  RMSE:                      {rmse:.4f}")
        print(f"  Desvio padrão:             {std:.4f}")
        print(f"  Erro máximo:               {maximo:.4f}")
        return mae, rmse, std

    print("\n" + "=" * 50)
    print("RESULTADO DA COMPARAÇÃO — ERRO EM MÓDULO (|shadow - real|)")
    print("=" * 50)
    mae_x, rmse_x, std_x = stats(err_x, "X")
    mae_y, rmse_y, std_y = stats(err_y, "Y")
    mae_z, rmse_z, std_z = stats(err_z, "Z")

    # 🆕 Diagnóstico baseado em erro médio absoluto (MAE), não mais em bias direcional
    print("\n" + "=" * 50)
    print("DIAGNÓSTICO")
    print("=" * 50)

    def diagnostico(mae, std, eixo, referencia_fix):
        if mae < 0.5:
            print(f"✅ Erro em {eixo} está pequeno (MAE={mae:.3f}) — "
                  f"consistente com ruído de detecção, fixes parecem ter funcionado.")
        elif std < mae * 0.3:
            print(f"⚠️  {eixo} tem erro sistemático relevante (MAE={mae:.3f}, "
                  f"baixa variabilidade) — revisar {referencia_fix}.")
        else:
            print(f"🟡 Erro em {eixo} tem MAE={mae:.3f} com variabilidade alta — "
                  f"provavelmente ruído do YOLO frame a frame, não bug sistemático.")

    diagnostico(mae_x, std_x, "X", "escala/resolução (frame_w vs pixelWidth)")
    diagnostico(mae_z, std_z, "Z", "flip do eixo Y / mapeamento de eixos")

    # ============================================
    # Gráficos
    # ============================================
    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)

    axes[0].plot(real["timestamp_s"], real["real_x"], "o-", label="Real (gabarito)", alpha=0.6)
    axes[0].plot(shadow_valid["timestamp_s"], shadow_valid["shadow_x"], "x-", label="Shadow", alpha=0.8)
    axes[0].set_ylabel("X")
    axes[0].legend()
    axes[0].set_title("Trajetória X: Real vs Shadow")

    axes[1].plot(real["timestamp_s"], real["real_z"], "o-", label="Real (gabarito)", alpha=0.6)
    axes[1].plot(shadow_valid["timestamp_s"], shadow_valid["shadow_z"], "x-", label="Shadow", alpha=0.8)
    axes[1].set_ylabel("Z")
    axes[1].legend()
    axes[1].set_title("Trajetória Z: Real vs Shadow")

    # 🆕 Agora plota o erro em módulo, sempre ≥ 0
    axes[2].plot(t_shadow_valid, err_x, label="Erro |X| (módulo)")
    axes[2].plot(t_shadow_valid, err_z, label="Erro |Z| (módulo)")
    axes[2].axhline(0, color="k", linewidth=0.5)
    axes[2].set_ylabel("Erro absoluto")
    axes[2].set_xlabel("Tempo do vídeo (s)")
    axes[2].legend()
    axes[2].set_title("Erro em módulo ao longo do tempo")

    plt.tight_layout()
    out_path = "comparacao_real_vs_shadow.png"
    plt.savefig(out_path, dpi=150)
    print(f"\n📊 Gráfico salvo em: {out_path}")


if __name__ == "__main__":
    main()