import os
import json
import shutil
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

JSON_IN = "data/pronostico_personalizado.json"
DOCS_DIR = "."
IMG_OUT = os.path.join(DOCS_DIR, "pronostico.png")
JSON_OUT = os.path.join(DOCS_DIR, "pronostico.json")

def main():
    if not os.path.exists(JSON_IN):
        print("No existe pronostico_personalizado.json todavía.")
        return

    os.makedirs(DOCS_DIR, exist_ok=True)
    shutil.copyfile(JSON_IN, JSON_OUT)

    with open(JSON_IN, "r", encoding="utf-8") as f:
        data = json.load(f)

    df = pd.DataFrame(data.get("forecast", []))
    if df.empty:
        print("El pronóstico está vacío; se omite generación de gráfico.")
        return
    # Convertir UTC a hora local de Río Grande (UTC-3)
    df["time_local"] = pd.to_datetime(df["time_utc"]).dt.tz_convert("America/Argentina/Ushuaia")
    df["ecmwf"] = df["raw_models_wind_kn"].apply(lambda x: x.get("ecmwf"))
    df["gfs"] = df["raw_models_wind_kn"].apply(lambda x: x.get("gfs"))
    df["icon"] = df["raw_models_wind_kn"].apply(lambda x: x.get("icon"))
    df["ifs_hres"] = df["raw_models_wind_kn"].apply(lambda x: x.get("ifs_hres"))

    df_plot = df.head(72)
    trend_calibration = data.get("trend_calibration", {})
    trend_status = trend_calibration.get("status")
    if trend_status == "bias_corrected":
        trend_label = "Tendencia corregida (promedio)"
    elif trend_status == "provisional":
        samples = trend_calibration.get("samples", 0)
        unit = "muestra" if samples == 1 else "muestras"
        trend_label = f"Tendencia provisional ({samples} {unit})"
    else:
        trend_label = "Tendencia (promedio sin calibrar)"

    plt.style.use("default")
    fig, ax = plt.subplots(figsize=(12, 5), dpi=150)
    fig.patch.set_facecolor("#fffaf0")
    ax.set_facecolor("#eef1f2")

    # Modelos crudos (líneas finas de referencia)
    ax.plot(df_plot["time_local"], df_plot["ecmwf"], "--", color="#2878a7", alpha=0.65, linewidth=1.2, label="ECMWF 0,25° (crudo)")
    ax.plot(df_plot["time_local"], df_plot["gfs"], "--", color="#c94d7d", alpha=0.65, linewidth=1.2, label="GFS (crudo)")
    ax.plot(df_plot["time_local"], df_plot["icon"], "--", color="#7a62a8", alpha=0.65, linewidth=1.2, label="ICON (crudo)")
    ax.plot(df_plot["time_local"], df_plot["ifs_hres"], "--", color="#438b4a", alpha=0.75, linewidth=1.2, label="IFS-HRES 9 km (crudo)")

    ax.plot(df_plot["time_local"], df_plot["trend_wind_kn"], color="#c56a16", linewidth=2.5, linestyle="-.", label=trend_label)

    # Pronóstico corregido EARG (línea principal destacada + área de ráfagas)
    ax.plot(df_plot["time_local"], df_plot["wind_kn"], color="#087f77", linewidth=2.8, label="Pronóstico EARG (MOS)")
    ax.fill_between(df_plot["time_local"], df_plot["wind_kn"], df_plot["gust_kn"], color="#f2c94c", alpha=0.22, label="Ráfagas estimadas")
    ax.plot(df_plot["time_local"], df_plot["gust_kn"], ":", color="#b58b00", linewidth=1.4)

    # Formato de ejes
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m %Hh", tz=df_plot["time_local"].dt.tz))
    ax.xaxis.set_major_locator(mdates.HourLocator(interval=6))
    plt.xticks(rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("Nudos (kn)", fontsize=11)
    ax.grid(True, linestyle=":", alpha=0.35, color="#91b1c2")
    ax.tick_params(colors="#18324a")
    ax.spines["bottom"].set_color("#91b1c2")
    ax.spines["top"].set_color("#91b1c2")
    ax.spines["left"].set_color("#91b1c2")
    ax.spines["right"].set_color("#91b1c2")
    ax.yaxis.label.set_color("#18324a")
    ax.xaxis.label.set_color("#18324a")

    modo = "IA Activa (MOS)" if data["agent_mode"] == "ml_mos_active" else "Calibrando (Ensamble inicial)"
    gen_local = pd.to_datetime(data["generated_at_utc"]).tz_convert("America/Argentina/Ushuaia").strftime("%d/%m/%Y %H:%M")
    ax.set_title(f"Pronóstico Hiperlocal EARG - Río Grande | Modo: {modo} | Act: {gen_local}", fontsize=12, pad=12)
    ax.legend(loc="upper right", frameon=True, facecolor="#ffffff", edgecolor="#b9d7e8", fontsize=9)

    plt.tight_layout()
    plt.savefig(IMG_OUT)
    plt.close()
    print(f"Imagen generada en {IMG_OUT}")

if __name__ == "__main__":
    main()
