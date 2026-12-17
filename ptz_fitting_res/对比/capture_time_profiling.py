import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

MOTION_XLSX = r"D:\pyprogramfile\ptz_control_local\base_service\ptz_fitting_res\对比\motion1.xlsx"
TOTAL_XLSX  = r"D:\pyprogramfile\ptz_control_local\base_service\ptz_fitting_res\对比\motion_with_focus.xlsx"
OUT_DIR     = Path("ptz_metrics_out1")
DPI         = 300
DRAW_Y_EQ_X = True

def load_xlsx(path: str) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name=0, engine="openpyxl")
    df.columns = [str(c).strip() for c in df.columns]
    return df

def ensure_cols(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in ["Actual_Time", "Theory_Time"]:
        if c not in df.columns:
            raise ValueError(f"Missing column: {c}. Found: {list(df.columns)}")
    df["Actual_Time"] = pd.to_numeric(df["Actual_Time"], errors="coerce")
    df["Theory_Time"] = pd.to_numeric(df["Theory_Time"], errors="coerce")
    df = df.dropna(subset=["Actual_Time", "Theory_Time"]).reset_index(drop=True)
    return df

def metrics(df: pd.DataFrame) -> dict:
    y = df["Actual_Time"].to_numpy(float)
    x = df["Theory_Time"].to_numpy(float)
    e = y - x
    ae = np.abs(e)
    mae = float(ae.mean())
    rmse = float(np.sqrt(np.mean(e**2)))
    mape = float(np.mean(ae / np.maximum(np.abs(x), 1e-12)) * 100.0)
    ss_res = float(np.sum((y - x)**2))
    ss_tot = float(np.sum((y - np.mean(y))**2))
    r2 = float(1 - ss_res / np.maximum(ss_tot, 1e-12))
    return {"N": int(len(df)), "MAE(s)": mae, "RMSE(s)": rmse, "MAPE(%)": mape, "R^2": r2}

def metrics_text(m: dict) -> str:
    return (
        f"N={m['N']}\n"
        f"MAE={m['MAE(s)']:.2f}s\n"
        f"RMSE={m['RMSE(s)']:.2f}s\n"
        f"MAPE={m['MAPE(%)']:.2f}%\n"
        f"R$^2$={m['R^2']:.2f}"
    )

def parity_with_residual_color(df: pd.DataFrame, title: str, out_path: Path):
    m = metrics(df)

    x = df["Theory_Time"].to_numpy(float)
    y = df["Actual_Time"].to_numpy(float)
    residual = y - x  # 正：实际更慢；负：实际更快

    plt.figure(figsize=(6.2, 5.2))

    sc = plt.scatter(x, y, c=residual, s=30, alpha=0.9)
    plt.colorbar(sc, label="Residual (Actual − Theory) [s]")

    if DRAW_Y_EQ_X:
        lo = min(np.min(x), np.min(y))
        hi = max(np.max(x), np.max(y))
        plt.plot([lo, hi], [lo, hi], linewidth=1.5, label="y = x")

    plt.xlabel("Theory time (s)")
    plt.ylabel("Actual time (s)")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend()

    plt.text(
        0.02, 0.98, metrics_text(m),
        transform=plt.gca().transAxes,
        va="top", ha="left",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.85, linewidth=0.5)
    )

    plt.tight_layout()
    plt.savefig(out_path, dpi=DPI, bbox_inches="tight")
    plt.close()

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df_motion = ensure_cols(load_xlsx(MOTION_XLSX))
    df_total  = ensure_cols(load_xlsx(TOTAL_XLSX))

    parity_with_residual_color(
        df_motion,
        "Motion-only: Parity plot (Residual-colored)",
        OUT_DIR / "fig_motion_parity_residual.png"
    )
    parity_with_residual_color(
        df_total,
        "",
        OUT_DIR / "fig_total_parity_residual.png"
    )

    print(f"Saved to: {OUT_DIR.resolve()}")

if __name__ == "__main__":
    main()
