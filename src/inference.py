import pandas as pd

def predict(stock, date_str):
    df = pd.read_csv("data/predictions/final_test_with_reliability.csv")
    # Date in CSV is like "2024-01-02"
    # Ensure matching by string
    row = df[(df["stock"] == stock) & (df["date"].astype(str).str.startswith(date_str))]
    
    if len(row) == 0:
        return {"error": "Prediction not found for given stock and date"}
        
    row = row.iloc[0]
    return {
        "stock": stock,
        "date": date_str,
        "p_up": float(row["p_up"]),
        "pred_label": int(row["pred_label"]),
        "confidence": float(row["confidence"]),
        "reliability_score": float(row["reliability_score"]),
        "trade": bool(row["TRADE"])
    }

if __name__ == "__main__":
    print(predict("RELIANCE.NS", "2024-01-02"))
