import pickle
import pandas as pd
import numpy as np

MODEL_PATH = "best_ckd_model.pkl"


try:
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
except:
    raise FileNotFoundError(" best_ckd_model.pkl not found. Train model first!")


fields = [
    "age_years",
    "blood_pressure_mm_hg",
    "specific_gravity",
    "albumin_level",
    "sugar_level",
    "red_blood_cells (normal/abnormal)",
    "pus_cells (normal/abnormal)",
    "pus_cell_clumps (present/notpresent)",
    "bacteria (present/notpresent)",
    "blood_glucose_random_mg_dl",
    "blood_urea_mg_dl",
    "serum_creatinine_mg_dl",
    "sodium_meq_l",
    "potassium_meq_l",
    "hemoglobin_g_per_dl",
    "packed_cell_volume_percent",
    "white_blood_cell_count_per_cumm",
    "red_blood_cell_count_millions_per_cmm",
    "hypertension (yes/no)",
    "diabetes_mellitus (yes/no)",
    "coronary_artery_disease (yes/no)",
    "appetite (good/poor)",
    "pedal_edema (yes/no)",
    "anemia (yes/no)"
]

def get_input():
    values = []
    print("\n=== Enter Patient Details ===\n")

    for f in fields:
        while True:
            val = input(f"{f}: ").strip().lower()

            if val == "":
                print(" Cannot be empty. Try again.")
                continue

            
            if val in ["yes", "no", "normal", "abnormal", "present", "notpresent", "good", "poor"]:
                values.append(val)
                break

            
            try:
                values.append(float(val))
                break
            except:
                print(" Enter a valid number or valid text. Try again.")

    return values


def main():
    raw_values = get_input()

    df_input = pd.DataFrame([raw_values], columns=[
        "age_years", "blood_pressure_mm_hg", "specific_gravity", "albumin_level", "sugar_level",
        "red_blood_cells", "pus_cells", "pus_cell_clumps", "bacteria", "blood_glucose_random_mg_dl",
        "blood_urea_mg_dl", "serum_creatinine_mg_dl", "sodium_meq_l", "potassium_meq_l",
        "hemoglobin_g_per_dl", "packed_cell_volume_percent", "white_blood_cell_count_per_cumm",
        "red_blood_cell_count_millions_per_cmm", "hypertension", "diabetes_mellitus",
        "coronary_artery_disease", "appetite", "pedal_edema", "anemia"
    ])


    result = model.predict(df_input)[0]
    status = "🛑 CKD Affected!" if result == 1 else " Normal "

    print("\n===========================")
    print("      PREDICTION RESULT")
    print("===========================\n")
    print(" Result:", status)
    print("\n===========================\n")


if __name__ == "__main__":
    main()
