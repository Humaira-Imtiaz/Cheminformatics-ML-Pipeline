import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, Descriptors
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")


class CheminformaticsMLSystem:
    """Generate RDKit features, train property-specific regressors, and screen SMILES."""

    def __init__(self, target_properties=None, random_state=42):
        self.target_properties = target_properties or ["HOMO", "LUMO", "Bandgap"]
        self.random_state = random_state
        self.models = {}
        self.scalers = {}
        self.evaluation_results = {}
        self.features_list = [
            "MolWt", "LogP", "TPSA", "NumHDonors", "NumHAcceptors",
            "NumAromaticRings", "NumRotatableBonds", "FormalCharge",
            "HeavyAtomCount",
        ]
        self.fp_cols = [f"FP_{i}" for i in range(2048)]
        self.all_feature_names = self.features_list + self.fp_cols

    @staticmethod
    def validate_and_standardize_smiles(smiles_list):
        valid_smiles, valid_mols = [], []
        for value in smiles_list:
            smi = str(value).strip() if pd.notna(value) else ""
            mol = Chem.MolFromSmiles(smi) if smi else None
            if mol is None:
                warnings.warn(f"Invalid SMILES skipped: {value}")
                continue
            valid_smiles.append(Chem.MolToSmiles(mol, canonical=True))
            valid_mols.append(mol)
        return valid_smiles, valid_mols

    def generate_features(self, smiles_list):
        valid_smiles, valid_mols = self.validate_and_standardize_smiles(smiles_list)
        rows = []
        for mol in valid_mols:
            row = {
                "MolWt": Descriptors.ExactMolWt(mol),
                "LogP": Descriptors.MolLogP(mol),
                "TPSA": Descriptors.TPSA(mol),
                "NumHDonors": Descriptors.NumHDonors(mol),
                "NumHAcceptors": Descriptors.NumHAcceptors(mol),
                "NumAromaticRings": Descriptors.NumAromaticRings(mol),
                "NumRotatableBonds": Descriptors.NumRotatableBonds(mol),
                "FormalCharge": Chem.GetFormalCharge(mol),
                "HeavyAtomCount": mol.GetNumHeavyAtoms(),
            }

            fingerprint = AllChem.GetMorganFingerprintAsBitVect(
                mol, radius=2, nBits=2048
            )
            # Allocate the full fingerprint length before RDKit writes the bits.
            fp_array = np.zeros((2048,), dtype=np.int8)
            DataStructs.ConvertToNumpyArray(fingerprint, fp_array)
            row.update({f"FP_{i}": int(bit) for i, bit in enumerate(fp_array)})
            rows.append(row)

        columns = self.all_feature_names
        df_features = pd.DataFrame(rows, columns=columns)
        df_features.insert(0, "SMILES", valid_smiles)
        return df_features

    def train_models(self, df_data):
        print("\n--- Training Models ---")
        missing = [c for c in ["SMILES", *self.all_feature_names] if c not in df_data]
        if missing:
            raise ValueError(
                "Training table is missing required columns: " + ", ".join(missing)
            )

        for target in self.target_properties:
            if target not in df_data.columns:
                print(f"Skipping {target}: target column not found.")
                continue

            target_data = df_data.dropna(subset=[target]).copy()
            X = target_data[self.all_feature_names].apply(
                pd.to_numeric, errors="coerce"
            )
            y = pd.to_numeric(target_data[target], errors="coerce")
            valid_rows = X.notna().all(axis=1) & y.notna()
            X, y = X.loc[valid_rows], y.loc[valid_rows]

            if len(X) < 5:
                print(f"Skipping {target}: at least 5 complete rows are required.")
                continue

            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=self.random_state
            )

            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            self.scalers[target] = scaler
            self.models[target] = {}
            self.evaluation_results[target] = {}

            print(f"Training models for target: {target}...")
            candidates = {
                "RF": RandomForestRegressor(
                    n_estimators=300, random_state=self.random_state, n_jobs=-1
                ),
                "XGB": XGBRegressor(
                    n_estimators=300,
                    learning_rate=0.05,
                    max_depth=6,
                    random_state=self.random_state,
                    objective="reg:squarederror",
                    n_jobs=-1,
                ),
            }

            for model_name, model in candidates.items():
                model.fit(X_train_scaled, y_train)
                self.models[target][model_name] = model
                metrics = self._evaluate_model(
                    target, model_name, model, X_test_scaled, y_test
                )
                self.evaluation_results[target][model_name] = {
                    **metrics,
                    "y_true": y_test.to_numpy(),
                    "y_pred": model.predict(X_test_scaled),
                }

    @staticmethod
    def _evaluate_model(target, model_name, model, X_test, y_test):
        y_pred = model.predict(X_test)
        metrics = {
            "R2": r2_score(y_test, y_pred),
            "RMSE": float(np.sqrt(mean_squared_error(y_test, y_pred))),
            "MAE": mean_absolute_error(y_test, y_pred),
        }
        print(
            f"  [{model_name}] R2: {metrics['R2']:.3f} | "
            f"RMSE: {metrics['RMSE']:.3f} | MAE: {metrics['MAE']:.3f}"
        )
        return metrics

    def virtual_screening(self, smiles_list, rank_by=None, ascending=False):
        print("\n--- Virtual Screening ---")
        df_features = self.generate_features(smiles_list)
        if df_features.empty:
            return pd.DataFrame(columns=["SMILES"])

        X_new = df_features[self.all_feature_names]
        results = df_features[["SMILES"]].copy()

        for target in self.target_properties:
            if target not in self.models:
                continue
            scaler = self.scalers[target]
            X_new_scaled = scaler.transform(X_new)
            # Use XGBoost consistently for screening.
            model = self.models[target].get("XGB")
            if model is not None:
                results[f"Predicted_{target}"] = model.predict(X_new_scaled)

        sort_column = f"Predicted_{rank_by}" if rank_by else None
        if sort_column and sort_column in results.columns:
            results = results.sort_values(
                by=sort_column, ascending=ascending
            ).reset_index(drop=True)
        return results

    def generate_visualizations(
        self, target, y_true, y_pred, model_name, model_obj, output_dir="."
    ):
        print(f"\n--- Generating Holdout Visualizations for {target} ---")
        fig, axes = plt.subplots(1, 3, figsize=(16, 5))

        sns.scatterplot(x=y_true, y=y_pred, alpha=0.7, ax=axes[0])
        low = min(np.min(y_true), np.min(y_pred))
        high = max(np.max(y_true), np.max(y_pred))
        axes[0].plot([low, high], [low, high], "r--")
        axes[0].set_title(f"{target}: Actual vs Predicted")
        axes[0].set_xlabel("Actual")
        axes[0].set_ylabel("Predicted")

        residuals = np.asarray(y_true) - np.asarray(y_pred)
        sns.histplot(residuals, kde=True, ax=axes[1])
        axes[1].set_title("Holdout Residual Distribution")
        axes[1].set_xlabel("Actual - Predicted")

        importances = model_obj.feature_importances_[:len(self.features_list)]
        order = np.argsort(importances)[::-1]
        sns.barplot(
            x=importances[order],
            y=[self.features_list[i] for i in order],
            ax=axes[2],
        )
        axes[2].set_title("RDKit Descriptor Importances")

        fig.tight_layout()
        output_path = f"{output_dir}/{target}_{model_name}_plots.png"
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"Plots saved as {output_path}")


if __name__ == "__main__":
    print("Initializing Cheminformatics ML System...")

    try:
        data = pd.read_csv("training_data.csv")
    except FileNotFoundError:
        raise SystemExit(
            "training_data.csv not found. Provide a CSV with SMILES, HOMO, "
            "LUMO, and Bandgap columns."
        )

    required_columns = ["SMILES", "HOMO", "LUMO", "Bandgap"]
    missing_columns = [c for c in required_columns if c not in data.columns]
    if missing_columns:
        raise SystemExit(
            "training_data.csv is missing columns: " + ", ".join(missing_columns)
        )

    # Keep only valid molecules and canonicalize SMILES before feature generation.
    data = data.dropna(subset=["SMILES"]).copy()
    canonical_smiles, valid_indices = [], []
    for idx, value in data["SMILES"].items():
        mol = Chem.MolFromSmiles(str(value).strip())
        if mol is not None:
            canonical_smiles.append(Chem.MolToSmiles(mol, canonical=True))
            valid_indices.append(idx)
        else:
            warnings.warn(f"Invalid training SMILES skipped: {value}")
    data = data.loc[valid_indices].copy().reset_index(drop=True)
    data["SMILES"] = canonical_smiles

    for target in ["HOMO", "LUMO", "Bandgap"]:
        data[target] = pd.to_numeric(data[target], errors="coerce")

    system = CheminformaticsMLSystem()
    print("\nExtracting RDKit features for training molecules...")
    df_features = system.generate_features(data["SMILES"])
    if len(df_features) != len(data):
        raise SystemExit("Feature generation did not return one row per valid SMILES.")

    # Both tables now have the same row order; no many-to-many SMILES merge is used.
    df_train = pd.concat(
        [data.reset_index(drop=True), df_features.drop(columns=["SMILES"])],
        axis=1,
    )
    system.train_models(df_train)

    if not system.models:
        raise SystemExit("No models were trained. Check the amount and quality of data.")

    unseen_smiles = [
        "c1ccc(cc1)C#N",
        "c1cc(sc1)c2sccc2",
        "c1ccc2c(c1)oc3ccccc3",
        "INVALID_SMILES_TEST",
    ]
    predictions = system.virtual_screening(
        unseen_smiles, rank_by="Bandgap", ascending=True
    )
    print("\n--- Ranked Candidates (lowest predicted Bandgap first) ---")
    print(predictions.to_string(index=False))

    # Plot only held-out test predictions, not predictions on the training set.
    target = "Bandgap"
    if target in system.evaluation_results:
        model_name = "XGB"
        result = system.evaluation_results[target].get(model_name)
        if result:
            system.generate_visualizations(
                target,
                result["y_true"],
                result["y_pred"],
                model_name,
                system.models[target][model_name],
            )

    print("\nPipeline run completed.")
