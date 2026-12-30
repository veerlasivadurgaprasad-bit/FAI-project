"""Decision tree triage model trained with information gain (entropy).

Syllabus module: Module IX — Machine Learning (Decision Trees).
Uses scikit-learn's DecisionTreeClassifier with criterion="entropy" as permitted
by the project rules. Trained ONLY on synthetic data (`data/triage.csv`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from knowledge.ontology import AGE_GROUPS, SYMPTOM_IDS
from knowledge.rules import URGENCY_ORDER

DEFAULT_CSV_PATH = Path(__file__).resolve().parent.parent / "data" / "triage.csv"
DISCLAIMER_SYNTHETIC = (
    "Accuracy is measured on synthetic simulated data only and shows nothing about "
    "real medical accuracy."
)


@dataclass
class TreePrediction:
    """Prediction and path trace from the entropy decision tree."""

    urgency: str
    probabilities: Dict[str, float]
    decision_path: List[str]


class TriageTreeModel:
    """Wrapper around sklearn DecisionTreeClassifier(criterion='entropy')."""

    def __init__(self, csv_path: Optional[Path] = None, seed: int = 42) -> None:
        self.csv_path = csv_path or DEFAULT_CSV_PATH
        self.seed = seed
        self.feature_names: List[str] = [f"age_{g}" for g in AGE_GROUPS] + list(SYMPTOM_IDS)
        self.classes: List[str] = list(URGENCY_ORDER)
        self.model = DecisionTreeClassifier(
            criterion="entropy",
            max_depth=15,
            min_samples_leaf=2,
            random_state=seed,
        )
        self.accuracy: float = 0.0
        self.macro_f1: float = 0.0
        self.confusion: List[List[int]] = []
        self.report_text: str = ""
        self.train_size: int = 0
        self.test_size: int = 0
        self.disclaimer: str = DISCLAIMER_SYNTHETIC
        self._train()

    def _encode_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        features = pd.DataFrame(index=df.index)
        for age in AGE_GROUPS:
            features[f"age_{age}"] = (df["age_group"] == age).astype(int)
        for sym in SYMPTOM_IDS:
            features[sym] = df[sym].astype(int)
        return features[self.feature_names]

    def _encode_single(self, age_group: str, symptoms: Iterable[str]) -> pd.DataFrame:
        sym_set = set(symptoms)
        row: Dict[str, int] = {}
        for age in AGE_GROUPS:
            row[f"age_{age}"] = 1 if age_group == age else 0
        for sym in SYMPTOM_IDS:
            row[sym] = 1 if sym in sym_set else 0
        return pd.DataFrame([row], columns=self.feature_names)

    def _train(self) -> None:
        df = pd.read_csv(self.csv_path)
        X = self._encode_dataframe(df)
        y = df["urgency"]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=self.seed, stratify=y
        )
        self.train_size = len(X_train)
        self.test_size = len(X_test)

        self.model.fit(X_train, y_train)
        preds = self.model.predict(X_test)

        self.accuracy = float(accuracy_score(y_test, preds))
        self.macro_f1 = float(f1_score(y_test, preds, labels=self.classes, average="macro"))
        self.confusion = confusion_matrix(y_test, preds, labels=self.classes).tolist()
        self.report_text = classification_report(
            y_test, preds, labels=self.classes, zero_division=0
        )

    def predict(self, age_group: str, symptoms: Iterable[str]) -> TreePrediction:
        """Predict urgency and return the exact split checks walked in the tree."""
        sample = self._encode_single(age_group, symptoms)
        pred_label = str(self.model.predict(sample)[0])
        proba_arr = self.model.predict_proba(sample)[0]
        model_classes = [str(c) for c in self.model.classes_]
        probs = {cls: 0.0 for cls in self.classes}
        for cls, p in zip(model_classes, proba_arr):
            probs[cls] = round(float(p), 4)

        # Trace actual decision path inside the trained tree
        node_indicator = self.model.decision_path(sample)
        feature_idx = self.model.tree_.feature
        threshold = self.model.tree_.threshold
        values = sample.iloc[0].to_dict()

        path_steps: List[str] = []
        node_ids = node_indicator.indices[
            node_indicator.indptr[0] : node_indicator.indptr[1]
        ]
        for nid in node_ids:
            f_idx = int(feature_idx[nid])
            if f_idx < 0:  # Leaf node
                break
            fname = self.feature_names[f_idx]
            val = values[fname]
            op = "<=" if val <= threshold[nid] else ">"
            answer = "No" if val == 0 else "Yes"
            path_steps.append(f"{fname} = {answer} ({val} {op} {threshold[nid]:.1f})")

        return TreePrediction(
            urgency=pred_label,
            probabilities=probs,
            decision_path=path_steps,
        )


_CACHED_MODEL: Optional[TriageTreeModel] = None


def get_triage_tree(csv_path: Optional[Path] = None, seed: int = 42) -> TriageTreeModel:
    """Return a cached trained decision tree (instant deterministic training)."""
    global _CACHED_MODEL
    if csv_path is not None or seed != 42:
        return TriageTreeModel(csv_path=csv_path, seed=seed)
    if _CACHED_MODEL is None:
        _CACHED_MODEL = TriageTreeModel(seed=42)
    return _CACHED_MODEL
