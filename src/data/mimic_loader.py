import os
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Any
import numpy as np
import pandas as pd
import psutil

from src.utils.logger import get_logger

logger = get_logger()


class MIMICLoader:
    """A memory-efficient loader for handling large MIMIC-IV clinical datasets."""

    def __init__(self) -> None:
        self.cohort: Optional[pd.DataFrame] = None
        self.stay_intime: Dict[Any, Any] = {}
        self.hadm_intime: Dict[Any, Any] = {}
        self.hadm_stay: Dict[Any, Any] = {}

    def _log_memory(self, step_name: str) -> None:
        """Logs current resident set size (RSS) memory usage of the process.

        Args:
            step_name: Name of the step to associate with the memory log.
        """
        process = psutil.Process(os.getpid())
        mem_mb = process.memory_info().rss / (1024 * 1024)
        logger.info(f"[Memory Profiler] Step: {step_name} | Current RSS Memory: {mem_mb:.2f} MB")

    def _locate_file(self, mimic_dir: str, base_name: str) -> str:
        """Locates a MIMIC-IV CSV or CSV.GZ file inside the given folder,

        handling potential subdirectories and case differences.

        Args:
            mimic_dir: The directory containing MIMIC-IV tables.
            base_name: The base filename (e.g., 'patients.csv').

        Returns:
            str: Resolved absolute path to the file.

        Raises:
            FileNotFoundError: If the file cannot be located.
        """
        path = Path(mimic_dir)
        patterns = [
            base_name,
            f"{base_name}.gz",
            f"**/{base_name}",
            f"**/{base_name}.gz"
        ]

        # Case-sensitive search first, then case-insensitive search if nothing is found
        for pattern in patterns:
            matches = list(path.glob(pattern))
            if matches:
                return str(matches[0])

        for pattern in patterns:
            # Case-insensitive checks
            matches = list(path.glob(pattern.lower()))
            if matches:
                return str(matches[0])
            matches = list(path.glob(pattern.upper()))
            if matches:
                return str(matches[0])

        # Default fallback to raise error
        fallback_path = path / base_name
        raise FileNotFoundError(f"MIMIC-IV table file '{base_name}' not found under: {mimic_dir}")

    def load_cohort(
        self, mimic_dir: str, max_patients: Optional[int] = 5000, dry_run: bool = False
    ) -> pd.DataFrame:
        """Builds the base ICU cohort by merging patients, admissions, and icustays.

        Filters to the first ICU stay per patient.

        Args:
            mimic_dir: The root directory containing MIMIC-IV tables.
            max_patients: Maximum number of patients to retain.
            dry_run: If True, reads only the first 1000 rows of each table.

        Returns:
            pd.DataFrame: Cohort DataFrame with columns like stay_id, subject_id, hadm_id, intime, etc.
        """
        self._log_memory("load_cohort START")

        patients_path = self._locate_file(mimic_dir, "patients.csv")
        admissions_path = self._locate_file(mimic_dir, "admissions.csv")
        icustays_path = self._locate_file(mimic_dir, "icustays.csv")

        nrows = 1000 if dry_run else None

        logger.info(f"Reading patients from {patients_path} (dry_run={dry_run})")
        patients = pd.read_csv(patients_path, nrows=nrows)
        if max_patients and not dry_run:
            patients = patients.head(max_patients)

        logger.info(f"Reading admissions from {admissions_path} (dry_run={dry_run})")
        admissions = pd.read_csv(admissions_path, nrows=nrows)

        logger.info(f"Reading icustays from {icustays_path} (dry_run={dry_run})")
        icustays = pd.read_csv(icustays_path, nrows=nrows)

        # Merge patients, admissions, and icustays
        cohort = icustays.merge(patients, on="subject_id", how="inner")
        cohort = cohort.merge(admissions, on=["subject_id", "hadm_id"], how="inner")

        # Sort and filter to the first ICU stay per patient
        cohort["intime"] = pd.to_datetime(cohort["intime"])
        cohort = cohort.sort_values(by=["subject_id", "intime"])
        cohort = cohort.groupby("subject_id").first().reset_index()

        if max_patients and dry_run:
            cohort = cohort.head(max_patients)

        # Build local lookup dicts to optimize downstream mapping without reloading tables
        self.cohort = cohort
        self.stay_intime = cohort.set_index("stay_id")["intime"].to_dict()
        self.hadm_intime = cohort.set_index("hadm_id")["intime"].to_dict()
        self.hadm_stay = cohort.set_index("hadm_id")["stay_id"].to_dict()

        self._log_memory("load_cohort END")
        return cohort

    def load_vitals_chunked(
        self,
        chartevents_path: str,
        subject_ids: List[int],
        itemids: List[int],
        chunksize: int = 100000,
        dry_run: bool = False
    ) -> pd.DataFrame:
        """Loads vital signs from chartevents.csv in chunks to prevent memory overhead.

        Bins vitals into 1-hour intervals relative to admission intime.

        Args:
            chartevents_path: Path to chartevents.csv.
            subject_ids: List of subject IDs to filter.
            itemids: List of itemids representing vital signs to query.
            chunksize: Number of rows per read chunk.
            dry_run: If True, processes only the first 1000 rows.

        Returns:
            pd.DataFrame: Pivot-table of hourly vitals, indexed by (stay_id, hour_bin).
        """
        self._log_memory("load_vitals_chunked START")
        logger.info(f"Loading chunked vitals from {chartevents_path} (dry_run={dry_run})")

        if not self.stay_intime:
            raise ValueError("Cohort intime lookup is not initialized. Run load_cohort first.")

        subject_ids_set = set(subject_ids)
        itemids_set = set(itemids)
        chunks_list = []

        if dry_run:
            chunks = [pd.read_csv(chartevents_path, nrows=1000)]
        else:
            chunks = pd.read_csv(chartevents_path, chunksize=chunksize)

        for chunk in chunks:
            # Filter chunk rows based on query keys
            filtered = chunk[
                chunk["subject_id"].isin(subject_ids_set) & chunk["itemid"].isin(itemids_set)
            ].copy()

            if not filtered.empty:
                filtered["charttime"] = pd.to_datetime(filtered["charttime"])
                filtered["intime"] = filtered["stay_id"].map(self.stay_intime)
                filtered = filtered.dropna(subset=["intime"])

                if not filtered.empty:
                    filtered["intime"] = pd.to_datetime(filtered["intime"])
                    hours = (filtered["charttime"] - filtered["intime"]).dt.total_seconds() / 3600
                    filtered["hour_bin"] = np.floor(hours).astype(int)

                    # Restrict observations to first 48 hours
                    filtered = filtered[(filtered["hour_bin"] >= 0) & (filtered["hour_bin"] < 48)]
                    if not filtered.empty:
                        chunks_list.append(filtered[["stay_id", "hour_bin", "itemid", "valuenum"]])

        if not chunks_list:
            logger.warning("No vital signs matched the criteria.")
            empty_index = pd.MultiIndex.from_tuples([], names=["stay_id", "hour_bin"])
            return pd.DataFrame(columns=itemids, index=empty_index)

        df_vitals = pd.concat(chunks_list, ignore_index=True)

        # Pivot to wide format: index=(stay_id, hour_bin), columns=itemid
        vitals_pivot = df_vitals.pivot_table(
            index=["stay_id", "hour_bin"],
            columns="itemid",
            values="valuenum",
            aggfunc="mean"
        )

        self._log_memory("load_vitals_chunked END")
        return vitals_pivot

    def load_labs_chunked(
        self,
        labevents_path: str,
        subject_ids: List[int],
        chunksize: int = 100000,
        dry_run: bool = False
    ) -> pd.DataFrame:
        """Loads laboratory measurements from labevents.csv in chunks to prevent memory overhead.

        Bins measurements into 1-hour intervals relative to admission intime.

        Args:
            labevents_path: Path to labevents.csv.
            subject_ids: List of subject IDs to filter.
            chunksize: Number of rows per read chunk.
            dry_run: If True, processes only the first 1000 rows.

        Returns:
            pd.DataFrame: Pivot-table of hourly labs, indexed by (stay_id, hour_bin).
        """
        self._log_memory("load_labs_chunked START")
        logger.info(f"Loading chunked labevents from {labevents_path} (dry_run={dry_run})")

        if not self.hadm_intime:
            raise ValueError("Cohort intime lookup is not initialized. Run load_cohort first.")

        # Standard lab itemids: creatinine (50912), WBC (51301), hemoglobin (51222),
        # platelets (51265), sodium (50983), potassium (50971)
        lab_itemids = {50912, 51301, 51222, 51265, 50983, 50971}
        subject_ids_set = set(subject_ids)
        chunks_list = []

        if dry_run:
            chunks = [pd.read_csv(labevents_path, nrows=1000)]
        else:
            chunks = pd.read_csv(labevents_path, chunksize=chunksize)

        for chunk in chunks:
            filtered = chunk[
                chunk["subject_id"].isin(subject_ids_set) & chunk["itemid"].isin(lab_itemids)
            ].copy()

            if not filtered.empty:
                filtered["charttime"] = pd.to_datetime(filtered["charttime"])
                # Map lab admission to the corresponding ICU stay
                filtered["intime"] = filtered["hadm_id"].map(self.hadm_intime)
                filtered["stay_id"] = filtered["hadm_id"].map(self.hadm_stay)
                filtered = filtered.dropna(subset=["intime", "stay_id"])

                if not filtered.empty:
                    filtered["intime"] = pd.to_datetime(filtered["intime"])
                    hours = (filtered["charttime"] - filtered["intime"]).dt.total_seconds() / 3600
                    filtered["hour_bin"] = np.floor(hours).astype(int)

                    # Restrict labs to first 48 hours
                    filtered = filtered[(filtered["hour_bin"] >= 0) & (filtered["hour_bin"] < 48)]
                    if not filtered.empty:
                        chunks_list.append(filtered[["stay_id", "hour_bin", "itemid", "valuenum"]])

        if not chunks_list:
            logger.warning("No lab events matched the criteria.")
            empty_index = pd.MultiIndex.from_tuples([], names=["stay_id", "hour_bin"])
            return pd.DataFrame(columns=list(lab_itemids), index=empty_index)

        df_labs = pd.concat(chunks_list, ignore_index=True)

        # Pivot to wide format: index=(stay_id, hour_bin), columns=itemid
        labs_pivot = df_labs.pivot_table(
            index=["stay_id", "hour_bin"],
            columns="itemid",
            values="valuenum",
            aggfunc="mean"
        )

        self._log_memory("load_labs_chunked END")
        return labs_pivot

    def load_diagnoses(
        self, mimic_dir: str, subject_ids: List[int], dry_run: bool = False
    ) -> pd.DataFrame:
        """Loads diagnoses_icd table filtered by subject_ids.

        Args:
            mimic_dir: Root directory of MIMIC-IV.
            subject_ids: List of subject IDs to filter.
            dry_run: If True, loads only first 1000 rows.

        Returns:
            pd.DataFrame: Filtered diagnoses.
        """
        self._log_memory("load_diagnoses START")
        path = self._locate_file(mimic_dir, "diagnoses_icd.csv")
        logger.info(f"Loading diagnoses from {path} (dry_run={dry_run})")

        nrows = 1000 if dry_run else None
        df = pd.read_csv(path, nrows=nrows)
        subject_ids_set = set(subject_ids)
        filtered = df[df["subject_id"].isin(subject_ids_set)].copy()

        self._log_memory("load_diagnoses END")
        return filtered

    def build_static_features(self, cohort_df: pd.DataFrame) -> pd.DataFrame:
        """Extracts demographic and admission-specific static features.

        Calculates age at admission, encodes gender, and one-hot encodes admission type
        and insurance.

        Args:
            cohort_df: Base ICU cohort DataFrame.

        Returns:
            pd.DataFrame: Static features DataFrame, indexed by stay_id.
        """
        self._log_memory("build_static_features START")
        logger.info("Building static features...")

        required_cols = [
            "stay_id", "gender", "anchor_age", "anchor_year", "admittime",
            "admission_type", "insurance", "los"
        ]
        for col in required_cols:
            if col not in cohort_df.columns:
                raise KeyError(f"Required column '{col}' is missing from cohort_df.")

        # Age at admission = anchor_age + (admit_year - anchor_year)
        admit_year = pd.to_datetime(cohort_df["admittime"]).dt.year
        age = cohort_df["anchor_age"] + (admit_year - cohort_df["anchor_year"])

        # Gender: Male (1), Female (0)
        gender_binary = (cohort_df["gender"] == "M").astype(int)

        # One-hot encoding categorical variables
        admission_dummies = pd.get_dummies(cohort_df["admission_type"], prefix="adm_type", dtype=int)
        insurance_dummies = pd.get_dummies(cohort_df["insurance"], prefix="insurance", dtype=int)

        # Build feature DataFrame
        static_features = pd.DataFrame({
            "stay_id": cohort_df["stay_id"],
            "age_at_admission": age,
            "gender_binary": gender_binary,
            "los": cohort_df["los"]
        })

        static_features = pd.concat([static_features, admission_dummies, insurance_dummies], axis=1)
        static_features = static_features.set_index("stay_id")

        self._log_memory("build_static_features END")
        return static_features

    def merge_features(
        self,
        cohort: pd.DataFrame,
        vitals: pd.DataFrame,
        labs: pd.DataFrame,
        static: pd.DataFrame
    ) -> Tuple[pd.DataFrame, pd.Series]:
        """Forward-fills vitals, aggregates labs to mean/std over 48 hours, and joins with static features.

        Args:
            cohort: Base ICU cohort DataFrame.
            vitals: Hourly vital sign pivot table.
            labs: Hourly lab measurement pivot table.
            static: Static features DataFrame.

        Returns:
            Tuple containing:
                - X (pd.DataFrame): Flat merged feature matrix, indexed by stay_id.
                - y (pd.Series): Binary ICU mortality label ('hospital_expire_flag').
        """
        self._log_memory("merge_features START")
        logger.info("Merging and consolidating patient features...")

        stay_ids = cohort["stay_id"].unique()

        # 1. Forward-fill and backward-fill vitals over the 48 hourly bins
        full_vitals_index = pd.MultiIndex.from_product([stay_ids, range(48)], names=["stay_id", "hour_bin"])
        vitals_reindexed = vitals.reindex(full_vitals_index)
        vitals_filled = vitals_reindexed.groupby("stay_id", group_keys=False).ffill().bfill()

        # Flatten vitals from multi-row per patient into single row wide columns
        vitals_flat = vitals_filled.unstack(level="hour_bin")
        vitals_flat.columns = [f"vital_{itemid}_h{hour}" for itemid, hour in vitals_flat.columns]

        # 2. Aggregate labs over the 48-hour window (mean + std)
        labs_mean = labs.groupby("stay_id").mean()
        labs_std = labs.groupby("stay_id").std()

        labs_mean.columns = [f"lab_{itemid}_mean" for itemid in labs_mean.columns]
        labs_std.columns = [f"lab_{itemid}_std" for itemid in labs_std.columns]

        labs_flat = pd.concat([labs_mean, labs_std], axis=1)
        labs_flat = labs_flat.reindex(stay_ids)

        # 3. Compile everything together with static features and target
        cohort_indexed = cohort.set_index("stay_id")
        y = cohort_indexed["hospital_expire_flag"]

        # Ensure index alignment across tables
        X = static.copy()
        X = X.join(vitals_flat, how="left")
        X = X.join(labs_flat, how="left")

        # Align shapes & ordering to matches stay_ids
        X = X.reindex(stay_ids)
        y = y.reindex(stay_ids).astype(int)

        self._log_memory("merge_features END")
        return X, y
