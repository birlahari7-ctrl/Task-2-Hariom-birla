import pandas as pd


class AutomatedDataPipeline:
    """
    Automated Data Cleaning & Schema Transformation Pipeline
    Dependencies: Python standard syntax + Pandas only.
    """

    def __init__(self, target_schema: dict):
        self.target_schema = target_schema
        self.audit_logs = []

    def _log(self, step: str, rows_before: int, rows_after: int, details: str):
        self.audit_logs.append({
            "step": step,
            "rows_before": rows_before,
            "rows_after": rows_after,
            "rows_impacted": rows_before - rows_after,
            "details": details,
        })

    def normalize_headers(self, df: pd.DataFrame) -> pd.DataFrame:
        """Standardizes column names to lowercase snake_case without special characters."""
        df = df.copy()
        df.columns = (
            df.columns.astype(str)
            .str.strip()
            .str.lower()
            .str.replace(r"[^\w\s]", "", regex=True)
            .str.replace(r"\s+", "_", regex=True)
        )
        return df

    def trim_and_standardize_nulls(self, df: pd.DataFrame) -> pd.DataFrame:
        """Strips whitespace across string columns and converts placeholder strings to pd.NA."""
        df = df.copy()
        null_tokens = ["", "null", "none", "nan", "na", "n/a", "undefined", "-", "missing"]

        str_cols = df.select_dtypes(include=["object", "string"]).columns
        for col in str_cols:
            df[col] = df[col].astype(str).str.strip()
            mask = df[col].str.lower().isin(null_tokens)
            df.loc[mask, col] = pd.NA

        return df

    def clean_numeric_fields(self, df: pd.DataFrame, cols: list) -> pd.DataFrame:
        """Removes currency symbols, commas, and non-numeric noise before casting."""
        df = df.copy()
        for col in cols:
            if col in df.columns:
                cleaned = (
                    df[col]
                    .astype(str)
                    .str.replace(r"[^0-9.\-]", "", regex=True)
                )
                df[col] = pd.to_numeric(cleaned, errors="coerce")
        return df

    def standardize_dates(self, df: pd.DataFrame, cols: list) -> pd.DataFrame:
        """Parses mixed date formats into standardized ISO-8601 (YYYY-MM-DD)."""
        df = df.copy()
        for col in cols:
            if col in df.columns:
                parsed = pd.to_datetime(df[col], format="mixed", errors="coerce")
                df[col] = parsed.dt.strftime("%Y-%m-%d")
        return df

    def handle_duplicates_and_nulls(
        self, df: pd.DataFrame, subset_keys: list, required_cols: list
    ) -> pd.DataFrame:
        """Drops rows missing critical fields and removes duplicate business keys."""
        df = df.copy()

        # Drop missing critical identifiers
        before_nulls = len(df)
        valid_req = [c for c in required_cols if c in df.columns]
        df = df.dropna(subset=valid_req)
        self._log("Drop Missing Required Fields", before_nulls, len(df), f"Checked: {valid_req}")

        # Deduplicate keeping the most complete/latest record
        before_dups = len(df)
        valid_keys = [c for c in subset_keys if c in df.columns]
        df = df.drop_duplicates(subset=valid_keys, keep="last")
        self._log("Deduplication", before_dups, len(df), f"Keys: {valid_keys}")

        return df

    def transform_and_enforce_schema(
        self,
        df: pd.DataFrame,
        column_mapping: dict,
        categorical_maps: dict = None,
        default_fills: dict = None,
    ) -> pd.DataFrame:
        """Renames columns, maps categorical values, imputes defaults, and enforces target dtypes."""
        df = df.copy()

        # 1. Rename source columns to target schema names
        df = df.rename(columns=column_mapping)

        # 2. Apply categorical value standardization
        if categorical_maps:
            for col, mapping in categorical_maps.items():
                if col in df.columns:
                    df[col] = df[col].str.lower().map(mapping).fillna("UNKNOWN")

        # 3. Impute default values for non-critical nulls
        if default_fills:
            for col, fill_val in default_fills.items():
                if col in df.columns:
                    df[col] = df[col].fillna(fill_val)

        # 4. Enforce exact target schema columns and data types
        output_df = pd.DataFrame(index=df.index)
        for target_col, dtype in self.target_schema.items():
            if target_col in df.columns:
                if dtype.startswith("int"):
                    output_df[target_col] = pd.to_numeric(df[target_col], errors="coerce").fillna(0).astype(dtype)
                elif dtype.startswith("float"):
                    output_df[target_col] = pd.to_numeric(df[target_col], errors="coerce").astype(dtype)
                elif dtype == "bool":
                    output_df[target_col] = df[target_col].astype(str).str.lower().isin(["true", "1", "yes", "y"])
                else:
                    output_df[target_col] = df[target_col].astype(dtype)
            else:
                output_df[target_col] = pd.NA

        return output_df.reset_index(drop=True)

    def run(
        self,
        input_csv: str,
        output_csv: str,
        audit_csv: str,
        config: dict,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Executes the end-to-end automated pipeline from CSV to CSV."""
        raw_df = pd.read_csv(input_csv, dtype=str)
        initial_count = len(raw_df)

        df = self.normalize_headers(raw_df)
        df = self.trim_and_standardize_nulls(df)
        df = self.clean_numeric_fields(df, config.get("numeric_cols", []))
        df = self.standardize_dates(df, config.get("date_cols", []))
        df = self.handle_duplicates_and_nulls(
            df,
            subset_keys=config.get("dedup_keys", []),
            required_cols=config.get("required_cols", []),
        )
        final_df = self.transform_and_enforce_schema(
            df,
            column_mapping=config.get("column_mapping", {}),
            categorical_maps=config.get("categorical_maps", {}),
            default_fills=config.get("default_fills", {}),
        )

        self._log("Pipeline Complete", initial_count, len(final_df), "Schema enforced and exported")
        audit_df = pd.DataFrame(self.audit_logs)

        final_df.to_csv(output_csv, index=False)
        audit_df.to_csv(audit_csv, index=False)

        return final_df, audit_df


# ==========================================
# Execution Example with Messy Sample Data
# ==========================================
if __name__ == "__main__":
    # 1. Create messy raw CSV
    raw_data = pd.DataFrame({
        "  Txn ID! ": ["TX-101", "TX-102", "TX-102", "TX-103", " ", "TX-104"],
        "Client Email": [" Alice@Mail.com ", "bob@mail.com", "bob@mail.com", "N/A", "eve@mail.com", "sam@mail.com"],
        "Gross Amt ($)": ["$1,250.50", "89.99 USD", "89.99 USD", "-45.00", "300", "null"],
        "Txn_Date": ["2026/11/01", "15-11-2026", "15-11-2026", "Nov 20, 2026", "2026-11-22", "invalid"],
        "Order Status": ["COMPLETED", "pending ", "COMPLETED", "Refunded", "Done", ""],
        "Is_VIP?": ["Yes", "no", "1", "0", "true", "nan"],
    })
    raw_data.to_csv("raw_input.csv", index=False)

    # 2. Define Target Schema & Transformation Config
    TARGET_SCHEMA = {
        "transaction_id": "string",
        "email": "string",
        "amount_usd": "float64",
        "transaction_date": "string",
        "status": "string",
        "is_vip": "bool",
    }

    PIPELINE_CONFIG = {
        "numeric_cols": ["gross_amt"],
        "date_cols": ["txn_date"],
        "required_cols": ["txn_id", "gross_amt"],
        "dedup_keys": ["txn_id"],
        "column_mapping": {
            "txn_id": "transaction_id",
            "client_email": "email",
            "gross_amt": "amount_usd",
            "txn_date": "transaction_date",
            "order_status": "status",
            "is_vip": "is_vip",
        },
        "categorical_maps": {
            "status": {
                "completed": "SETTLED",
                "done": "SETTLED",
                "pending": "PENDING",
                "refunded": "REFUNDED",
            }
        },
        "default_fills": {
            "email": "unknown@domain.com",
            "transaction_date": "1970-01-01",
        },
    }

    # 3. Run Pipeline
    pipeline = AutomatedDataPipeline(target_schema=TARGET_SCHEMA)
    cleaned_df, report_df = pipeline.run(
        input_csv="raw_input.csv",
        output_csv="transformed_output.csv",
        audit_csv="pipeline_audit_log.csv",
        config=PIPELINE_CONFIG,
    )

    print("=== TRANSFORMED DATA ===")
    print(cleaned_df.to_string(index=False))
    print("\n=== DATA TYPES ===")
    print(cleaned_df.dtypes)
    print("\n=== AUDIT LOG ===")
    print(report_df.to_string(index=False))
    