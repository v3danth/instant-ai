"""Dataset preparation: column edits, encodings, aggregation and validation."""

import pickle

import numpy as np
import pandas as pd
import pytest

from app.data_preparation_ulits.aggregate import aggregate_columns_by_date
from app.data_preparation_ulits.drop_columns import drop_columns
from app.data_preparation_ulits.label_encode_data import (
    apply_label_encoding,
    depricated_apply_label_encoding,
    label_encode_data,
    reverse_label_encoding,
)
from app.data_preparation_ulits.mapping_columns import mapping_columns
from app.data_preparation_ulits.one_hot_encode import (
    apply_one_hot_encoding,
    one_hot_encode_data,
    prepare_data_for_feature_ranking,
)
from app.data_preparation_ulits.preprocessing_engine import validate_df
from app.data_preparation_ulits.reverse_label_encode import reverse_label_encode_data
from tests.sample_data import CATEGORICAL, CONSTANT, DATE, sales_frame

REGIONS = ["North", "South", "East", "West"]


@pytest.fixture
def sales_csv(tmp_path):
    path = tmp_path / "data_raw.csv"
    sales_frame(rows=60).to_csv(path, index=False)
    return path


class TestDropColumns:
    def test_removes_columns_and_keeps_rest(self, sales_csv):
        drop_columns(str(sales_csv), [CONSTANT, "Region"])
        columns = pd.read_csv(sales_csv).columns
        assert CONSTANT not in columns and "Region" not in columns and "Revenue" in columns

    def test_keeps_every_row(self, sales_csv):
        drop_columns(str(sales_csv), [CONSTANT])
        assert len(pd.read_csv(sales_csv)) == 60

    def test_unknown_column_raises(self, sales_csv):
        with pytest.raises(KeyError):
            drop_columns(str(sales_csv), ["Nope"])


class TestMappingColumns:
    def test_renames_and_keeps_values(self, sales_csv):
        before = pd.read_csv(sales_csv)
        mapping_columns(str(sales_csv), {"Revenue": "Sales"})
        after = pd.read_csv(sales_csv)
        assert after["Sales"].tolist() == before["Revenue"].tolist()

    def test_renames_several_and_keeps_order(self, sales_csv):
        before = list(pd.read_csv(sales_csv).columns)
        mapping_columns(str(sales_csv), {"Revenue": "Sales", "Units": "Qty"})
        renamed = [{"Revenue": "Sales", "Units": "Qty"}.get(c, c) for c in before]
        assert list(pd.read_csv(sales_csv).columns) == renamed

    def test_unknown_column_changes_nothing(self, sales_csv):
        before = sales_csv.read_text()
        mapping_columns(str(sales_csv), {"Nope": "x"})
        assert sales_csv.read_text() == before


class TestAggregateByDate:
    def test_sums_numeric_columns_per_date(self):
        df = pd.DataFrame({"d": ["a", "a", "b"], "x": [1, 2, 3], "y": [1.5, 1.5, 0.0]})
        out = aggregate_columns_by_date(df, date_column="d")
        assert out.to_dict("list") == {"d": ["a", "b"], "x": [3, 3], "y": [3.0, 0.0]}

    def test_drops_text_columns(self):
        out = aggregate_columns_by_date(sales_frame(rows=10), date_column=DATE)
        assert not set(CATEGORICAL) & set(out.columns) and len(out) == 10

    def test_missing_date_column_raises(self):
        with pytest.raises(KeyError):
            aggregate_columns_by_date(pd.DataFrame({"x": [1]}))


@pytest.mark.parametrize("encode", [apply_label_encoding, depricated_apply_label_encoding])
class TestLabelEncoding:
    def test_text_becomes_codes(self, encode):
        encoded, mapping = encode(pd.DataFrame({"c": ["y", "x", "y"], "n": [1, 2, 3]}))
        assert encoded["c"].tolist() == [1, 0, 1]
        assert mapping == {"c": {"x": 0, "y": 1}}

    def test_numeric_columns_untouched(self, encode):
        encoded, mapping = encode(pd.DataFrame({"n": [1.5, 2.5]}))
        assert encoded["n"].tolist() == [1.5, 2.5] and mapping == {}

    def test_rejects_non_frame(self, encode):
        with pytest.raises(AttributeError):
            encode(None)


class TestReverseLabelEncoding:
    def test_round_trip(self):
        original = sales_frame(rows=20)
        encoded, mapping = apply_label_encoding(original.copy())
        assert reverse_label_encoding(encoded, mapping)[CATEGORICAL].equals(original[CATEGORICAL])

    def test_only_mapped_columns_change(self):
        df = pd.DataFrame({"c": [0, 1], "n": [5, 6]})
        out = reverse_label_encoding(df, {"c": {"a": 0, "b": 1}})
        assert out.to_dict("list") == {"c": ["a", "b"], "n": [5, 6]}

    def test_unknown_code_becomes_missing(self):
        out = reverse_label_encoding(pd.DataFrame({"c": [0, 7]}), {"c": {"a": 0}})
        assert out["c"].iloc[0] == "a" and pd.isna(out["c"].iloc[1])


class TestLabelEncodeFile:
    def test_writes_encoded_csv(self, sales_csv, tmp_path):
        out = tmp_path / "enc.csv"
        label_encode_data(str(sales_csv), str(out), "", "")
        assert pd.read_csv(out)["Region"].dtype.kind == "i"

    def test_keeps_shape(self, sales_csv, tmp_path):
        out = tmp_path / "enc.csv"
        label_encode_data(str(sales_csv), str(out), "", "")
        assert pd.read_csv(out).shape == pd.read_csv(sales_csv).shape

    def test_missing_input_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            label_encode_data(str(tmp_path / "nope.csv"), str(tmp_path / "o.csv"), "", "")


class TestReverseLabelEncodeFile:
    @pytest.fixture
    def encoded_files(self, tmp_path):
        pd.DataFrame({"c": [0, 1, 0]}).to_csv(tmp_path / "enc.csv", index=False)
        with open(tmp_path / "map.pkl", "wb") as f:
            pickle.dump({"c": {"x": 0, "y": 1}}, f)
        return tmp_path

    def test_writes_mapping_table(self, encoded_files):
        out = encoded_files / "mapping.csv"
        reverse_label_encode_data(
            str(encoded_files / "enc.csv"), str(encoded_files / "map.pkl"), str(out)
        )
        assert pd.read_csv(out).to_dict("list") == {"Original": ["x", "y"], "c": [0, 1]}

    def test_one_column_per_encoded_field(self, encoded_files):
        pd.DataFrame({"c": [0, 1], "d": [1, 0]}).to_csv(encoded_files / "enc.csv", index=False)
        with open(encoded_files / "map.pkl", "wb") as f:
            pickle.dump({"c": {"x": 0, "y": 1}, "d": {"p": 0, "q": 1}}, f)
        out = encoded_files / "mapping.csv"
        reverse_label_encode_data(
            str(encoded_files / "enc.csv"), str(encoded_files / "map.pkl"), str(out)
        )
        assert list(pd.read_csv(out).columns) == ["Original", "c", "d"]

    def test_missing_mapping_raises(self, encoded_files):
        with pytest.raises(FileNotFoundError):
            reverse_label_encode_data(
                str(encoded_files / "enc.csv"), str(encoded_files / "nope.pkl"), "o.csv"
            )


class TestApplyOneHotEncoding:
    def test_categoricals_become_indicators(self):
        encoded, encoder = apply_one_hot_encoding(sales_frame(rows=60))
        assert encoder is not None and not set(CATEGORICAL) & set(encoded.columns)
        assert (encoded[REGIONS].sum(axis=1) == 1).all()

    def test_daily_dates_are_left_alone(self):
        encoded, _ = apply_one_hot_encoding(sales_frame(rows=60))
        assert DATE in encoded.columns

    def test_numeric_only_frame_is_unchanged(self):
        df = pd.DataFrame({"a": [1, 2], "b": [3.0, 4.0]})
        encoded, encoder = apply_one_hot_encoding(df)
        assert encoder is None
        pd.testing.assert_frame_equal(encoded, df)

    def test_duplicate_category_names_are_made_unique(self):
        df = pd.DataFrame({"a": ["x", "y"], "b": ["x", "z"]})
        encoded, _ = apply_one_hot_encoding(df)
        assert len(set(encoded.columns)) == len(encoded.columns) == 4


class TestOneHotEncodeFile:
    def test_writes_encoded_csv_and_encoder(self, sales_csv, tmp_path):
        one_hot_encode_data(str(sales_csv), str(tmp_path / "enc.pkl"), str(tmp_path / "enc.csv"))
        assert set(REGIONS) <= set(pd.read_csv(tmp_path / "enc.csv").columns)
        with open(tmp_path / "enc.pkl", "rb") as f:
            assert "Region" in pickle.load(f).feature_names_in_

    def test_keeps_every_row(self, sales_csv, tmp_path):
        one_hot_encode_data(str(sales_csv), str(tmp_path / "enc.pkl"), str(tmp_path / "enc.csv"))
        assert len(pd.read_csv(tmp_path / "enc.csv")) == 60

    def test_missing_input_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            one_hot_encode_data(
                str(tmp_path / "nope.csv"), str(tmp_path / "e.pkl"), str(tmp_path / "e.csv")
            )


class TestPrepareForFeatureRanking:
    def test_result_is_fully_numeric(self):
        out = prepare_data_for_feature_ranking(sales_frame(rows=60), target_col="Revenue")
        assert all(np.issubdtype(t, np.number) for t in out.dtypes)
        assert "Revenue" in out.columns

    def test_dates_become_ordinals(self):
        out = prepare_data_for_feature_ranking(sales_frame(rows=60), target_col="Revenue")
        assert f"{DATE}_ordinal" in out.columns and DATE not in out.columns

    @pytest.mark.xfail(
        strict=True,
        reason="a text target is one-hot encoded like any other column, so the target "
        "silently disappears instead of raising",
    )
    def test_text_target_is_rejected(self):
        with pytest.raises(ValueError):
            prepare_data_for_feature_ranking(
                pd.DataFrame({"t": ["1", "2", "x"], "c": ["a", "b", "a"]}), "t"
            )


class TestValidateDf:
    def test_clean_frame_reports_only_constant_column(self):
        assert validate_df(sales_frame(rows=60)) == {"Constant Columns": [CONSTANT]}

    def test_reports_missing_values_duplicates_and_mixed_types(self):
        df = pd.DataFrame({"a": [1, None, 1, 1], "b": ["x", 2, "x", "x"]}, dtype=object)
        report = validate_df(df)
        assert report["Missing Values"] == {"a": 1}
        assert report["Duplicate Rows"]["Count"] == 2
        assert 'Mixed Types in Column "b"' in report

    def test_rejects_non_frame(self):
        with pytest.raises(AttributeError):
            validate_df(None)
