# -*- coding: utf-8 -*-
"""
Created on Wed Aug 16 13:31:41 2023
https://medium.com/@keruchen/train-a-xlm-roberta-model-for-text-classification-on-pytorch-4ccf0b30f762
@author: chris
"""


from __future__ import annotations

import csv
import io
import math
import os
import random

from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

try:
    import torch
    from torch import Tensor
    from torch.utils.data import Dataset, DataLoader, get_worker_info
    from torch.utils.data._utils.collate import default_collate
    _HAS_TORCH = True
except ImportError:  # pragma: no cover - pure-Python environments without torch
    torch = None  # type: ignore[assignment]
    Tensor = Any  # type: ignore[misc,assignment]
    DataLoader = Any  # type: ignore[misc,assignment]
    get_worker_info = lambda: None  # type: ignore[assignment]
    default_collate = None  # type: ignore[assignment]
    _HAS_TORCH = False

    class Dataset:  # type: ignore[no-redef]
        """Minimal fallback Dataset base class when PyTorch is not installed."""
        pass

try:
    from sklearn.model_selection import train_test_split
except ImportError:  # pragma: no cover - optional dependency
    train_test_split = None  # type: ignore[assignment]

try:
    from transformers import CanineTokenizer
except ImportError:  # pragma: no cover - optional dependency
    CanineTokenizer = Any  # type: ignore[misc,assignment]

try:
    import pandas as pd
except ImportError:  # pragma: no cover - optional dependency
    pd = None  # type: ignore[assignment]

sns = None
plt = None

from .target_cleaning import clean_target_value, get_gold_num_codes_from_values
from .input_profiles import (
    DEFAULT_MAX_INPUT_LEN,
    InputProfile,
    PST2_V2_PROFILE,
    build_model_input,
    get_input_profile,
    is_missing_raw_value,
    normalize_language_tag,
)
from .no_signal import STATUS_NO_SIGNAL, STATUS_USABLE

# Custom modules
try:
    from .datasets import DATASETS
except ImportError:  # pragma: no cover - optional pandas dependency in datasets.py
    DATASETS = None  # type: ignore[assignment]
from .model_assets import load_tokenizer, update_tokenizer
from .attacker import (
    AttackerClass,
    assert_no_stacked_augmentation,
    is_controlled_augmenter_active,
)
from .augmentation import (
    AugmentationRecord,
    ControlledAugmenter,
    OP_VERIFIED_COMBINATION,
)
from .negative_pool import NegativePoolRecord, origin_implies_synthetic
from .provenance import (
    ProvenanceError,
    validate_no_occpast_occupational_path,
    validate_repo_data_path,
)
from .pst2_lookup import (
    CANONICAL_PST2_CODE_WIDTH,
    CANONICAL_PST2_SLOT_CAPACITY,
    HARD_MAX_PREDICTED_CODES,
    LookupValidationError,
    PST2Lookup,
    canonicalize_pst2_code,
    strip_pst2_prefix,
    validate_slot_capacity,
)
from .target_prep import (
    DISPOSITION_EMPTY,
    DISPOSITION_OVERFLOW,
    DISPOSITION_QUARANTINED,
    DISPOSITION_VALID,
    PreparedDatasetResult,
    PreparedTargetRecord,
    prepare_targets,
    scatter_sparse_flat_targets,
)
from .formatter import (
    BOS_IDX,
    EOS_IDX,
    PAD_IDX,
    BlockyFormatter,
)
from .formatter.general_purpose import construct_pst2_v2_formatter
try:
    from .formatter import BlockyHISCOFormatter, BlockyOCC1950Formatter
except ImportError:  # pragma: no cover - optional pandas dependency in legacy formatters
    BlockyHISCOFormatter = Any  # type: ignore[misc,assignment]
    BlockyOCC1950Formatter = Any  # type: ignore[misc,assignment]


def _debug_dataloader_value(value: object, limit: int = 160) -> str:
    text = repr(value)
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 3)] + "..."


def _debug_dataloader_schema(batch: list, *, prefix: str) -> None:
    if not batch:
        print(f"{prefix} empty_batch=True")
        return
    first = batch[0]
    if isinstance(first, dict):
        keys = sorted(first.keys())
        print(f"{prefix} keys={keys}")
        for key in keys:
            values = [sample.get(key) for sample in batch]
            types = {type(val).__name__ for val in values}
            if all(torch.is_tensor(val) for val in values if val is not None):
                shapes = [tuple(val.shape) for val in values if torch.is_tensor(val)]
                dtypes = {str(val.dtype) for val in values if torch.is_tensor(val)}
                print(f"{prefix} key={key} tensor dtypes={sorted(dtypes)} shapes={shapes}")
            else:
                print(f"{prefix} key={key} types={sorted(types)}")
    else:
        types = {type(item).__name__ for item in batch}
        print(f"{prefix} types={sorted(types)}")


def _debug_dataloader_mixed_types(batch: list, *, prefix: str) -> None:
    if not batch or not isinstance(batch[0], dict):
        return
    record_indices = [sample.get("record_idx") for sample in batch]
    for key in sorted(batch[0].keys()):
        values = [sample.get(key) for sample in batch]
        types = {type(val).__name__ for val in values}
        if len(types) <= 1:
            continue
        print(f"{prefix} key={key} mixed_types={sorted(types)}")
        first_type = type(values[0]).__name__
        for idx, value in enumerate(values):
            if type(value).__name__ != first_type:
                record_idx = record_indices[idx]
                print(
                    f"{prefix} key={key} record_idx={record_idx} "
                    f"type={type(value).__name__} value={_debug_dataloader_value(value)}"
                )


def debug_collate(batch: list) -> object:
    worker_info = get_worker_info()
    worker_id = worker_info.id if worker_info else "main"
    prefix = f"DEBUG_DATALOADER worker={worker_id}"
    if not getattr(debug_collate, "_logged_first", False):
        _debug_dataloader_schema(batch, prefix=f"{prefix} BATCH_SCHEMA")
        debug_collate._logged_first = True
    try:
        return default_collate(batch)
    except Exception as exc:  # noqa: BLE001 - re-raise after logging diagnostics
        print(f"{prefix} COLLATE_ERROR type={type(exc).__name__} msg={exc}")
        _debug_dataloader_schema(batch, prefix=f"{prefix} BATCH_SCHEMA_ERROR")
        _debug_dataloader_mixed_types(batch, prefix=f"{prefix} MIXED_TYPE")
        raise


def _read_data_file(
    fpath: str | Path,
    usecols: list[str] = None,
    dtype: dict = None,
    converters: dict = None,
    **kwargs
) -> pd.DataFrame:
    """
    Read a data file, automatically detecting format (CSV or Parquet).
    
    This function provides a unified interface for reading both CSV and Parquet files,
    with Parquet providing significantly faster loading times.
    
    Args:
        fpath: Path to the data file (CSV or Parquet)
        usecols: List of columns to read (for CSV and Parquet)
        dtype: Dictionary of column dtypes (for CSV)
        converters: Dictionary of converter functions (for CSV)
        **kwargs: Additional arguments passed to the reader
        
    Returns:
        DataFrame with the loaded data
    """
    fpath = Path(fpath)
    
    if fpath.suffix == '.parquet':
        # Read Parquet file - much faster than CSV
        return pd.read_parquet(
            fpath,
            columns=usecols,
            engine='pyarrow',
            **kwargs
        )
    else:
        # Fall back to CSV reading
        read_kwargs = {}
        if usecols is not None:
            read_kwargs['usecols'] = usecols
        if dtype is not None:
            read_kwargs['dtype'] = dtype
        if converters is not None:
            read_kwargs['converters'] = converters
        read_kwargs.update(kwargs)
        
        return pd.read_csv(fpath, **read_kwargs)


# Returns training data path
def train_path(model_domain): # FIXME move to datasets.py and avoid hardcoded paths
    if "pst" in str(model_domain).lower():
        raise ProvenanceError(
            f"Legacy OCCPAST '../Data/Training_data' path is prohibited for PST2 domain {model_domain!r}; "
            "load PST2 data strictly from /home/alexis/pst2-training-pipeline."
        )
    if model_domain == "DK_CENSUS":
        fname = "../Data/Training_data/DK_census_train.csv"
    elif model_domain == "EN_MARR_CERT":
        fname = "../Data/Training_data/EN_marr_cert_train.csv"
    elif model_domain == "HSN_DATABASE":
        fname = "../Data/Training_data/HSN_database_train.csv"
    elif model_domain == "Multilingual":
        fname = "../Data/Training_data"
    elif model_domain == "Multilingual_CANINE":
        fname = "../Data/Training_data"
    else:
        raise NotImplementedError("This is not implemented yet")

    return fname

def val_path(model_domain): # FIXME move to datasets.py and avoid hardcoded paths
    if "pst" in str(model_domain).lower():
        raise ProvenanceError(
            f"Legacy OCCPAST '../Data/Validation_data' path is prohibited for PST2 domain {model_domain!r}; "
            "load PST2 validation holdouts strictly from /home/alexis/pst2-training-pipeline."
        )
    if model_domain == "DK_CENSUS":
        fname = "../Data/Validation_data/DK_census_val.csv"
    elif model_domain == "EN_MARR_CERT":
        fname = "../Data/Validation_data/EN_marr_cert_val.csv"
    elif model_domain == "HSN_DATABASE":
        fname = "../Data/Validation_data/HSN_database_val.csv"
    elif model_domain == "Multilingual":
        fname = "../Data/Validation_data"
    elif model_domain == "Multilingual_CANINE":
        fname = "../Data/Validation_data"
    else:
        raise NotImplementedError("This is not implemented yet")

    return fname

#check_csv_column_consistency
def check_csv_column_consistency(folder_path):
    # Get a list of CSV files in the specified folder
    csv_files = [file for file in os.listdir(folder_path) if file.endswith(".csv")]

    if not csv_files:
        print("No CSV files found in the specified folder.")
        return

    # Read the first CSV file to get its column names
    first_file_path = os.path.join(folder_path, csv_files[0])
    first_df = pd.read_csv(first_file_path)
    first_columns = set(first_df.columns)

    # Initialize a variable to track whether all files have consistent columns
    consistent_columns = True

    # Check the columns of the remaining CSV files
    for file in csv_files[1:]:
        file_path = os.path.join(folder_path, file)
        df = pd.read_csv(file_path, nrows=10)
        if set(df.columns) != first_columns:
            consistent_columns = False
            print(f"Columns in '{file}' are not consistent with the first file.")

    return consistent_columns


def read_data(model_domain, data_type = "Train", toyload = False, verbose = True):
    if model_domain == "Multilingual" or model_domain == "Multilingual_CANINE":

        # Find correct path
        if data_type == "Train":
            fname = train_path(model_domain)
        elif data_type == "Validation":
            fname = val_path(model_domain)
        else:
            raise NotImplementedError("data_type not implemented yet")

        fnames = os.listdir(fname)

        # Check that all csv's have the same columns
        consistent_data = check_csv_column_consistency(fname)
        if not consistent_data:
            raise NotImplementedError("Problem in training data consistency. See above")

        # Initialize an empty dataframe to store the data
        combined_df = pd.DataFrame()
        # Loop through the file list and read each CSV file into the combined dataframe
        for file in fnames:
            if file.endswith(".csv"):  # Make sure the file is a CSV file
                file_path = os.path.join(fname, file)  # Replace with the actual path to your folder

                if toyload:
                    df = pd.read_csv(file_path, nrows = 100)
                else:
                    df = pd.read_csv(file_path)

                n_df = df.shape[0]

                combined_df = pd.concat([combined_df, df])
                if verbose:
                    print(f"\nRead {file} (N = {n_df})")

        df = combined_df

    else:
        # Find correct path
        if data_type == "Train":
            fname = train_path(model_domain)
        elif data_type == "Validation":
            fname = val_path(model_domain)
        else:
            raise NotImplementedError("data_type not implemented yet")

        if toyload:
            df = pd.read_csv(fname, nrows = 100)
        else:
            df = pd.read_csv(fname)

    # Handle na strings
    df['occ1'] = df['occ1'].apply(lambda val: " " if pd.isna(val) else val)

    # Key
    key = DATASETS['keys']() # Load key and convert to dictionary
    key = key[1:]
    key = zip(key.code, key.hisco)
    key = list(key)
    key = dict(key)

    return df, key

def resample(
    df,
    downsample_top1 = True,
    upsample_below = 0,
    verbose = False
):
    # Downsapmling "no occupation"
    # Find the largest category
    category_counts = df['code1'].value_counts()

    if verbose:
        import seaborn as _sns  # pylint: disable=C0415
        import matplotlib.pyplot as _plt  # pylint: disable=C0415
        # Make plot
        _sns.distplot(category_counts.tolist()) # FIXME sns.distplot is deprecated
        _plt.xlabel('Labels count (log scale)')
        _plt.xscale('log')
        _plt.show()

    if downsample_top1:
        # Downsample
        largest_category = category_counts.index[0]
        second_largest_size = category_counts.tolist()[1]

        # Split df into df with the largest category and df with other categories
        df_largest = df[df.code1 == largest_category]
        df_other = df[df.code1 != largest_category]

        # Downsample to size of next largest cat if it is the largest
        df_largest = df_largest.sample(second_largest_size, random_state=20)

        # Merge 'df_noocc' and 'df_occ' into 'df' and shuffle data
        df = pd.concat([df_largest, df_other], ignore_index=True)
        df = df.sample(frac=1, random_state=20)  # Shuffle the rows

        # Print new counts
        if verbose:
            category_counts = df['code1'].value_counts()
            print(category_counts)

    if upsample_below > 0:
        # Upsampling the remaining data
        # Labels with less than 'upsample_below' have an 'upsample_below' observations
        # added to the data

        # Initialize an empty DataFrame to store upsampled samples
        upsampled_df = pd.DataFrame()

        # Loop through unique classes (excluding the 'no occupation' class)
        for class_label in df['code1'].unique():
            class_samples = df[df['code1'] == class_label]
            if class_samples.shape[0]==0:
                continue
            if class_samples.shape[0]<upsample_below:
                if verbose:
                    print(f"Upsampling: {class_samples.shape[0]} --> {upsample_below+class_samples.shape[0]}")
                oversampled_samples = class_samples.sample(upsample_below, replace=True, random_state=20)
                upsampled_df = pd.concat([upsampled_df, oversampled_samples], ignore_index=True)

        # Combine upsampled data with 'no occupation' downsampled data
        df = pd.concat([df, upsampled_df], ignore_index=True)
        df = df.sample(frac=1, random_state=20)  # Shuffle the rows again

        if verbose:
            # Print new counts after upsampling
            category_counts = df['code1'].value_counts()
            print(category_counts)

            import seaborn as _sns  # pylint: disable=C0415
            import matplotlib.pyplot as _plt  # pylint: disable=C0415
            # Make plot
            _sns.distplot(category_counts.tolist())
            _plt.xlabel('Labels count (log scale)')
            _plt.xscale('log')
            _plt.show()

    return df


def subset_to_smaller(df, sample_size):
    ''' Downsample
    '''
    if 10 ** sample_size < df.shape[0]:
        random.seed(20)
        df = df.sample(10**sample_size, random_state=20)

    return df


def labels_to_bin(df: pd.DataFrame, max_value: int):
    ''' Returns binary array
    '''
    df_codes = df[["code1", "code2", "code3", "code4", "code5"]]

    if len(df) == 1: # Handle single row efficiently
        # Directly work with the single row's values
        row_values = df_codes.iloc[0].values
        labels = np.zeros(max_value, dtype=int)
        for value in row_values:
            if not np.isnan(value):
                labels[int(value)] = 1

        # 'No occupation' correction for single row
        if labels[2] == 1 or labels[1] == 1 or labels[0] == 1:
            if np.any(labels[3:] > 0):
                labels[0] = 0
    else:
        # Binarize
        labels_list = df_codes.values.tolist()
        # == Build outcome matrix ==
        # Construct the NxK matrix
        N = len(labels_list)
        K = int(max_value)
        labels = np.zeros((N, K), dtype=int)

        for i, row in enumerate(labels_list):
            for value in row:
                if not np.isnan(value):
                    labels[i, int(value)] = 1

        # The columns 0-2 contains all those labelled as having 'no occupation'.
        # But since any individuals is encoded with up 5 occupations, and any one o
        # these can be 'no occupation' it occurs erroneously with high frequency.
        # Fix: Check if any other occupation is positve.
        # Iterate through each row of the array
        for row in labels:
            # Check if the value in the first column is '1'
            if row[2] == 1 | row[1] == 1 | row[0] == 1:
                # Check if there are any positive values in the remaining row (excluding the first column)
                if np.any(row[3:]>0):
                    # Set the first column to '0' if positive values are found
                    row[0] = 0

    labels = labels.astype(float)

    return labels


def reference_loss(df):
    if len(df) >= 10000:
        # Downsample to 10000 observations
        df = df.sample(n=10000, random_state=20)

    # Step 1: Calculate the probabilities for each class (frequency of occurrence)
    labels = labels_to_bin(df, max(df.code1)+1)
    probs = np.mean(labels, axis=0)

    # Step 2: Calculate the binary cross entropy for each class with epsilon to avoid divide by zero and log of zero
    epsilon = 1e-9
    probs = np.clip(probs, epsilon, 1 - epsilon)  # Clip probabilities to be in range [epsilon, 1-epsilon]

    # BCE formula: -y * log(p) - (1-y) * log(1-p)
    bce_per_class = -(labels * np.log(probs) + (1 - labels) * np.log(1 - probs))

    # Step 3: Sum up the binary cross entropy values for all classes
    reference_bce = np.mean(bce_per_class)

    return reference_bce


def read_sample_subset_data(
    model_domain,
    downsample_top1 = True,
    upsample_below = 1000,
    sample_size = 4,
    verbose = False,
    toyload = False
):
    df, key = read_data(model_domain = model_domain, toyload = toyload)
    df = resample(df, downsample_top1=downsample_top1, upsample_below=upsample_below, verbose=verbose)
    df = subset_to_smaller(df, sample_size=sample_size)

    return df, key


def train_test_val(df, verbose = False, max_testval = 10**5, testval_fraction = 0.05, test_size = 0.5):
    # Note: More test and validation data exists in sepperate files
    # Test/val size limited to 'max_testval' observations
    if df.shape[0]*testval_fraction > max_testval:
        testval_fraction = max_testval / df.shape[0]

    df_train, df_test = train_test_split(df, test_size=testval_fraction, random_state=20)

    if test_size == 0:
        return df_train, df_test # If test_size is zero, then that means data should only be split in train/test

    df_val, df_test = train_test_split(df_test, test_size=test_size, random_state=20)
    if verbose:
        print(f"Train {df_train.shape[0]} / Val {df_val.shape[0]} / Test {df_test.shape[0]}")

    return df_train, df_val, df_test

# Concat_string
# Makes one string with language and then occupational description
def concat_string(occ1, lang):
    occ1 = str(occ1).strip("'[]'") # pylint: disable=E1310
    # Implement random change to lang 'unknown' here:
    cat_sequence = "<s>" + lang + "</s></s>" + occ1 + "</s>"

    return(cat_sequence)


def concat_string_canine(occ1, lang):
    occ1 = str(occ1).strip("'[]'") # pylint: disable=E1310
    # Implement random change to lang 'unknown' here:
    cat_sequence = lang + "[SEP]" + occ1

    return(cat_sequence)


class OCCDataset(Dataset):
    transform_label: Callable
    # Constructor Function
    def __init__(
        self,
        df_path: str,
        n_obs: int,
        tokenizer,
        attacker,
        max_len,
        n_classes,
        index_file_path,
        formatter: BlockyHISCOFormatter | None = None,
        alt_prob = 0,
        unk_lang_prob = 0.25, # Probability of changing lang to 'unknown'
        model_domain = ""
    ):
        self.df_path = df_path
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.attacker = attacker
        self.alt_prob = alt_prob # Probability of text alteration in Attacker()
        self.unk_lang_prob = unk_lang_prob
        self.model_domain = model_domain
        self.n_obs = n_obs
        self.n_classes = n_classes
        self.formatter = formatter
        self.colnames = pd.read_csv(df_path, nrows=10).columns.tolist()

        self.setup_target_formatter()

        # Make sure dir exists
        if not os.path.exists(os.path.dirname(df_path)):
            os.makedirs(os.path.dirname(df_path))

        # Load and store index file in memory
        with open(index_file_path, 'r', encoding='utf-8') as index_file:
            self.index_data = index_file.readlines()

    def setup_target_formatter(self):
        if self.formatter is None:
            self.transform_label = partial(labels_to_bin, max_value=self.n_classes)
        else:
            self.transform_label = self.formatter.transform_label

    def __len__(self):
        return self.n_obs

    def __getitem__(self, item):
        # Get the byte offset from the stored index data
        byte_offset_line = self.index_data[item].strip()

        if not byte_offset_line:
            raise ValueError(f"Empty line encountered in index file at item {item}")

        byte_offset = int(byte_offset_line)

        # Use the byte offset to read the specific row from the data file
        with open(self.df_path, 'rb') as f:
            f.seek(byte_offset)
            row = f.readline()
            df = pd.read_csv(io.StringIO(row.decode('utf-8')), names=self.colnames)

        occ1 = str(df.occ1.tolist()[0])
        target = self.transform_label(df)
        lang = str(df.lang.tolist()[0])

        # Implement Attack() here
        occ1 = self.attacker.attack(
            occ1,
            alt_prob = self.alt_prob
            )

        # Change lanuage to 'unknown' = "unk" in some cases
        # Warning("CANINEOccupationClassifier: pair of sequences: [CLS] A [SEP] B [SEP]")
        if(random.random() < self.unk_lang_prob):
            lang = "unk"

        occ1 = str(occ1).strip("'[]'") # pylint: disable=E1310

        # Implement random change to lang 'unknown' here:
        if self.model_domain == "Multilingual_CANINE":
            cat_sequence = concat_string_canine(occ1, lang)
        else:
            cat_sequence = concat_string(occ1, lang)

        # Encoded format to be returned
        encoding = self.tokenizer.encode_plus(
            cat_sequence,
            add_special_tokens=True,
            padding = 'max_length',
            max_length = self.max_len,
            return_token_type_ids=False,
            return_attention_mask=True,
            return_tensors='pt',
            truncation = True
        )

        if encoding['input_ids'].shape[1] != self.max_len:
            # breakpoint()
            print(cat_sequence+" had shape: "+str(encoding['input_ids'].shape))
            print("This might cause an error")

        return {
            'occ1': cat_sequence,
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'targets': torch.tensor(target, dtype=torch.long),
        }


class OccDatasetV2(Dataset):
    map_type_target_cols_default = {
        'hisco': ['code1', 'code2', 'code3', 'code4', 'code5'],
        'occ1950': ['OCC1950_1', 'OCC1950_2'],
    }

    def __init__(
            self,
            fname_data: str,
            fname_index: str,
            formatter: BlockyHISCOFormatter | BlockyOCC1950Formatter | BlockyFormatter,
            tokenizer: CanineTokenizer,
            max_input_len: int,
            training: bool = True,
            alt_prob: float = 0.3,
            n_trans: int = 3,
            unk_lang_prob: float = 0.25,
            data: pd.DataFrame | None = None,
            word_freq_table: pd.DataFrame | None = None,
            input_profile: str | InputProfile | None = None,
            enable_word_insertion: bool = True,
            controlled_augmenter: ControlledAugmenter | None = None,
    ):
        self.fname_data = fname_data
        self.formatter = formatter
        self.tokenizer = tokenizer
        self.max_input_len = max_input_len
        self.input_profile = get_input_profile(input_profile) if input_profile is not None else None

        self.training = training
        self.unk_lang_prob = unk_lang_prob
        self.controlled_augmenter = controlled_augmenter
        legacy_enabled = bool(self.training and controlled_augmenter is None)
        attacker_df = data if (legacy_enabled and enable_word_insertion) else None
        attacker_wft = word_freq_table if (legacy_enabled and enable_word_insertion) else None
        self.attacker = AttackerClass(
            alt_prob=alt_prob if legacy_enabled else 0.0,
            n_trans=n_trans,
            df=attacker_df,
            word_freq_table=attacker_wft,
            enabled=legacy_enabled,
        )
        assert_no_stacked_augmentation(self.attacker, self.controlled_augmenter)

        self.colnames: pd.Index = pd.read_csv(fname_data, nrows=1).columns
        self.map_item_byte_index = self._setup_mapping(fname_index)
        # FIXME current impl can mistakenly read an 'occ1' value as an int
        # TODO have `self._get_record` pass in coltypes
        # Example value for 'occ1': 42
        # This is then read as an int; since we read 1 row at a time, we
        # may wrongly infer type in such cases

    def _setup_mapping(self, fname_index: str) -> dict[int, int]:
        # TODO ask Vedel about structure. Is shuffling implemented?
        # Cannot seem to grab expected elements

        with open(fname_index, 'r', encoding='utf-8') as file:
            byte_offsets = file.readlines()

        return {idx: int(offset) for idx, offset in enumerate(byte_offsets)}

    def _get_record(self, item: int) -> pd.Series:
        with open(self.fname_data, 'rb') as file:
            file.seek(self.map_item_byte_index[item])
            row = file.readline()
            data = pd.read_csv(
                io.StringIO(row.decode('utf-8')),
                names=self.colnames,
                dtype={'occ1': str}, # TODO define full dtype-mapping in self.__init__
                )

        return data.iloc[0]

    def _augment_occ_descr_lang(self, occ_descr: str, lang: str) -> tuple[str, str]:
        if not self.training:
            return occ_descr, lang

        occ_descr = self.attacker.attack(occ_descr)
        if self.input_profile is None or self.input_profile.strip_training_edge_chars:
            occ_descr = occ_descr.strip("'[]'")
        # TODO should probably happen before we augment
        # FIXME do we still need this?

        if random.random() < self.unk_lang_prob:
            lang = 'unk'

        return occ_descr, lang

    def _prepare_input(self, occ_descr: str, lang: str) -> str:
        occ_descr, lang = self._augment_occ_descr_lang(occ_descr, lang)

        if self.input_profile is not None and self.input_profile.name == PST2_V2_PROFILE:
            prepared = build_model_input(
                occ_descr,
                lang,
                profile=self.input_profile,
                max_input_len=self.max_input_len,
            )
            return prepared.model_input

        return '[SEP]'.join((lang, occ_descr)) # TODO '[SEP]' should be a (global) const

    def __len__(self) -> int:
        return len(self.map_item_byte_index)

    def __getitem__(self, item: int) -> dict[str, str | Tensor]:
        record = self._get_record(item)

        occ_descr: str = record.occ1
        lang: str = record.lang
        target = self.formatter.transform_label(record)

        # Augment occupational description and language and
        # return '<LANG>[SEP]<OCCUPATIONAL DESCRIPTION>'
        input_seq = self._prepare_input(occ_descr, lang)

        # Encode input sequence
        encoded_input_seq = self.tokenizer.encode_plus(
            input_seq,
            add_special_tokens=True,
            padding='max_length',
            max_length=self.max_input_len,
            return_token_type_ids=False,
            return_attention_mask=True,
            return_tensors='pt',
            truncation = True
        )

        batch_data = {
            'occ1': input_seq, # Legacy name of 'input_seq'
            'input_seq': input_seq,
            'input_ids': encoded_input_seq['input_ids'].flatten(),
            'attention_mask': encoded_input_seq['attention_mask'].flatten(),
            'targets': torch.tensor(target, dtype=torch.long),
        }

        return batch_data


class OccDatasetV2InMem(OccDatasetV2):
    def __init__(
            self,
            fname_data: str,
            fname_index: str,
            formatter: BlockyHISCOFormatter | BlockyOCC1950Formatter,
            tokenizer: CanineTokenizer,
            max_input_len: int,
            training: bool = True,
            alt_prob: float = 0.3,
            n_trans: int = 3,
            unk_lang_prob: float = 0.25,
            target_cols: str | list[str] = 'hisco',
    ):
        if isinstance(target_cols, str):
            target_cols = self.map_type_target_cols_default[target_cols]

        self.frame = _read_data_file(
            fname_data,
            usecols=['occ1', 'lang', *target_cols],
            dtype={'lang': str, **{x: str for x in target_cols}},
            converters={'occ1': lambda x: x},
        )

        super().__init__(
            fname_data=fname_data,
            fname_index=fname_index,
            formatter=formatter,
            tokenizer=tokenizer,
            max_input_len=max_input_len,
            training=training,
            alt_prob=alt_prob,
            n_trans=n_trans,
            unk_lang_prob=unk_lang_prob,
            data=self.frame[['occ1']],
        )

    def _setup_mapping(self, fname_index: str) -> dict[int, int]:
        ''' We avoid using any mapping when loading dataset into memory,
        hence overwrite with ghost method
        '''
        return {}

    def _get_record(self, item: int) -> pd.Series:
        return self.frame.iloc[item]

    def __len__(self) -> int:
        return len(self.frame)


class OccDatasetV2InMemMultipleFiles(OccDatasetV2):
    def __init__(
            self,
            fnames_data: list[str],
            formatter: BlockyHISCOFormatter | BlockyOCC1950Formatter,
            tokenizer: CanineTokenizer,
            max_input_len: int,
            training: bool = True,
            alt_prob: float = 0.3,
            n_trans: int = 3,
            unk_lang_prob: float = 0.25,
            target_cols: str | list[str] = 'hisco',
    ):
        if isinstance(target_cols, str):
            target_cols = self.map_type_target_cols_default[target_cols]

        frames = [
            _read_data_file(
                f,
                usecols=['occ1', 'lang', *target_cols],
                dtype={'lang': str, **{x: str for x in target_cols}},
                converters={'occ1': lambda x: x},  # ensure to do not read the str 'nan' as NaN
                keep_default_na=False,
                na_values=['', 'nan', 'NaN', 'NAN', 'none', 'None', 'null', 'NULL'],
            ) for f in fnames_data
        ]
        self.frame = pd.concat(frames)
        for col in target_cols:
            if col in self.frame.columns:
                self.frame[col] = self.frame[col].replace(
                    {'nan': None, 'NaN': None, 'NAN': None, 'none': None, 'None': None, 'null': None, 'NULL': None}
                )

        super().__init__(
            fname_data=fnames_data[0], # we define self.colnames in parent class by reading 1 row
            fname_index='',
            formatter=formatter,
            tokenizer=tokenizer,
            max_input_len=max_input_len,
            training=training,
            alt_prob=alt_prob,
            n_trans=n_trans,
            unk_lang_prob=unk_lang_prob,
            data=self.frame[['occ1']],
        )

    def _setup_mapping(self, fname_index: str) -> dict[int, int]:
        ''' We avoid using any mapping when loading dataset into memory,
        hence overwrite with ghost method
        '''
        return {}

    def _get_record(self, item: int) -> pd.Series:
        return self.frame.iloc[item]

    def __len__(self) -> int:
        return len(self.frame)


class OccDatasetMixerInMemMultipleFiles(OccDatasetV2):
    def __init__(
            self,
            fnames_data: list[str],
            formatter: BlockyHISCOFormatter | BlockyOCC1950Formatter | BlockyFormatter,
            tokenizer: CanineTokenizer,
            max_input_len: int,
            num_classes_flat: int,
            training: bool = True,
            alt_prob: float = 0.3,
            n_trans: int = 3,
            unk_lang_prob: float = 0.25,
            target_cols: str | list[str] = 'hisco',
            map_code_label: dict[str, int] | None = None,
            word_freq_table: pd.DataFrame | None = None,
            include_descriptions: bool = False,
            description_prob: float = 0.5,
            description_template: str = "{occ} [DESC: {desc}]",
            descriptions: dict = None,
            descriptions_file: str = None,
            descriptions_code_col: str = None,
            descriptions_text_col: str = None,
            descriptions_lang_col: str = None,
            input_profile: str | InputProfile | None = None,
            enable_word_insertion: bool = True,
            controlled_augmenter: ControlledAugmenter | None = None,
            allowed_data_root: str | Path | None = None,
            allowlist_manifest: str | Path | Mapping[str, Any] | None = None,
    ):
        """
        Dataset class for training with multiple input files.

        Parameters
        ----------
        include_descriptions : bool, default=False
            If True, randomly includes the code description in the input during
            training. This can help the model learn contextual associations between
            occupational descriptions and their standardized codes.
        description_prob : float, default=0.5
            Probability of including the description in the input when
            `include_descriptions=True`. Only applies during training.
        description_template : str, default="{occ} [DESC: {desc}]"
            Template for formatting the input when descriptions are included.
            Use {occ} for the occupational description and {desc} for the
            code description.
        descriptions : dict, optional
            Pre-loaded dictionary mapping codes to descriptions. If provided,
            this takes precedence over descriptions_file. Can be either:
            - Simple dict: {code: description}
            - Multilingual dict: {code: {lang: description}}
        descriptions_file : str, optional
            Path to a CSV file containing code-to-description mappings.
            Must specify descriptions_code_col and descriptions_text_col.
        descriptions_code_col : str, optional
            Column name in descriptions_file containing the codes.
        descriptions_text_col : str, optional
            Column name in descriptions_file containing the descriptions.
        descriptions_lang_col : str, optional
            Column name in descriptions_file containing the language codes.
            If provided, descriptions will be loaded as {code: {lang: description}}
            and the appropriate language will be used based on each record's lang.
        """
        if isinstance(target_cols, str):
            target_cols = self.map_type_target_cols_default[target_cols]

        validate_slot_capacity(len(target_cols))
        resolved_profile = get_input_profile(input_profile) if input_profile is not None else None
        is_pst2_target = (
            (resolved_profile is not None and resolved_profile.name == PST2_V2_PROFILE)
            or any("pst2" in str(c).lower() for c in target_cols)
        )
        if is_pst2_target or allowed_data_root is not None:
            for fname in fnames_data:
                validate_no_occpast_occupational_path(fname, role="dataset_csv")
                if allowed_data_root is not None:
                    validate_repo_data_path(
                        fname,
                        allowed_data_root=allowed_data_root,
                        role="dataset_csv",
                        allowlist_manifest=allowlist_manifest,
                    )
            if descriptions_file is not None:
                validate_no_occpast_occupational_path(descriptions_file, role="descriptions_file")
                if allowed_data_root is not None:
                    validate_repo_data_path(
                        descriptions_file,
                        allowed_data_root=allowed_data_root,
                        role="descriptions_file",
                        allowlist_manifest=allowlist_manifest,
                    )
        read_extra_kwargs = (
            {"keep_default_na": False}
            if resolved_profile is not None and resolved_profile.name == PST2_V2_PROFILE
            else {}
        )
        frames = [
            _read_data_file(
                f,
                usecols=['occ1', 'lang', *target_cols],
                dtype={'lang': str, **{x: str for x in target_cols}},
                converters={'occ1': lambda x: x}, # ensure to do not read the str 'nan' as NaN
                **read_extra_kwargs,
            ) for f in fnames_data
        ]
        self.frame = pd.concat(frames)

        super().__init__(
            fname_data=fnames_data[0], # we define self.colnames in parent class by reading 1 row
            fname_index='',
            formatter=formatter,
            tokenizer=tokenizer,
            max_input_len=max_input_len,
            training=training,
            alt_prob=alt_prob,
            n_trans=n_trans,
            unk_lang_prob=unk_lang_prob,
            data=self.frame[['occ1']] if (training and enable_word_insertion and controlled_augmenter is None) else None,
            word_freq_table=word_freq_table,
            input_profile=resolved_profile,
            enable_word_insertion=enable_word_insertion,
            controlled_augmenter=controlled_augmenter,
        )

        self.target_cols = target_cols
        self.num_classes_flat = num_classes_flat
        self.map_code_label = map_code_label

        # Description-related settings
        self.include_descriptions = include_descriptions
        self.description_prob = description_prob
        self.description_template = description_template
        self.descriptions_multilingual = descriptions_lang_col is not None

        # Load descriptions from various sources
        self.descriptions = self._load_descriptions(
            descriptions=descriptions,
            descriptions_file=descriptions_file,
            descriptions_code_col=descriptions_code_col,
            descriptions_text_col=descriptions_text_col,
            descriptions_lang_col=descriptions_lang_col,
        )

    def _load_descriptions(
            self,
            descriptions: dict = None,
            descriptions_file: str = None,
            descriptions_code_col: str = None,
            descriptions_text_col: str = None,
            descriptions_lang_col: str = None,
    ) -> dict:
        """Load descriptions from the provided source."""
        if not self.include_descriptions:
            return None

        # Priority 1: Pre-loaded dictionary
        if descriptions is not None:
            # Check if it's already a multilingual dict (nested structure)
            first_value = next(iter(descriptions.values()), None)
            if isinstance(first_value, dict):
                # Already multilingual format {code: {lang: description}}
                self.descriptions_multilingual = True
                return {str(k): v for k, v in descriptions.items()}
            else:
                # Simple format {code: description}
                return {str(k): str(v) for k, v in descriptions.items()}

        # Priority 2: CSV file
        if descriptions_file is not None:
            if descriptions_code_col is None or descriptions_text_col is None:
                raise ValueError(
                    "When using descriptions_file, must specify both "
                    "descriptions_code_col and descriptions_text_col"
                )
            from .utils.descriptions import load_descriptions_from_csv
            return load_descriptions_from_csv(
                descriptions_file,
                code_col=descriptions_code_col,
                desc_col=descriptions_text_col,
                lang_col=descriptions_lang_col,
            )

        # Priority 3: No descriptions provided - return empty dict
        # (don't auto-load HISCO since user might be using PST2 or other system)
        return {}

    def _setup_mapping(self, fname_index: str) -> dict[int, int]:
        ''' We avoid using any mapping when loading dataset into memory,
        hence overwrite with ghost method
        '''
        return {}

    def _get_record(self, item: int) -> pd.Series:
        return self.frame.iloc[item]

    def _get_primary_description(self, record: pd.Series) -> str | None:
        """
        Get the description for the primary (first) target code.

        For multilingual descriptions, uses the record's language to look up
        the appropriate description.

        Parameters
        ----------
        record : pd.Series
            A single record from the dataframe.

        Returns
        -------
        str | None
            The description for the primary code, or None if not found.
        """
        if not self.include_descriptions or not self.descriptions:
            return None

        # Get the first target column value (primary code)
        first_target_col = self.target_cols[0]
        code = record[first_target_col]

        if pd.isna(code):
            return None

        # Convert to string for lookup
        code_str = str(code)

        code_descriptions = self.descriptions.get(code_str)
        if code_descriptions is None:
            return None

        # Handle multilingual descriptions
        if self.descriptions_multilingual and isinstance(code_descriptions, dict):
            lang = record.lang if hasattr(record, 'lang') and pd.notna(record.lang) else 'en'
            # Try exact match first, then fall back to 'en', then first available
            if lang in code_descriptions:
                return code_descriptions[lang]
            elif 'en' in code_descriptions:
                return code_descriptions['en']
            elif code_descriptions:
                return next(iter(code_descriptions.values()))
            return None
        else:
            return code_descriptions

    def _get_target_linear(self, record: pd.Series) -> np.ndarray:
        target = np.zeros(self.num_classes_flat)

        for target_col in self.target_cols:
            code = record[target_col]

            if isinstance(code, float):
                # Due to missings/None/NaN, type might be float. In such
                # cases, we want to either break if NaN or convert back
                # to integer
                if math.isnan(code):
                    break

                code = int(code)

            if self.map_code_label is not None:
                target[self.map_code_label[str(code)]] = 1
            else:
                target[int(float(code))] = 1 # column may have type str or float -> cast

        return target

    def _get_gold_num_codes(self, record: pd.Series) -> int:
        return get_gold_num_codes_from_values([record[col] for col in self.target_cols])

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, item: int) -> dict[str, str | Tensor]:
        record = self._get_record(item)

        occ_descr: str = record.occ1
        lang: str = record.lang
        raw_occ_descr: str = record.occ1
        raw_lang: str = record.lang
        raw_target_1 = record[self.target_cols[0]] if self.target_cols else None
        raw_target_2 = record[self.target_cols[1]] if len(self.target_cols) > 1 else ""
        serialized_target = self.formatter.sanitize(record)
        targets_seq2seq = self.formatter.transform_label(record)
        target_linear = self._get_target_linear(record)
        gold_num_codes = self._get_gold_num_codes(record)

        # Optionally include description in the input during training
        if (self.include_descriptions and self.training and
            random.random() < self.description_prob):
            description = self._get_primary_description(record)
            if description is not None:
                occ_descr = self.description_template.format(
                    occ=occ_descr,
                    desc=description
                )

        # Augment occupational description and language and
        # return '<LANG>[SEP]<OCCUPATIONAL DESCRIPTION>'
        input_seq = self._prepare_input(occ_descr, lang)

        # Encode input sequence
        encoded_input_seq = self.tokenizer.encode_plus(
            input_seq,
            add_special_tokens=True,
            padding='max_length',
            max_length=self.max_input_len,
            return_token_type_ids=False,
            return_attention_mask=True,
            return_tensors='pt',
            truncation = True
        )

        batch_data = {
            'occ1': input_seq,
            'input_ids': encoded_input_seq['input_ids'].flatten(),
            'attention_mask': encoded_input_seq['attention_mask'].flatten(),
            'targets_seq2seq': torch.tensor(targets_seq2seq, dtype=torch.long),
            'targets_linear': torch.tensor(target_linear, dtype=torch.float),
            'gold_num_codes': torch.tensor(gold_num_codes, dtype=torch.long),
            'lang': lang,
        }

        if getattr(self, "debug_double_audit", False):
            def _stringify_debug(value: object) -> str:
                if value is None:
                    return ""
                if isinstance(value, float) and math.isnan(value):
                    return ""
                return str(value)

            batch_data.update(
                {
                    'raw_occ1': _stringify_debug(raw_occ_descr),
                    'raw_lang': _stringify_debug(raw_lang),
                    'raw_pst2_1': _stringify_debug(raw_target_1),
                    'raw_pst2_2': _stringify_debug(raw_target_2),
                    'serialized_target': _stringify_debug(serialized_target),
                    'record_idx': item,
                }
            )

        if os.getenv("DEBUG_DATALOADER") == "1":
            batch_data.setdefault("record_idx", item)

        return batch_data


class OccDatasetV2FromAlreadyLoadedInputs(OccDatasetV2): # TODO: Check with Torben how this works
    """
    Dataloader which takes 'inputs' a list of occupational strings instead of loading files.
    """
    def __init__(
            self,
            inputs: list[str],
            lang: str,
            fname_index: str,
            formatter: BlockyHISCOFormatter,
            tokenizer: CanineTokenizer,
            max_input_len: int,
            training: bool = True,
            alt_prob: float = 0.3,
            n_trans: int = 3,
            unk_lang_prob: float = 0.25,
            data: pd.DataFrame | None = None,
            input_profile: str | InputProfile | None = None,
    ):
        self.inputs = inputs
        self.formatter = formatter
        self.tokenizer = tokenizer
        self.max_input_len = max_input_len
        self.input_profile = get_input_profile(input_profile) if input_profile is not None else None

        self.training = training
        self.unk_lang_prob = unk_lang_prob
        self.attacker = AttackerClass(
            alt_prob=alt_prob,
            n_trans=n_trans,
            df=data,
        )

        # Handle singular lang
        if isinstance(lang, str):
            lang = [lang for i in inputs]
        self.lang = lang

        self.colnames = ['occ1', 'lang']
        self.map_item_byte_index = self._setup_mapping(fname_index)

    def _get_record(self, item: int) -> dict:
        occ_descr = self.inputs[item]
        lang = self.lang[item]
        return {'occ1': occ_descr, 'lang': lang}

    def _setup_mapping(self, fname_index: str) -> dict[int, int]:
        ''' We avoid using any mapping when loading dataset into memory,
        hence overwrite with ghost method
        '''
        return {}

    def __len__(self) -> int:
        return len(self.inputs)

    def __getitem__(self, item: int) -> dict[str, str | Tensor]:
        record = self._get_record(item)

        occ_descr: str = record['occ1']
        lang: str = record['lang']
        # target = self.formatter.transform_label(record)

        # Ensure list
        if isinstance(occ_descr, list):
            if not len(occ_descr)==1:
                raise ValueError(f"In self.__getitem__: 'occ_descr' had length {len(occ_descr)}")
            occ_descr = occ_descr[0]

        # Augment occupational description and language and
        # return '<LANG>[SEP]<OCCUPATIONAL DESCRIPTION>'
        input_seq = self._prepare_input(occ_descr, lang)

        # Encode input sequence
        encoded_input_seq = self.tokenizer.encode_plus(
            input_seq,
            add_special_tokens=True,
            padding='max_length',
            max_length=self.max_input_len,
            return_token_type_ids=False,
            return_attention_mask=True,
            return_tensors='pt',
            truncation=True
        )

        batch_data = {
            'occ1': input_seq,  # Legacy name...
            'input_ids': encoded_input_seq['input_ids'].flatten(),
            'attention_mask': encoded_input_seq['attention_mask'].flatten()
        }

        return batch_data


def datasets(
        n_obs_train: int,
        n_obs_val: int,
        n_obs_test: int,
        tokenizer,
        attacker,
        max_len,
        n_classes,
        alt_prob,
        model_domain,
        formatter: BlockyHISCOFormatter | None = None,
        ): # FIXME move to datasets.py and avoid hardcoded paths
    '''Function to return datasets
    '''
    if "pst" in str(model_domain).lower():
        raise ProvenanceError(
            f"Legacy OCCPAST '../Data/Tmp_train' datasets() path is prohibited for PST2 domain {model_domain!r}; "
            "load PST2 data strictly from /home/alexis/pst2-training-pipeline."
        )
    # File paths for the index files
    train_index_path = "../Data/Tmp_train/Train_index.txt"
    val_index_path = "../Data/Tmp_train/Val_index.txt"
    test_index_path = "../Data/Tmp_train/Test_index.txt"

    # Instantiating OCCDataset with index file paths
    ds_train = OCCDataset(df_path="../Data/Tmp_train/Train.csv", n_obs=n_obs_train, tokenizer=tokenizer, attacker=attacker, max_len=max_len, n_classes=n_classes, index_file_path=train_index_path, alt_prob=0, model_domain=model_domain, formatter=formatter)
    ds_train_attack = OCCDataset(df_path="../Data/Tmp_train/Train.csv", n_obs=n_obs_train, tokenizer=tokenizer, attacker=attacker, max_len=max_len, n_classes=n_classes, index_file_path=train_index_path, alt_prob=alt_prob, model_domain=model_domain, formatter=formatter)
    ds_val = OCCDataset(df_path="../Data/Tmp_train/Val.csv", n_obs=n_obs_val, tokenizer=tokenizer, attacker=attacker, max_len=max_len, n_classes=n_classes, index_file_path=val_index_path, alt_prob=0, model_domain=model_domain, formatter=formatter)
    ds_test = OCCDataset(df_path="../Data/Tmp_train/Test.csv", n_obs=n_obs_test, tokenizer=tokenizer, attacker=attacker, max_len=max_len, n_classes=n_classes, index_file_path=test_index_path, alt_prob=0, model_domain=model_domain, formatter=formatter)

    return ds_train, ds_train_attack, ds_val, ds_test


def create_data_loader(ds_train, ds_train_attack, ds_val, ds_test, batch_size):
    data_loader_train = DataLoader(
        ds_train,
        batch_size=batch_size,
        shuffle=True,  # Enable shuffling
        num_workers=0
    )

    data_loader_train_attack = DataLoader(
        ds_train_attack,
        batch_size=batch_size,
        shuffle=True,  # Enable shuffling
        num_workers=0
    )

    data_loader_val = DataLoader(
        ds_val,
        batch_size=batch_size,
        num_workers=0
    )

    data_loader_test = DataLoader(
        ds_test,
        batch_size=batch_size,
        num_workers=0
    )

    return data_loader_train, data_loader_train_attack, data_loader_val, data_loader_test

# Save tmp_train
def create_index_file(csv_file_path, index_file_path):
    byte_offset = 0
    with open(csv_file_path, 'rb') as f, open(index_file_path, 'w') as index_file:
        next(f)  # Skip the header row
        byte_offset = f.tell()  # Get the current position after skipping
        for line in f:
            index_file.write(f"{byte_offset}\n")
            byte_offset += len(line)


# Saves temporary data to call in training
def save_tmp(df_train, df_val, df_test, path = "../Data/Tmp_train/", verbose = True):
    validate_no_occpast_occupational_path(path, role="tmp_train_dir")
    # Define the directory path
    directory_path = path

    # Check if the directory exists, and create it if not
    if not os.path.exists(directory_path):
        os.makedirs(directory_path)

    # Define file paths
    train_file_path = os.path.join(directory_path, "Train.csv")
    val_file_path = os.path.join(directory_path, "Val.csv")
    test_file_path = os.path.join(directory_path, "Test.csv")

    # Save the DataFrames to CSV
    df_train.to_csv(train_file_path, index=False)
    df_val.to_csv(val_file_path, index=False)
    df_test.to_csv(test_file_path, index=False)

    # Create index files for each CSV
    create_index_file(train_file_path, os.path.join(directory_path, "Train_index.txt"))
    create_index_file(val_file_path, os.path.join(directory_path, "Val_index.txt"))
    create_index_file(test_file_path, os.path.join(directory_path, "Test_index.txt"))

    if verbose:
        print(f"Saved tmp files to {path}")


# Load data
def load_data(
        model_domain = "DK_CENSUS",
        downsample_top1 = True,
        upsample_below = 1000,
        sample_size = 4,
        max_len = 50,
        alt_prob = 0.1,
        batch_size = 16,
        verbose = False,
        toyload = False,
        tokenizer = "No tokenizer", # If no tokenizer is provided one will be created
        model_size = "", # base, large, etc (many transformers have a small and large version)
        formatter: BlockyHISCOFormatter | None = None,
        ):
    # Load data
    df, key = read_sample_subset_data(
        model_domain,
        downsample_top1 = downsample_top1,
        upsample_below = upsample_below,
        sample_size = sample_size,
        verbose = verbose,
        toyload = toyload
        )
    df_train, df_val, df_test = train_test_val(df, verbose=verbose) # pylint: disable=W0632

    # To use later
    n_obs_train = df_train.shape[0]
    n_obs_val = df_val.shape[0]
    n_obs_test = df_test.shape[0]

    # Get set of unique languages
    langs = set(df_train['lang'])
    occs = set(df_train['occ1'])

    # Save tmp files
    save_tmp(df_train, df_val, df_test)

    # Downsample if larger than 100k
    if df.shape[0] > 10**5:
        df = df.sample(n = 10**5, random_state=20)
        df_train = df_train.sample(n=10**5, random_state=20)

    # Load tokenizer (if non is provided)
    if tokenizer == "No tokenizer":
        tokenizer = load_tokenizer(
            model_domain,
            model_size = model_size
            )

        if model_domain != "Multilingual_CANINE":
            tokenizer = update_tokenizer(tokenizer, df_train)

    # Calculate number of classes
    n_classes = len(key)

    # Define attakcer instance
    attacker = AttackerClass(df)

    # Calculate reference loss
    reference_loss_val = reference_loss(df)
    # reference_loss = 0

    # Datsets
    ds_train, ds_train_attack, ds_val, ds_test = datasets(
        n_obs_train, n_obs_val, n_obs_test,
        tokenizer=tokenizer,
        attacker=attacker,
        max_len=max_len,
        n_classes=n_classes,
        alt_prob = alt_prob,
        model_domain = model_domain,
        formatter=formatter,
        )

    # Data loaders
    data_loader_train, data_loader_train_attack, data_loader_val, data_loader_test = create_data_loader(
        ds_train, ds_train_attack, ds_val, ds_test,
        batch_size = batch_size
        )

    return { # TODO this should be a dataclass
        'data_loader_train': data_loader_train,
        'data_loader_train_attack': data_loader_train_attack,
        'data_loader_val': data_loader_val,
        'data_loader_test': data_loader_test,
        'tokenizer': tokenizer,
        'N_CLASSES': n_classes,
        'key': key,
        'reference_loss': reference_loss_val,
        'Languages': langs,
        'Occupations': occs
    }


def load_val(model_domain, sample_size, toyload = False):
    ''' Simple loader for validation data
    '''
    df, key = read_data(model_domain, data_type = "Validation", toyload = toyload)

    # Make id unique by keeping the first occurrence of each id
    n_before = df.shape[0]
    df = df.groupby('RowID').first().reset_index()
    n_after = df.shape[0]

    if n_before != n_after:
        print(f"NOTE: Made data unique for each RowID. Removed {n_before - n_after} observations")

    # Replace 'ge' with 'de' in the 'lang' column
    df['lang'] = df['lang'].replace('ge', 'de')
    print("NOTE: Replaced 'ge' with 'de'. This is a problem stemming from data cleaning.")

    # Subset to smaller
    df = subset_to_smaller(df, sample_size=sample_size)

    # Make binary output matrix
    # df_bin = labels_to_bin(df, max(df.code1)+1)

    return key, df


# ---------------------------------------------------------------------------
# Package E / A1 / A2 / D1: Typed Reusable Store, Prepared Dataset & Batch Collator
# ---------------------------------------------------------------------------


def _parse_bool_flag(value: object, *, default: bool = False) -> bool:
    if is_missing_raw_value(value):
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return int(value) != 0
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y"}:
        return True
    if text in {"0", "false", "no", "n", ""}:
        return False
    return default


def _parse_int_flag(value: object, *, default: int = -1) -> int:
    if is_missing_raw_value(value):
        return default
    text = str(value).strip()
    if not text:
        return default
    try:
        return int(text)
    except ValueError:
        return default


def _parse_sparse_ids_field(value: object) -> tuple[int, ...]:
    if is_missing_raw_value(value):
        return ()
    if isinstance(value, (list, tuple)):
        return tuple(sorted({int(x) for x in value}))
    text = str(value).strip()
    if not text:
        return ()
    parts = [p.strip() for p in text.split(";") if p.strip()]
    return tuple(sorted({int(p) for p in parts}))


def _empty_sequence_target(
    slot_capacity: int,
    block_size: int,
    *,
    bos_idx: int = BOS_IDX,
    pad_idx: int = PAD_IDX,
    eos_idx: int = EOS_IDX,
) -> np.ndarray:
    arr = np.full((slot_capacity * block_size + 2,), pad_idx, dtype=np.int64)
    arr[0] = bos_idx
    arr[-1] = eos_idx
    return arr


@dataclass
class TypedOccupationStore:
    """Column-oriented typed in-memory store for PST2 v2 training & validation (Package E).

    Reads source columns once and precomputes canonical code IDs, distinct counts,
    canonical sequence targets, occupational loss masks, and optional N4 abstention
    targets. Sparse flat code IDs are stored compactly and scattered to dense
    ``float32`` vectors per batch by ``BatchTokenizingCollator``.
    """

    raw_texts: tuple[str, ...]
    langs: tuple[str, ...]
    row_ids: tuple[str, ...]
    canonical_code_sets: tuple[tuple[str, ...], ...]
    sparse_flat_ids: tuple[tuple[int, ...], ...]
    distinct_counts: np.ndarray            # int64 [N]
    sequence_targets: np.ndarray           # int64 [N, slot_capacity * block_size + 2]
    occupational_loss_mask: np.ndarray     # bool [N]
    abstention_targets: np.ndarray         # int64 [N] (1=no_signal, 0=reviewed usable, -1=masked)
    dispositions: tuple[str, ...]
    is_overlength: np.ndarray              # bool [N]
    sources: tuple[str, ...]
    parent_ids: tuple[str, ...]
    origins: tuple[str, ...]
    is_translation: np.ndarray             # bool [N]
    is_synthetic: np.ndarray               # bool [N]
    is_negative: np.ndarray                # bool [N]
    is_synthetic_negative: np.ndarray      # bool [N]
    is_archived_synthetic_negative: np.ndarray  # bool [N]
    generator_families: tuple[str, ...]
    periods: tuple[str | None, ...]
    is_rollup: np.ndarray                  # bool [N]
    map_code_label: dict[str, int]
    num_classes_flat: int
    slot_capacity: int
    block_size: int
    target_cols: tuple[str, ...]
    input_profile: InputProfile
    debug_metadata: tuple[dict[str, Any], ...] | None = None

    def __len__(self) -> int:
        return len(self.raw_texts)

    @property
    def num_valid_occupational(self) -> int:
        return int(np.sum(self.occupational_loss_mask))

    def audit_targets(self, formatter, split: str) -> None:
        """Check actual prepared tensors against both label representations."""
        cache = {}
        for i in np.flatnonzero(self.occupational_loss_mask):
            codes = tuple(self.canonical_code_sets[i])
            if codes not in cache:
                tokens = formatter.transform_label(list(codes))
                if tokens is None or tuple(formatter.parse_pred_codes(tokens)) != codes:
                    raise ValueError(f"{split}: formatter round trip failed for {codes!r}")
                cache[codes] = tokens, tuple(sorted(self.map_code_label[c] for c in codes))
            tokens, ids = cache[codes]
            if (not codes or len(set(codes)) != len(codes)
                    or len(codes) != self.distinct_counts[i]
                    or ids != tuple(sorted(self.sparse_flat_ids[i]))
                    or not np.array_equal(tokens, self.sequence_targets[i])):
                raise ValueError(f"{split}: inconsistent targets at row {self.row_ids[i]}")
        print(f"{split}: audited {self.num_valid_occupational} occupational rows, "
              f"{len(cache)} distinct sequences", flush=True)

    @property
    def num_negative_rows(self) -> int:
        return int(np.sum(self.is_negative))

    @property
    def num_distinct_families(self) -> int:
        return len(set(self.parent_ids))

    @property
    def num_multi_code_families(self) -> int:
        multi_fams: set[str] = set()
        for idx in range(len(self)):
            if not bool(self.is_negative[idx]) and int(self.distinct_counts[idx]) >= 2:
                multi_fams.add(self.parent_ids[idx])
        return len(multi_fams)

    def to_sampler_records(self) -> list[dict[str, Any]]:
        """Return lightweight metadata mappings compatible with ``JointStratifiedBatchSampler``."""
        records: list[dict[str, Any]] = []
        for idx in range(len(self)):
            is_neg = bool(self.is_negative[idx])
            is_syn_neg = bool(self.is_synthetic_negative[idx])
            is_arch_neg = bool(self.is_archived_synthetic_negative[idx])
            if is_neg:
                if is_arch_neg:
                    pool_kind = "archived_synthetic"
                elif is_syn_neg:
                    pool_kind = "synthetic"
                else:
                    pool_kind = "real"
            else:
                pool_kind = ""
            records.append(
                {
                    "record_id": self.row_ids[idx],
                    "RowID": self.row_ids[idx],
                    "lang": self.langs[idx],
                    "source_family": self.parent_ids[idx],
                    "family_id": self.parent_ids[idx],
                    "parent_id": self.parent_ids[idx],
                    "parent_string_id": self.parent_ids[idx],
                    "distinct_code_count": int(self.distinct_counts[idx]),
                    "distinct_count": int(self.distinct_counts[idx]),
                    "origin": self.origins[idx],
                    "source_origin": self.origins[idx],
                    "is_translation": bool(self.is_translation[idx]),
                    "synthetic_combination": 1 if bool(self.is_synthetic[idx]) else 0,
                    "is_synthetic": bool(self.is_synthetic[idx]),
                    "is_negative": is_neg,
                    "is_synthetic_negative": is_syn_neg,
                    "is_archived_synthetic": is_arch_neg,
                    "is_archived_synthetic_negative": is_arch_neg,
                    "outcome": STATUS_NO_SIGNAL if is_neg else STATUS_USABLE,
                    "pool_kind": pool_kind,
                    "generator_family": self.generator_families[idx],
                    "source": self.sources[idx],
                    "source_dataset": self.sources[idx],
                    "targets": self.canonical_code_sets[idx],
                }
            )
        return records

    def to_augmentation_records(self) -> list[AugmentationRecord]:
        """Build ``AugmentationRecord`` list for registering a D1 combination pool."""
        aug_records: list[AugmentationRecord] = []
        for idx in range(len(self)):
            if bool(self.is_negative[idx]) or not bool(self.occupational_loss_mask[idx]):
                continue
            aug_records.append(
                AugmentationRecord(
                    record_id=self.row_ids[idx],
                    text=self.raw_texts[idx],
                    lang=self.langs[idx],
                    targets=self.canonical_code_sets[idx],
                    source=self.sources[idx] or None,
                    parent_id=self.parent_ids[idx],
                    period=self.periods[idx],
                    synthetic_combination=1 if bool(self.is_synthetic[idx]) else 0,
                    is_rollup=bool(self.is_rollup[idx]),
                    origin=self.origins[idx],
                    input_status=STATUS_USABLE,
                )
            )
        return aug_records

    def with_negative_records(
        self,
        negative_records: Sequence[NegativePoolRecord],
        *,
        formatter: BlockyFormatter | None = None,
        keep_debug_metadata: bool | None = None,
        lookup: PST2Lookup | None = None,
        exclude_non_train_splits: bool = True,
    ) -> "TypedOccupationStore":
        """Return a new store appending N3 negative / hard-positive records cleanly."""
        if not negative_records:
            return self

        eff_formatter = (
            formatter
            if formatter is not None
            else construct_pst2_v2_formatter(
                slot_capacity=self.slot_capacity,
                block_size=self.block_size,
            )
        )
        keep_debug = (
            (self.debug_metadata is not None)
            if keep_debug_metadata is None
            else bool(keep_debug_metadata)
        )

        extra_texts: list[str] = []
        extra_langs: list[str] = []
        extra_row_ids: list[str] = []
        extra_code_sets: list[tuple[str, ...]] = []
        extra_sparse_ids: list[tuple[int, ...]] = []
        extra_counts: list[int] = []
        extra_seqs: list[np.ndarray] = []
        extra_occ_mask: list[bool] = []
        extra_abs_target: list[int] = []
        extra_disps: list[str] = []
        extra_overlen: list[bool] = []
        extra_sources: list[str] = []
        extra_parents: list[str] = []
        extra_origins: list[str] = []
        extra_is_trans: list[bool] = []
        extra_is_synth: list[bool] = []
        extra_is_neg: list[bool] = []
        extra_is_syn_neg: list[bool] = []
        extra_is_arch_neg: list[bool] = []
        extra_gen_fams: list[str] = []
        extra_periods: list[str | None] = []
        extra_is_rollup: list[bool] = []
        extra_debug: list[dict[str, Any]] = []

        for neg in negative_records:
            if exclude_non_train_splits and (
                not neg.is_training_eligible_split or neg.pool_kind == "rule_fixture"
            ):
                continue

            norm_lang = normalize_language_tag(neg.lang, fallback=self.input_profile.default_unk_lang)
            prepared = build_model_input(
                neg.text,
                norm_lang,
                profile=self.input_profile,
                max_input_len=self.input_profile.max_input_len,
            )

            is_neg = bool(neg.is_negative)
            is_arch_neg = bool(is_neg and neg.is_archived_synthetic)
            is_syn_neg = bool(
                is_neg
                and (
                    neg.is_synthetic
                    or neg.is_archived_synthetic
                    or neg.pool_kind in {"synthetic", "archived_synthetic"}
                    or origin_implies_synthetic(neg.origin)
                )
            )
            is_synth_row = bool(
                is_syn_neg
                or neg.is_synthetic
                or neg.is_archived_synthetic
                or origin_implies_synthetic(neg.origin)
            )

            missing_target_sentinels = {"", "na", "n/a", "nan", "none", "null", "<na>", "[]", "()", "-"}
            raw_targets = [
                cleaned
                for cleaned in (
                    clean_target_value(t, allow_question_mark=False)
                    for t in (neg.targets or ())
                )
                if cleaned is not None and cleaned.strip().lower() not in missing_target_sentinels
            ]

            if neg.is_hard_positive and raw_targets:
                resolved_codes: list[str] = []
                all_resolved = True
                for raw_t in raw_targets:
                    if raw_t in self.map_code_label:
                        resolved_codes.append(raw_t)
                        continue
                    # Resolve pst2:<uuid> CURIEs when lookup is provided.
                    if lookup is not None and raw_t.lower().startswith("pst2:"):
                        rec = lookup.by_uuid.get(strip_pst2_prefix(raw_t))
                        if rec is not None and rec.machine_code in self.map_code_label:
                            resolved_codes.append(rec.machine_code)
                            continue
                    # Canonicalize 8-component codes to 9-component machine codes when applicable.
                    if self.block_size == CANONICAL_PST2_CODE_WIDTH:
                        try:
                            canon = canonicalize_pst2_code(
                                raw_t,
                                width=CANONICAL_PST2_CODE_WIDTH,
                                allow_shorter_than_8=False,
                            )
                        except LookupValidationError:
                            canon = None
                        if canon is not None and canon in self.map_code_label:
                            resolved_codes.append(canon)
                            continue
                    all_resolved = False
                    break

                codes = tuple(sorted(set(resolved_codes))) if all_resolved else ()
                sparse_ids = (
                    tuple(sorted({self.map_code_label[c] for c in codes}))
                    if (all_resolved and codes)
                    else ()
                )
                if all_resolved and len(sparse_ids) == len(codes) and 0 < len(codes) <= self.slot_capacity:
                    seq = np.asarray(eff_formatter.transform_label(list(codes)), dtype=np.int64)
                    occ_ok = True
                    disp = DISPOSITION_VALID
                    count = len(codes)
                else:
                    codes = ()
                    sparse_ids = ()
                    seq = _empty_sequence_target(self.slot_capacity, self.block_size)
                    occ_ok = False
                    disp = DISPOSITION_EMPTY
                    count = 0
            else:
                codes = ()
                sparse_ids = ()
                seq = _empty_sequence_target(self.slot_capacity, self.block_size)
                occ_ok = False
                disp = STATUS_NO_SIGNAL if is_neg else DISPOSITION_EMPTY
                count = 0

            raw_abs = neg.abstention_target
            abs_val = -1 if raw_abs is None else int(raw_abs)
            if abs_val not in {-1, 0, 1}:
                abs_val = -1

            extra_texts.append(str(neg.text))
            extra_langs.append(norm_lang)
            extra_row_ids.append(str(neg.record_id))
            extra_code_sets.append(codes)
            extra_sparse_ids.append(sparse_ids)
            extra_counts.append(count)
            extra_seqs.append(seq)
            extra_occ_mask.append(occ_ok)
            extra_abs_target.append(abs_val)
            extra_disps.append(disp)
            extra_overlen.append(bool(prepared.is_overlength))
            extra_sources.append(str(neg.source or ""))
            extra_parents.append(str(neg.parent_id or neg.generator_family or neg.record_id))
            extra_origins.append(f"negative_pool:{neg.pool_kind}")
            extra_is_trans.append(False)
            extra_is_synth.append(is_synth_row)
            extra_is_neg.append(is_neg)
            extra_is_syn_neg.append(is_syn_neg)
            extra_is_arch_neg.append(is_arch_neg)
            extra_gen_fams.append(str(neg.generator_family or neg.generator or ""))
            extra_periods.append(None)
            extra_is_rollup.append(False)
            if keep_debug:
                extra_debug.append(neg.to_dict())

        if not extra_texts:
            return self

        combined_debug: tuple[dict[str, Any], ...] | None = None
        if keep_debug:
            base_debug = (
                list(self.debug_metadata)
                if self.debug_metadata is not None
                else [{} for _ in range(len(self))]
            )
            combined_debug = tuple(base_debug + extra_debug)

        return TypedOccupationStore(
            raw_texts=self.raw_texts + tuple(extra_texts),
            langs=self.langs + tuple(extra_langs),
            row_ids=self.row_ids + tuple(extra_row_ids),
            canonical_code_sets=self.canonical_code_sets + tuple(extra_code_sets),
            sparse_flat_ids=self.sparse_flat_ids + tuple(extra_sparse_ids),
            distinct_counts=np.concatenate([self.distinct_counts, np.asarray(extra_counts, dtype=np.int64)]),
            sequence_targets=np.concatenate([self.sequence_targets, np.asarray(extra_seqs, dtype=np.int64)], axis=0),
            occupational_loss_mask=np.concatenate([self.occupational_loss_mask, np.asarray(extra_occ_mask, dtype=bool)]),
            abstention_targets=np.concatenate([self.abstention_targets, np.asarray(extra_abs_target, dtype=np.int64)]),
            dispositions=self.dispositions + tuple(extra_disps),
            is_overlength=np.concatenate([self.is_overlength, np.asarray(extra_overlen, dtype=bool)]),
            sources=self.sources + tuple(extra_sources),
            parent_ids=self.parent_ids + tuple(extra_parents),
            origins=self.origins + tuple(extra_origins),
            is_translation=np.concatenate([self.is_translation, np.asarray(extra_is_trans, dtype=bool)]),
            is_synthetic=np.concatenate([self.is_synthetic, np.asarray(extra_is_synth, dtype=bool)]),
            is_negative=np.concatenate([self.is_negative, np.asarray(extra_is_neg, dtype=bool)]),
            is_synthetic_negative=np.concatenate([self.is_synthetic_negative, np.asarray(extra_is_syn_neg, dtype=bool)]),
            is_archived_synthetic_negative=np.concatenate(
                [self.is_archived_synthetic_negative, np.asarray(extra_is_arch_neg, dtype=bool)]
            ),
            generator_families=self.generator_families + tuple(extra_gen_fams),
            periods=self.periods + tuple(extra_periods),
            is_rollup=np.concatenate([self.is_rollup, np.asarray(extra_is_rollup, dtype=bool)]),
            map_code_label=dict(self.map_code_label),
            num_classes_flat=self.num_classes_flat,
            slot_capacity=self.slot_capacity,
            block_size=self.block_size,
            target_cols=self.target_cols,
            input_profile=self.input_profile,
            debug_metadata=combined_debug,
        )

    @classmethod
    def from_prepared_result(
        cls,
        prepared: PreparedDatasetResult,
        *,
        keep_debug_metadata: bool = False,
        negative_records: Sequence[NegativePoolRecord] | None = None,
        reviewed_usable_ids: set[str] | frozenset[str] | None = None,
        formatter: BlockyFormatter | None = None,
        lookup: PST2Lookup | None = None,
    ) -> "TypedOccupationStore":
        """Build a typed store directly from ``histocc.target_prep.PreparedDatasetResult``."""
        prof = get_input_profile(prepared.profile)
        recs = prepared.records
        n = len(recs)
        slot_cap = int(prepared.slot_capacity)
        blk_size = int(prepared.component_width)
        seq_len = slot_cap * blk_size + 2

        raw_texts: list[str] = []
        langs: list[str] = []
        row_ids: list[str] = []
        code_sets: list[tuple[str, ...]] = []
        sparse_ids: list[tuple[int, ...]] = []
        counts = np.zeros((n,), dtype=np.int64)
        seqs = np.full((n, seq_len), PAD_IDX, dtype=np.int64)
        seqs[:, 0] = BOS_IDX
        seqs[:, -1] = EOS_IDX
        occ_mask = np.zeros((n,), dtype=bool)
        abs_targets = np.full((n,), -1, dtype=np.int64)
        disps: list[str] = []
        overlen = np.zeros((n,), dtype=bool)
        sources: list[str] = []
        parents: list[str] = []
        origins: list[str] = []
        is_trans = np.zeros((n,), dtype=bool)
        is_synth = np.zeros((n,), dtype=bool)
        is_neg = np.zeros((n,), dtype=bool)
        is_syn_neg = np.zeros((n,), dtype=bool)
        is_arch_neg = np.zeros((n,), dtype=bool)
        gen_fams: list[str] = []
        periods: list[str | None] = []
        is_rollup = np.zeros((n,), dtype=bool)
        debug_meta: list[dict[str, Any]] | None = [] if keep_debug_metadata else None

        reviewed_set = set(reviewed_usable_ids) if reviewed_usable_ids is not None else set()

        for i, rec in enumerate(recs):
            prov = rec.provenance or {}
            raw_texts.append("" if rec.raw_text is None else str(rec.raw_text))
            langs.append(rec.lang)
            rid = str(rec.row_id)
            row_ids.append(rid)
            code_sets.append(
                tuple(getattr(rec, "canonical_codes", getattr(rec, "distinct_machine_codes", ())))
            )
            sparse_ids.append(tuple(int(x) for x in rec.sparse_flat_ids))
            counts[i] = int(rec.distinct_count)
            if len(rec.sequence_target) == seq_len:
                seqs[i] = np.asarray(rec.sequence_target, dtype=np.int64)
            occ_mask[i] = bool(rec.occupational_loss_mask)
            disps.append(str(rec.disposition))
            overlen[i] = bool(rec.is_overlength)

            explicit_abs = _parse_int_flag(prov.get("abstention_target"), default=-999)
            if explicit_abs in {-1, 0, 1}:
                abs_targets[i] = explicit_abs
            elif str(prov.get("input_status", "")).strip().lower() == STATUS_NO_SIGNAL:
                abs_targets[i] = 1
                occ_mask[i] = False
                is_neg[i] = True
            elif rid in reviewed_set or _parse_bool_flag(prov.get("is_reviewed_usable"), default=False):
                abs_targets[i] = 0
            else:
                abs_targets[i] = -1

            source_val = str(
                prov.get("source_dataset") or prov.get("source") or ""
            )
            parent_val = str(
                prov.get("family_id")
                or prov.get("parent_string_id")
                or prov.get("parent_id")
                or prov.get("string_id")
                or rid
            )
            origin_val = str(
                prov.get("source_origin") or prov.get("origin") or "core"
            )
            sources.append(source_val)
            parents.append(parent_val)
            origins.append(origin_val)
            is_trans[i] = _parse_bool_flag(
                prov.get("is_translation"),
                default=(origin_val.strip().lower() in {"translation", "inherited_translation"}),
            )
            is_synth[i] = _parse_bool_flag(prov.get("synthetic_combination"), default=False)
            gen_fams.append(str(prov.get("generator_family", "") or ""))
            p_raw = prov.get("period", prov.get("Year"))
            p_str = None if is_missing_raw_value(p_raw) or str(p_raw).strip() in {"", "NA"} else str(p_raw).strip()
            periods.append(p_str)
            is_rollup[i] = _parse_bool_flag(prov.get("is_rollup"), default=False)

            if debug_meta is not None:
                debug_meta.append(
                    {
                        "row_id": rid,
                        "disposition": rec.disposition,
                        "quarantine_reasons": list(
                            getattr(rec, "quarantine_reasons", getattr(rec, "issues", ()))
                        ),
                        "overflow_codes": list(
                            getattr(
                                rec,
                                "overflow_codes",
                                rec.distinct_machine_codes if getattr(rec, "is_overflow", False) else (),
                            )
                        ),
                        "provenance": dict(prov),
                    }
                )

        store = cls(
            raw_texts=tuple(raw_texts),
            langs=tuple(langs),
            row_ids=tuple(row_ids),
            canonical_code_sets=tuple(code_sets),
            sparse_flat_ids=tuple(sparse_ids),
            distinct_counts=counts,
            sequence_targets=seqs,
            occupational_loss_mask=occ_mask,
            abstention_targets=abs_targets,
            dispositions=tuple(disps),
            is_overlength=overlen,
            sources=tuple(sources),
            parent_ids=tuple(parents),
            origins=tuple(origins),
            is_translation=is_trans,
            is_synthetic=is_synth,
            is_negative=is_neg,
            is_synthetic_negative=is_syn_neg,
            is_archived_synthetic_negative=is_arch_neg,
            generator_families=tuple(gen_fams),
            periods=tuple(periods),
            is_rollup=is_rollup,
            map_code_label=dict(prepared.label_map),
            num_classes_flat=len(prepared.label_map),
            slot_capacity=slot_cap,
            block_size=blk_size,
            target_cols=tuple(prepared.target_cols),
            input_profile=prof,
            debug_metadata=tuple(debug_meta) if debug_meta is not None else None,
        )
        if negative_records:
            store = store.with_negative_records(
                negative_records,
                formatter=formatter,
                keep_debug_metadata=keep_debug_metadata,
                lookup=lookup,
            )
        return store

    @classmethod
    def from_csv(
        cls,
        csv_path: str | Path,
        *,
        formatter: BlockyFormatter,
        map_code_label: Mapping[str, int],
        target_cols: Sequence[str] | None = None,
        profile: str | InputProfile = PST2_V2_PROFILE,
        input_col: str = "occ1",
        language_col: str = "lang",
        row_id_col: str = "RowID",
        curies_col: str | None = "curies",
        lookup: PST2Lookup | None = None,
        expected_lookup_sha256: str | None = None,
        keep_debug_metadata: bool = False,
        negative_records: Sequence[NegativePoolRecord] | None = None,
        reviewed_usable_ids: set[str] | frozenset[str] | None = None,
        allowed_data_root: str | Path | None = None,
        allowlist_manifest: str | Path | Mapping[str, Any] | None = None,
    ) -> "TypedOccupationStore":
        """Read columns ONCE from CSV without NA coercion (preserving literal ``'NA'``)."""
        prof = get_input_profile(profile)
        validated_csv = validate_no_occpast_occupational_path(csv_path, role="dataset_csv")
        if allowed_data_root is not None:
            validated_csv = validate_repo_data_path(
                validated_csv,
                allowed_data_root=allowed_data_root,
                role="dataset_csv",
                allowlist_manifest=allowlist_manifest,
            )
        t_cols = tuple(target_cols) if target_cols is not None else tuple(formatter.target_cols)
        slot_cap = validate_slot_capacity(
            int(getattr(formatter, "slot_capacity", formatter.max_num_codes)),
            profile=prof,
        )
        blk_size = int(formatter.block_size)
        if prof.name == PST2_V2_PROFILE and blk_size != CANONICAL_PST2_CODE_WIDTH:
            raise ValueError(
                f"TypedOccupationStore under pst2_v2 requires block_size={CANONICAL_PST2_CODE_WIDTH} "
                f"(9 hierarchy components), got {blk_size}."
            )
        seq_len = slot_cap * blk_size + 2
        label_map = {str(k): int(v) for k, v in map_code_label.items()}

        with validated_csv.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise ValueError(f"CSV file {validated_csv} has no header row.")
            columns = list(reader.fieldnames)
            rows = [dict(r) for r in reader]

        has_precomputed = (
            "sparse_flat_ids" in columns
            and "occupational_loss_mask" in columns
            and "distinct_count" in columns
        )

        # If not precomputed by target_prep, route through consolidated prepare_targets
        # on the already-read rows (still reading CSV only once!).
        if not has_precomputed:
            prepared = prepare_targets(
                rows,
                profile=prof,
                input_col=input_col,
                target_cols=t_cols,
                language_col=language_col if language_col in columns else None,
                curies_col=curies_col if (curies_col and curies_col in columns) else None,
                row_id_col=row_id_col,
                lookup=lookup,
                expected_lookup_sha256=expected_lookup_sha256,
                slot_capacity=slot_cap,
                component_width=blk_size,
                formatter=formatter,
            )
            # Re-index sparse IDs against caller's pinned label_map if provided.
            if label_map:
                remapped_records: list[PreparedTargetRecord] = []
                for rec in prepared.records:
                    mapped_ids = tuple(
                        sorted(
                            {
                                label_map[c]
                                for c in rec.distinct_machine_codes
                                if c in label_map
                            }
                        )
                    )
                    occ_ok = bool(rec.occupational_loss_mask) and len(mapped_ids) == len(
                        rec.distinct_machine_codes
                    )
                    remapped_records.append(
                        PreparedTargetRecord(
                            row_index=rec.row_index,
                            row_id=rec.row_id,
                            raw_text=rec.raw_text,
                            normalized_text=rec.normalized_text,
                            lang=rec.lang,
                            model_input=rec.model_input,
                            is_overlength=rec.is_overlength,
                            truncated_token_count=rec.truncated_token_count,
                            disposition=rec.disposition if occ_ok else DISPOSITION_QUARANTINED,
                            occupational_loss_mask=occ_ok,
                            distinct_uuids=rec.distinct_uuids,
                            distinct_curies=rec.distinct_curies,
                            distinct_machine_codes=rec.distinct_machine_codes,
                            distinct_exact_codes=rec.distinct_exact_codes,
                            sparse_flat_ids=mapped_ids if occ_ok else (),
                            distinct_count=rec.distinct_count if occ_ok else 0,
                            padded_slots=rec.padded_slots,
                            sequence_target=(
                                rec.sequence_target
                                if occ_ok
                                else tuple(int(x) for x in _empty_sequence_target(slot_cap, blk_size))
                            ),
                            had_duplicates=rec.had_duplicates,
                            is_overflow=rec.is_overflow,
                            issues=rec.issues if occ_ok else tuple(dict.fromkeys((*rec.issues, "unmapped_label_map_code"))),
                            issue_details=rec.issue_details,
                            foreign_curies=rec.foreign_curies,
                            raw_slots=rec.raw_slots,
                            provenance=rec.provenance,
                        )
                    )
                index_to_code = {idx: code for code, idx in sorted(label_map.items(), key=lambda kv: kv[1])}
                valid_remapped = tuple(r for r in remapped_records if r.disposition == DISPOSITION_VALID)
                empty_remapped = tuple(r for r in remapped_records if r.disposition == DISPOSITION_EMPTY)
                prepared = PreparedDatasetResult(
                    profile=prepared.profile,
                    target_cols=prepared.target_cols,
                    slot_capacity=prepared.slot_capacity,
                    component_width=prepared.component_width,
                    label_map=label_map,
                    index_to_code=index_to_code,
                    scheme_digest=prepared.scheme_digest,
                    records=tuple(remapped_records),
                    valid_records=valid_remapped,
                    empty_records=empty_remapped,
                    overflow_ledger=prepared.overflow_ledger,
                    quarantine_ledger=prepared.quarantine_ledger,
                    summary=prepared.summary,
                    provenance_columns=prepared.provenance_columns,
                    input_source_path=validated_csv,
                    scheme_source_path=prepared.scheme_source_path,
                )
            return cls.from_prepared_result(
                prepared,
                keep_debug_metadata=keep_debug_metadata,
                negative_records=negative_records,
                reviewed_usable_ids=reviewed_usable_ids,
                formatter=formatter,
                lookup=lookup,
            )

        # Fast single-pass parse for already-prepared target_prep CSVs.
        n = len(rows)
        raw_texts: list[str] = []
        langs: list[str] = []
        row_ids: list[str] = []
        code_sets: list[tuple[str, ...]] = []
        sparse_ids_list: list[tuple[int, ...]] = []
        counts = np.zeros((n,), dtype=np.int64)
        seqs = np.full((n, seq_len), PAD_IDX, dtype=np.int64)
        seqs[:, 0] = BOS_IDX
        seqs[:, -1] = EOS_IDX
        occ_mask = np.zeros((n,), dtype=bool)
        abs_targets = np.full((n,), -1, dtype=np.int64)
        disps: list[str] = []
        overlen = np.zeros((n,), dtype=bool)
        sources: list[str] = []
        parents: list[str] = []
        origins: list[str] = []
        is_trans = np.zeros((n,), dtype=bool)
        is_synth = np.zeros((n,), dtype=bool)
        is_neg = np.zeros((n,), dtype=bool)
        is_syn_neg = np.zeros((n,), dtype=bool)
        is_arch_neg = np.zeros((n,), dtype=bool)
        gen_fams: list[str] = []
        periods: list[str | None] = []
        is_rollup = np.zeros((n,), dtype=bool)
        debug_meta: list[dict[str, Any]] | None = [] if keep_debug_metadata else None
        reviewed_set = set(reviewed_usable_ids) if reviewed_usable_ids is not None else set()

        for i, row in enumerate(rows):
            raw_text = "" if row.get(input_col) is None else str(row.get(input_col))
            lang = normalize_language_tag(row.get(language_col), fallback=prof.default_unk_lang)
            rid = str(row.get(row_id_col) or f"row_{i}")
            disp = str(row.get("disposition") or DISPOSITION_VALID).strip()
            occ_ok = _parse_bool_flag(row.get("occupational_loss_mask"), default=False)
            sparse_ids = _parse_sparse_ids_field(row.get("sparse_flat_ids"))

            slot_codes: list[str] = []
            for col in t_cols:
                val = clean_target_value(row.get(col), allow_question_mark=False)
                if val is not None:
                    slot_codes.append(val)
            # Deduplicate while preserving canonical order written into slots
            seen_c: set[str] = set()
            canon_codes = tuple(c for c in slot_codes if not (c in seen_c or seen_c.add(c)))

            if not sparse_ids and canon_codes:
                sparse_ids = tuple(sorted({label_map[c] for c in canon_codes if c in label_map}))

            k = _parse_int_flag(row.get("distinct_count"), default=len(canon_codes))
            if not occ_ok or k <= 0 or len(canon_codes) == 0 or len(canon_codes) > slot_cap:
                occ_ok = False
                k = 0
                canon_codes = ()
                sparse_ids = ()
                seqs[i] = _empty_sequence_target(slot_cap, blk_size)
            else:
                seqs[i] = np.asarray(formatter.transform_label(list(canon_codes)), dtype=np.int64)
                k = len(canon_codes)

            raw_texts.append(raw_text)
            langs.append(lang)
            row_ids.append(rid)
            code_sets.append(canon_codes)
            sparse_ids_list.append(sparse_ids)
            counts[i] = k
            occ_mask[i] = occ_ok
            disps.append(disp)
            overlen[i] = _parse_bool_flag(row.get("is_overlength"), default=False)

            explicit_abs = _parse_int_flag(row.get("abstention_target"), default=-999)
            if explicit_abs in {-1, 0, 1}:
                abs_targets[i] = explicit_abs
                if explicit_abs == 1:
                    is_neg[i] = True
                    occ_mask[i] = False
            elif disp == STATUS_NO_SIGNAL or str(row.get("input_status", "")).strip().lower() == STATUS_NO_SIGNAL:
                abs_targets[i] = 1
                is_neg[i] = True
                occ_mask[i] = False
            elif rid in reviewed_set or _parse_bool_flag(row.get("is_reviewed_usable"), default=False):
                abs_targets[i] = 0
            else:
                abs_targets[i] = -1

            source_val = str(row.get("source_dataset") or row.get("source") or "")
            parent_val = str(
                row.get("family_id")
                or row.get("parent_string_id")
                or row.get("parent_id")
                or row.get("string_id")
                or rid
            )
            origin_val = str(row.get("source_origin") or row.get("origin") or "core")
            sources.append(source_val)
            parents.append(parent_val)
            origins.append(origin_val)
            is_trans[i] = _parse_bool_flag(
                row.get("is_translation"),
                default=(origin_val.strip().lower() in {"translation", "inherited_translation"}),
            )
            is_synth[i] = _parse_bool_flag(row.get("synthetic_combination"), default=False)
            gen_fams.append(str(row.get("generator_family", "") or ""))
            p_raw = row.get("period", row.get("Year"))
            p_str = None if is_missing_raw_value(p_raw) or str(p_raw).strip() in {"", "NA"} else str(p_raw).strip()
            periods.append(p_str)
            is_rollup[i] = _parse_bool_flag(row.get("is_rollup"), default=False)
            if debug_meta is not None:
                debug_meta.append(dict(row))

        store = cls(
            raw_texts=tuple(raw_texts),
            langs=tuple(langs),
            row_ids=tuple(row_ids),
            canonical_code_sets=tuple(code_sets),
            sparse_flat_ids=tuple(sparse_ids_list),
            distinct_counts=counts,
            sequence_targets=seqs,
            occupational_loss_mask=occ_mask,
            abstention_targets=abs_targets,
            dispositions=tuple(disps),
            is_overlength=overlen,
            sources=tuple(sources),
            parent_ids=tuple(parents),
            origins=tuple(origins),
            is_translation=is_trans,
            is_synthetic=is_synth,
            is_negative=is_neg,
            is_synthetic_negative=is_syn_neg,
            is_archived_synthetic_negative=is_arch_neg,
            generator_families=tuple(gen_fams),
            periods=tuple(periods),
            is_rollup=is_rollup,
            map_code_label=label_map,
            num_classes_flat=len(label_map),
            slot_capacity=slot_cap,
            block_size=blk_size,
            target_cols=t_cols,
            input_profile=prof,
            debug_metadata=tuple(debug_meta) if debug_meta is not None else None,
        )
        if negative_records:
            store = store.with_negative_records(
                negative_records,
                formatter=formatter,
                keep_debug_metadata=keep_debug_metadata,
                lookup=lookup,
            )
        return store


class PreparedOccupationDataset(Dataset):
    """Lightweight pre-tokenized-target dataset backed by ``TypedOccupationStore`` (Package E + D1).

    - Performs NO per-item tokenization and NO per-item dense flat vector allocation
      (both are batched cleanly in ``BatchTokenizingCollator``).
    - Wires ``ControlledAugmenter`` strictly on the training split (NEVER val/cal/test).
    - Guards against stacked legacy + controlled augmentation via ``assert_no_stacked_augmentation``.
    - Rejects any augmented string whose CANINE token length exceeds ``max_input_len`` (128).
    """

    def __init__(
        self,
        store: TypedOccupationStore,
        formatter: BlockyFormatter,
        *,
        input_profile: str | InputProfile | None = None,
        max_input_len: int = DEFAULT_MAX_INPUT_LEN,
        training: bool = True,
        controlled_augmenter: ControlledAugmenter | None = None,
        legacy_attacker: object | None = None,
        include_debug_metadata: bool = False,
        tokenizer: Any = None,
    ) -> None:
        self.store = store
        self.formatter = formatter
        self.input_profile = (
            get_input_profile(input_profile)
            if input_profile is not None
            else store.input_profile
        )
        self.max_input_len = int(max_input_len)
        self.training = bool(training)
        self.include_debug_metadata = bool(include_debug_metadata)
        self.tokenizer = tokenizer

        # Enforce D1 rules: never allow active augmentation on val/cal/test,
        # and never stack legacy Attacker with ControlledAugmenter.
        if not self.training:
            if controlled_augmenter is not None and is_controlled_augmenter_active(controlled_augmenter):
                raise ValueError(
                    "ControlledAugmenter must only be active on the training split, "
                    "never on val/cal/test splits."
                )
            self.controlled_augmenter: ControlledAugmenter | None = None
            self.legacy_attacker: object | None = None
        else:
            assert_no_stacked_augmentation(legacy_attacker, controlled_augmenter)
            self.controlled_augmenter = controlled_augmenter
            self.legacy_attacker = legacy_attacker

        self.epoch: int = 0
        self._draw_counts: dict[int, int] = {}

        # Sampler & engine compatibility attributes
        self.map_code_label: dict[str, int] = dict(store.map_code_label)
        self.num_classes_flat: int = store.num_classes_flat
        self.target_cols: list[str] = list(store.target_cols)
        self._sampler_records_cache: list[dict[str, Any]] | None = None

    @property
    def records(self) -> list[dict[str, Any]]:
        if self._sampler_records_cache is None:
            self._sampler_records_cache = self.store.to_sampler_records()
        return self._sampler_records_cache

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)
        self._draw_counts.clear()

    def __len__(self) -> int:
        return len(self.store)

    def __getitem__(self, idx: int | tuple[int, int, int]) -> dict[str, Any]:
        epoch, draw_idx = self.epoch, None
        if isinstance(idx, tuple):
            idx, epoch, draw_idx = idx
        s = self.store
        raw_text = s.raw_texts[idx]
        lang = s.langs[idx]
        row_id = s.row_ids[idx]
        canonical_codes = s.canonical_code_sets[idx]
        sparse_flat_ids = s.sparse_flat_ids[idx]
        targets_seq2seq = s.sequence_targets[idx]
        gold_num_codes = int(s.distinct_counts[idx])
        occ_mask = bool(s.occupational_loss_mask[idx])
        abs_target = int(s.abstention_targets[idx])
        disposition = s.dispositions[idx]
        is_overlength = bool(s.is_overlength[idx])

        aug_operator = "original"
        aug_parent_ids: tuple[str, ...] = (s.parent_ids[idx],)

        # Training-only controlled augmentation (NEVER on val/cal/test, NEVER on negatives/masked rows)
        if (
            self.training
            and self.controlled_augmenter is not None
            and occ_mask
            and not bool(s.is_negative[idx])
            and s.sources[idx] not in {"pst2_scheme_name", "pst2_rare_c"}
        ):
            if draw_idx is None:
                draw_idx = self._draw_counts.get(idx, 0)
                self._draw_counts[idx] = draw_idx + 1
            aug_rec = AugmentationRecord(
                record_id=row_id,
                text=raw_text,
                lang=lang,
                targets=canonical_codes,
                source=s.sources[idx] or None,
                parent_id=s.parent_ids[idx],
                period=s.periods[idx],
                synthetic_combination=1 if bool(s.is_synthetic[idx]) else 0,
                is_rollup=bool(s.is_rollup[idx]),
                origin=s.origins[idx],
                input_status=STATUS_USABLE,
            )
            aug_res = self.controlled_augmenter.augment(
                aug_rec,
                epoch=epoch,
                draw_idx=draw_idx,
            )
            cand_prepared = build_model_input(
                aug_res.text,
                aug_res.lang,
                profile=self.input_profile,
                tokenizer=self.tokenizer,
                max_input_len=self.max_input_len,
            )
            # Double-enforce D1 length guardrail: reject any modified augmentation > max_input_len
            if aug_res.modified and cand_prepared.is_overlength:
                prepared_input = build_model_input(
                    raw_text,
                    lang,
                    profile=self.input_profile,
                    tokenizer=self.tokenizer,
                    max_input_len=self.max_input_len,
                )
            else:
                prepared_input = cand_prepared
                lang = aug_res.lang
                aug_operator = aug_res.operator
                aug_parent_ids = aug_res.parent_ids
                is_overlength = bool(cand_prepared.is_overlength)

                # If verified combination expanded targets, recompute sparse IDs & sequence target
                if aug_res.operator == OP_VERIFIED_COMBINATION and aug_res.targets != canonical_codes:
                    new_codes = tuple(sorted(set(str(c) for c in aug_res.targets)))
                    if (
                        0 < len(new_codes) <= s.slot_capacity
                        and all(c in s.map_code_label for c in new_codes)
                    ):
                        canonical_codes = new_codes
                        sparse_flat_ids = tuple(sorted(s.map_code_label[c] for c in new_codes))
                        gold_num_codes = len(new_codes)
                        targets_seq2seq = np.asarray(
                            self.formatter.transform_label(list(new_codes)),
                            dtype=np.int64,
                        )
                    else:
                        # Fall back cleanly to unmodified original if combination cannot map
                        prepared_input = build_model_input(
                            raw_text,
                            s.langs[idx],
                            profile=self.input_profile,
                            tokenizer=self.tokenizer,
                            max_input_len=self.max_input_len,
                        )
                        lang = s.langs[idx]
                        aug_operator = "original"
                        aug_parent_ids = (s.parent_ids[idx],)
        else:
            prepared_input = build_model_input(
                raw_text,
                lang,
                profile=self.input_profile,
                tokenizer=self.tokenizer,
                max_input_len=self.max_input_len,
            )

        item: dict[str, Any] = {
            "model_input": prepared_input.model_input,
            "occ1": prepared_input.model_input,
            "raw_text": raw_text,
            "normalized_text": prepared_input.normalized_text,
            "lang": lang,
            "row_id": row_id,
            "sparse_flat_ids": sparse_flat_ids,
            "targets_seq2seq": targets_seq2seq,
            "gold_num_codes": gold_num_codes,
            "occupational_loss_mask": occ_mask,
            "abstention_target": abs_target,
            "true_codes": canonical_codes,
            "disposition": disposition,
            "is_overlength": is_overlength,
            "is_truncated": bool(prepared_input.is_overlength),
            "source": s.sources[idx],
            "origin": s.origins[idx],
            "period": s.periods[idx],
            "is_rollup": bool(s.is_rollup[idx]),
            "record_idx": idx,
        }

        if self.include_debug_metadata:
            base_meta = s.debug_metadata[idx] if s.debug_metadata is not None else {}
            item["debug_metadata"] = {
                **base_meta,
                "aug_operator": aug_operator,
                "aug_parent_ids": list(aug_parent_ids),
            }

        return item


class BatchTokenizingCollator:
    """Batch-level tokenizer and sparse-to-dense float32 target collator (Package E).

    - Runs input tokenization ONCE per batch AFTER augmentation.
    - Scatters precomputed sparse flat code IDs to dense ``float32`` ``[B, C]`` per batch.
    - Works in both PyTorch (``return_tensors='pt'``) and pure-Python/NumPy
      (``return_tensors='np'``) environments.
    """

    def __init__(
        self,
        tokenizer: Any,
        *,
        num_classes_flat: int,
        max_input_len: int = DEFAULT_MAX_INPUT_LEN,
        padding: str | bool = "max_length",
        return_tensors: str | None = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.num_classes_flat = int(num_classes_flat)
        self.max_input_len = int(max_input_len)
        self.padding = padding
        if return_tensors is None:
            self.return_tensors = "pt" if _HAS_TORCH else "np"
        else:
            self.return_tensors = str(return_tensors)

    def _tokenize_batch(self, model_inputs: list[str]) -> tuple[Any, Any]:
        if self.tokenizer is None:
            # Pure-Python fallback encoding Unicode codepoints when no tokenizer is supplied
            batch_size = len(model_inputs)
            pad_len = self.max_input_len if self.padding == "max_length" else max(
                1, max((min(len(s) + 2, self.max_input_len) for s in model_inputs), default=1)
            )
            input_ids = np.zeros((batch_size, pad_len), dtype=np.int64)
            attn_mask = np.zeros((batch_size, pad_len), dtype=np.int64)
            for i, text in enumerate(model_inputs):
                codes = [1] + [ord(ch) for ch in text[: max(0, pad_len - 2)]] + [2]
                length = min(len(codes), pad_len)
                input_ids[i, :length] = codes[:length]
                attn_mask[i, :length] = 1
            if self.return_tensors == "pt" and _HAS_TORCH and torch is not None:
                return torch.from_numpy(input_ids), torch.from_numpy(attn_mask)
            return input_ids, attn_mask

        encoded = self.tokenizer(
            model_inputs,
            add_special_tokens=True,
            padding=self.padding,
            max_length=self.max_input_len,
            truncation=True,
            return_token_type_ids=False,
            return_attention_mask=True,
            return_tensors="pt" if (self.return_tensors == "pt" and _HAS_TORCH) else "np",
        )
        return encoded["input_ids"], encoded["attention_mask"]

    def __call__(self, batch: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        model_inputs = [str(item["model_input"]) for item in batch]
        input_ids, attention_mask = self._tokenize_batch(model_inputs)

        sparse_ids = [item["sparse_flat_ids"] for item in batch]
        targets_linear_np = scatter_sparse_flat_targets(sparse_ids, self.num_classes_flat)
        targets_seq2seq_np = np.asarray([item["targets_seq2seq"] for item in batch], dtype=np.int64)
        gold_num_codes_np = np.asarray([int(item["gold_num_codes"]) for item in batch], dtype=np.int64)
        occ_mask_np = np.asarray([bool(item["occupational_loss_mask"]) for item in batch], dtype=bool)
        abs_targets_np = np.asarray([int(item.get("abstention_target", -1)) for item in batch], dtype=np.int64)
        valid_mask_np = np.asarray([bool(item.get("valid", True)) for item in batch], dtype=bool)

        if self.return_tensors == "pt" and _HAS_TORCH and torch is not None:
            targets_linear: Any = torch.from_numpy(targets_linear_np)
            targets_seq2seq: Any = torch.from_numpy(targets_seq2seq_np)
            gold_num_codes: Any = torch.from_numpy(gold_num_codes_np)
            occ_mask: Any = torch.from_numpy(occ_mask_np)
            abs_targets: Any = torch.from_numpy(abs_targets_np)
            valid_mask: Any = torch.from_numpy(valid_mask_np)
        else:
            targets_linear = targets_linear_np
            targets_seq2seq = targets_seq2seq_np
            gold_num_codes = gold_num_codes_np
            occ_mask = occ_mask_np
            abs_targets = abs_targets_np
            valid_mask = valid_mask_np

        out: dict[str, Any] = {
            "occ1": model_inputs,
            "model_input": model_inputs,
            "raw_text": [item["raw_text"] for item in batch],
            "normalized_text": [item["normalized_text"] for item in batch],
            "lang": [item["lang"] for item in batch],
            "row_id": [item["row_id"] for item in batch],
            "record_id": [item["row_id"] for item in batch],
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "targets_seq2seq": targets_seq2seq,
            "targets_linear": targets_linear,
            "gold_num_codes": gold_num_codes,
            "occupational_loss_mask": occ_mask,
            "abstention_target": abs_targets,
            "valid_mask": valid_mask,
            "true_codes": [item["true_codes"] for item in batch],
            "disposition": [item["disposition"] for item in batch],
            "is_overlength": [bool(item["is_overlength"]) for item in batch],
            "is_truncated": [bool(item["is_truncated"]) for item in batch],
            "source": [item["source"] for item in batch],
            "origin": [item["origin"] for item in batch],
            "period": [item["period"] for item in batch],
            "is_rollup": [bool(item["is_rollup"]) for item in batch],
        }
        if any("debug_metadata" in item for item in batch):
            out["debug_metadata"] = [item.get("debug_metadata") for item in batch]
        return out
