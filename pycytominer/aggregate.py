"""
Aggregate profiles based on given grouping variables.
"""

import numpy as np
import pandas as pd
from pycytominer.cyto_utils import (
    output,
    check_aggregate_operation,
    infer_cp_features,
)


def aggregate(population_df, strata=['Metadata_Plate', 'Metadata_Well'],
    features='infer', operation='median', output_file='none',
    compute_object_count=False, object_feature='Metadata_ObjectNumber',
    subset_data_df='none', compression_options=None, float_format=None):
    """Combine population dataframe variables by strata groups using given operation.

    Parameters
    ----------
    population_df : pandas.core.frame.DataFrame
        DataFrame to group and aggregate.
    strata : list of str, default ["Metadata_Plate", "Metadata_Well"]
        Columns to groupby and aggregate.
    features : list of str, default "infer"
        List of features that should be aggregated.
    operation : str, default "median"
        How the data is aggregated. Currently only supports one of ['mean', 'median'].
    output_file : str or file handle, optional
        If provided, will write aggregated profiles to file. If not specified, will return the aggregated profiles.
        We recommend naming the file based on the plate name.
    compute_object_count : bool, default False
        Whether or not to compute object counts.
    object_feature : str, default "Metadata_ObjectNumber"
        Object number feature. Only used if compute_object_count=True.
    subset_data_df : pandas.core.frame.DataFrame
        How to subset the input.
    compression_options : str or dict, optional
        Contains compression options as input to
        pd.DataFrame.to_csv(compression=compression_options). pandas version >= 1.2.
    float_format : str, optional
        Decimal precision to use in writing output file as input to
        pd.DataFrame.to_csv(float_format=float_format). For example, use "%.3g" for 3
        decimal precision.

    Returns
    -------
    population_df : pandas.core.frame.DataFrame, optional
        DataFrame of aggregated features. If output_file="none", then return the
        DataFrame. If you specify output_file, then write to file and do not return
        data.

    """
    # Check if the operation is valid
    check_aggregate_operation(operation)
    
    # Make a copy of the input DataFrame to avoid modifying the original
    df = population_df.copy()
    
    # Handle subsetting if provided
    if not isinstance(subset_data_df, str) or subset_data_df != 'none':
        # Assuming subset_data_df contains indices or conditions to subset
        if isinstance(subset_data_df, pd.DataFrame):
            # If it's a DataFrame, assume it contains the subset we want
            df = subset_data_df.copy()
        else:
            # If it's indices or a boolean mask
            df = df.loc[subset_data_df]
    
    # Infer features if needed
    if features == 'infer':
        features = infer_cp_features(df)
    
    # Ensure strata columns exist in the DataFrame
    missing_strata = [col for col in strata if col not in df.columns]
    if missing_strata:
        raise ValueError(f"Strata columns {missing_strata} not found in DataFrame")
    
    # Get all columns that should be preserved (strata + features)
    all_metadata_cols = [col for col in df.columns if col.startswith('Metadata_')]
    features_to_aggregate = [col for col in features if col in df.columns]
    
    # Group by strata
    grouped = df.groupby(strata)
    
    # Prepare aggregation dictionary
    agg_dict = {}
    
    # For metadata columns (except strata), take the first value
    metadata_cols_to_keep = [col for col in all_metadata_cols if col not in strata]
    for col in metadata_cols_to_keep:
        agg_dict[col] = 'first'
    
    # For feature columns, apply the specified operation
    for col in features_to_aggregate:
        agg_dict[col] = operation
    
    # Perform aggregation
    aggregated_df = grouped.agg(agg_dict)
    
    # Reset index to make strata columns regular columns
    aggregated_df = aggregated_df.reset_index()
    
    # Compute object count if requested
    if compute_object_count:
        if object_feature in df.columns:
            object_counts = df.groupby(strata)[object_feature].count().reset_index()
            object_counts = object_counts.rename(columns={object_feature: 'Metadata_ObjectCount'})
            # Merge with aggregated data
            aggregated_df = aggregated_df.merge(object_counts, on=strata, how='left')
        else:
            # If object_feature doesn't exist, count rows per group
            object_counts = df.groupby(strata).size().reset_index(name='Metadata_ObjectCount')
            aggregated_df = aggregated_df.merge(object_counts, on=strata, how='left')
    
    # Output the result
    return output(
        df=aggregated_df,
        output_filename=output_file,
        compression_options=compression_options,
        float_format=float_format
    )
