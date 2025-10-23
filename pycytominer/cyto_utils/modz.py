import numpy as np
import pandas as pd
from pycytominer.cyto_utils.util import (
    get_pairwise_correlation,
    check_correlation_method,
    infer_cp_features,
)


def modz_base(population_df, method='spearman', min_weight=0.01, precision=4):
    """Perform a modified z score transformation.

    This code is modified from cmapPy.
    (see https://github.com/cytomining/pycytominer/issues/52). Note that this will
    apply the transformation to the FULL population_df.
    See modz() for replicate level procedures.

    Parameters
    ----------
    population_df : pandas.core.frame.DataFrame
        DataFrame that includes metadata and observation features.
    method : str, default "spearman"
        indicating which correlation metric to use.
    min_weight : float, default 0.01
        the minimum correlation to clip all non-negative values lower to
    precision : int, default 4
        how many significant digits to round weights to

    Returns
    -------
    modz_df : pandas.core.frame.DataFrame
        modz transformed dataframe - a consensus signature of the input data
        weighted by replicate correlation
    """
    # Check if we have enough samples
    if len(population_df) <= 1:
        return population_df.mean().to_frame().T
    
    # Validate correlation method
    check_correlation_method(method)
    
    # Get pairwise correlations
    corr_matrix = get_pairwise_correlation(population_df, method=method)
    
    # Convert correlation matrix to weights
    # Take absolute values and clip to minimum weight
    weights = np.abs(corr_matrix.values)
    weights = np.clip(weights, min_weight, None)
    
    # Round weights to specified precision
    weights = np.round(weights, precision)
    
    # Calculate weighted mean for each feature
    # weights is an n x n matrix, we want to use it to weight the samples
    # For each feature, calculate weighted average across all samples
    
    # Sum weights for each sample (row sums)
    weight_sums = np.sum(weights, axis=1)
    
    # Calculate weighted means
    weighted_values = []
    for feature in population_df.columns:
        feature_values = population_df[feature].values
        # Calculate weighted mean: sum(weights * values) / sum(weights) for each sample
        weighted_means = []
        for i in range(len(population_df)):
            weighted_mean = np.sum(weights[i] * feature_values) / weight_sums[i]
            weighted_means.append(weighted_mean)
        
        # Take the mean of all weighted means to get consensus
        consensus_value = np.mean(weighted_means)
        weighted_values.append(consensus_value)
    
    # Create result dataframe with single row
    modz_df = pd.DataFrame([weighted_values], columns=population_df.columns)
    
    return modz_df


def modz(
    population_df,
    replicate_columns,
    features="infer",
    method="spearman",
    min_weight=0.01,
    precision=4,
):
    """Collapse replicates into a consensus signature using a weighted transformation

    Parameters
    ----------
    population_df : pandas.core.frame.DataFrame
        DataFrame that includes metadata and observation features.
    replicate_columns : str, list
        a string or list of column(s) in the population dataframe that
        indicate replicate level information
    features : list, default "infer"
         List of features present in the population dataframe [default: "infer"]
         if "infer", then assume cell painting features are those that start with
         "Cells_", "Nuclei_", or "Cytoplasm_".
    method : str, default "spearman"
        indicating which correlation metric to use.
    min_weight : float, default 0.01
        the minimum correlation to clip all non-negative values lower to
    precision : int, default 4
        how many significant digits to round weights to

    Returns
    -------
    modz_df : pandas.core.frame.DataFrame
        Consensus signatures with metadata for all replicates in the given DataFrame
    """
    population_features = population_df.columns.tolist()
    assert_error = "{} not in input dataframe".format(replicate_columns)
    if isinstance(replicate_columns, list):
        assert all([x in population_features for x in replicate_columns]), assert_error
    elif isinstance(replicate_columns, str):
        assert replicate_columns in population_features, assert_error
        replicate_columns = replicate_columns.split()
    else:
        return ValueError("replicate_columns must be a list or string")

    if features == "infer":
        features = infer_cp_features(population_df)

    subset_features = list(set(replicate_columns + features))
    population_df = population_df.loc[:, subset_features]

    modz_df = (
        population_df.groupby(replicate_columns)
        .apply(
            lambda x: modz_base(
                x.loc[:, features],
                method=method,
                min_weight=min_weight,
                precision=precision,
            )
        )
        .reset_index()
    )

    return modz_df
