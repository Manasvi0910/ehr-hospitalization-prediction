import pandas as pd
import numpy as np
import os
import functools
import tensorflow as tf

####### STUDENTS FILL THIS OUT ######
#Question 3
def reduce_dimension_ndc(df, ndc_df):
    '''
    df: pandas dataframe, input dataset
    ndc_df: pandas dataframe, drug code dataset used for mapping in generic names
    return:
        df: pandas dataframe, output dataframe with joined generic drug name
    '''
    ndc_map = ndc_df[['NDC_Code', 'Non-proprietary Name']].drop_duplicates(subset=['NDC_Code'])
    ndc_map = ndc_map.rename(columns={'NDC_Code': 'ndc_code', 'Non-proprietary Name': 'generic_drug_name'})
    return df.merge(ndc_map, on='ndc_code', how='left')

#Question 4
def select_first_encounter(df):
    '''
    df: pandas dataframe, dataframe with all encounters
    return:
        - first_encounter_df: pandas dataframe, dataframe with only the first encounter for a given patient
    '''
    first_encounter_ids = df.groupby('patient_nbr')['encounter_id'].transform('min')
    first_encounter_df = df[df['encounter_id'] == first_encounter_ids]
    return first_encounter_df


#Question 6
def patient_dataset_splitter(df, patient_key='patient_nbr'):
    '''
    df: pandas dataframe, input dataset that will be split
    patient_key: string, column that is the patient id

    return:
     - train: pandas dataframe,
     - validation: pandas dataframe,
     - test: pandas dataframe,
    '''
    unique_patients = df[patient_key].unique()
    rng = np.random.default_rng(0)
    rng.shuffle(unique_patients)

    n = len(unique_patients)
    train_cutoff = int(n * 0.6)
    val_cutoff = int(n * 0.8)
    train_patients = unique_patients[:train_cutoff]
    val_patients = unique_patients[train_cutoff:val_cutoff]
    test_patients = unique_patients[val_cutoff:]

    train = df[df[patient_key].isin(train_patients)]
    validation = df[df[patient_key].isin(val_patients)]
    test = df[df[patient_key].isin(test_patients)]
    return train, validation, test

#Question 7

def create_tf_categorical_feature_cols(categorical_col_list,
                              vocab_dir='./diabetes_vocab/'):
    '''
    categorical_col_list: list, categorical field list that will be transformed with TF feature column
    vocab_dir: string, the path where the vocabulary text files are located
    return:
        output_tf_list: list of TF feature columns
    '''
    output_tf_list = []
    for c in categorical_col_list:
        vocab_file_path = os.path.join(vocab_dir,  c + "_vocab.txt")
        tf_categorical_feature_column = tf.feature_column.categorical_column_with_vocabulary_file(
            key=c, vocabulary_file=vocab_file_path, num_oov_buckets=1)
        # embedding_column compresses even the highest-cardinality fields (e.g. the
        # 717-code primary_diagnosis_code) into a small dense vector instead of a
        # one-hot vector as wide as the vocabulary.
        tf_embedding_feature_column = tf.feature_column.embedding_column(
            tf_categorical_feature_column, dimension=8)
        output_tf_list.append(tf_embedding_feature_column)
    return output_tf_list

#Question 8
def normalize_numeric_with_zscore(col, mean, std):
    '''
    This function can be used in conjunction with the tf feature column for normalization
    '''
    return (col - mean)/std



def create_tf_numeric_feature(col, MEAN, STD, default_value=0):
    '''
    col: string, input numerical column name
    MEAN: the mean for the column in the training data
    STD: the standard deviation for the column in the training data
    default_value: the value that will be used for imputing the field

    return:
        tf_numeric_feature: tf feature column representation of the input field
    '''
    # normalizer_fn runs on the RAW input tensor before any dtype cast -- these source
    # columns are int64, so normalizer_fn must cast explicitly or the (col - MEAN)/STD
    # subtraction silently produces nan/inf instead of erroring.
    def normalizer(x):
        return normalize_numeric_with_zscore(tf.cast(x, tf.float32), MEAN, STD)
    tf_numeric_feature = tf.feature_column.numeric_column(
        key=col, default_value=default_value, normalizer_fn=normalizer, dtype=tf.int64)
    return tf_numeric_feature

#Question 9
def get_mean_std_from_preds(diabetes_yhat):
    '''
    diabetes_yhat: TF Probability prediction object
    '''
    m = diabetes_yhat.mean()
    s = diabetes_yhat.stddev()
    return m, s

# Question 10
def get_student_binary_prediction(df, col):
    '''
    df: pandas dataframe prediction output dataframe
    col: str,  probability mean prediction field
    return:
        student_binary_prediction: pandas dataframe converting input to flattened numpy array and binary labels
    '''
    # time_in_hospital >= 5 days matches the drug protocol's 5-7 day inpatient requirement
    student_binary_prediction = (df[col].values >= 5).astype(int)
    return student_binary_prediction
