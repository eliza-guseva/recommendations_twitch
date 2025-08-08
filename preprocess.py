import pandas as pd
import numpy as np
from pathlib import Path
import logging
from joblib import Parallel, delayed


np.random.seed(1)
logging.basicConfig(level=logging.INFO)


### MAIN FUNCTIONS ###


def main(
    data_folder: str, 
    filename: str, 
    sample_size: float = 1.0,
    quantile: float = 0.99, 
    n_views_streamers: int = 3, 
    n_views_viewers: int = 3,
    test_size: int = 1
) -> None:
    assert n_views_viewers > test_size, "n_views_viewers must be greater than test_size, otherwise we will not have any test data"
    df = read_data(data_folder, filename, sample_size=sample_size)
    df = clean_data(df, quantile, n_views_streamers, n_views_viewers)
    train, test = get_train_test(df, test_size=test_size)
    suffix = get_suffix(sample_size, quantile, n_views_streamers, n_views_viewers, test_size)
    save_train_test(train, test, data_folder, suffix)
    return train, test


def read_data(data_folder: str, filename: str, sample_size: float = 1.0) -> pd.DataFrame:
    logging.info(f"Reading data from {data_folder}/{filename}")
    df = pd.read_csv(
        Path(data_folder) / filename, 
        header=None,
        names=['user_id', 'stream_id', 'streamer_uname', 'time_start', 'time_stop']
        )
    if sample_size < 1.0:
        logging.info(f"Sampling {sample_size} of the data")
        user_num = df.user_id.nunique()
        user_sample = np.random.choice(df.user_id.unique(), int(user_num * sample_size), replace=False)
        df = df[df.user_id.isin(user_sample)].copy()
    logging.info(f"Data shape: {df.shape}")
    return df
    

def clean_data(
    df: pd.DataFrame, 
    quantile: float = 0.99, 
    n_views_streamers: int = 3, 
    n_views_viewers: int = 3
) -> pd.DataFrame:
    logging.info("Cleaning data")
    df = (
        df
        .pipe(_add_watch_duration)
        .pipe(_filter_those_who_fell_asleep, quantile=quantile)
        .pipe(_filter_streamers_with_few_views, n_views=n_views_streamers)
        .pipe(_filter_viewers_with_few_views, n_views=n_views_viewers)
    )
    return df


def get_train_test(data: pd.DataFrame, test_size: int = 1) -> tuple[pd.DataFrame, pd.DataFrame]:
    logging.info("Getting train and test")
    logging.info(f"Sample data shape: {data.shape}")
    logging.info(f"Unique users: {data.user_id.nunique()}")
    trains = []
    tests = []

    # not all users that have tag 'prior' (meaning train), have also tag 'train' meaning test.
    # we can add this tag manually to user's last order
    user_ids = data.user_id.unique()
    results = Parallel(n_jobs=-1, batch_size=1000)(
        delayed(_process_user)(data, user_id, test_size=test_size) 
        for user_id in user_ids
        )

    trains = [result[0] for result in results]
    tests = [result[1] for result in results]

    train = pd.concat(trains)
    test = pd.concat(tests)
    
    assert set(test.user_id.unique()).difference(set(train.user_id.unique())) == set()
    assert set(train.user_id.unique()).difference(set(test.user_id.unique())) == set()
    
    logging.info(f"Train shape: {train.shape}")
    logging.info(f"Test shape: {test.shape}")

    return train, test


def get_suffix(sample_size: float, quantile: float, n_views_streamers: int, n_views_viewers: int, test_size: int) -> str:
    sample_str = f"{sample_size:.2f}".replace('.','')
    q_str = f"{quantile:.2f}".replace('.','')
    return f"ss{sample_str}_q{q_str}_sv{n_views_streamers}_vv{n_views_viewers}_ts{test_size}"


def save_train_test(
    train: pd.DataFrame, 
    test: pd.DataFrame, 
    data_folder: str,
    suffix: str = ""
) -> None:
    logging.info("Saving train and test")
    train.to_csv(Path(data_folder) / f'train_{suffix}.csv', index=False)
    test.to_csv(Path(data_folder) / f'test_{suffix}.csv', index=False)

    
def _add_watch_duration(df: pd.DataFrame) -> pd.DataFrame:
    logging.info("Adding watch duration")
    df = df.copy()
    df['watch_duration'] = df.time_stop - df.time_start
    return df


def _filter_those_who_fell_asleep(df, quantile=0.99):
    logging.info("Filtering those who fell asleep")
    qant_duration = df.watch_duration.quantile(quantile)
    return df[df.watch_duration <= qant_duration]


def _filter_streamers_with_few_views(df: pd.DataFrame, n_views: int = 3) -> pd.DataFrame:
    logging.info("Filtering streamers with few views")
    few_view_streamers = df.streamer_uname.value_counts().where(lambda x: x <= n_views).dropna().index
    return df[~df.streamer_uname.isin(few_view_streamers)].copy()


def _filter_viewers_with_few_views(df: pd.DataFrame, n_views: int = 3) -> pd.DataFrame:
    logging.info("Filtering viewers with few views")
    few_view_viewers = df.groupby('user_id').size().sort_values().where(lambda x: x <= n_views).dropna().index
    return df[~df.user_id.isin(few_view_viewers)].copy()


def _process_user(sample_data: pd.DataFrame, user_id: int, test_size: int=1) -> tuple[pd.DataFrame, pd.DataFrame]:
    u_df = sample_data[sample_data.user_id == user_id].sort_values("time_start")
    u_train = u_df.iloc[:-test_size, :].copy()
    u_test = u_df.iloc[-test_size:, :].copy()
    train_streamers = set(u_train.streamer_uname.unique())
    test_streamers = set(u_test.streamer_uname.unique()) # just one streamer, really
    prop_new_in_test = int(len(test_streamers.difference(train_streamers)) > 0)
    # was the last view an exploration?
    u_test.loc[:, 'is_exploration'] = prop_new_in_test
    # how exploratory the user is overall?
    u_train['exploration_coeff'] = len(train_streamers) / len(u_train)
    return u_train, u_test






