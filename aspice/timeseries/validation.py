import polars as pl
from datetime import timedelta
from typing import Optional, Union, Iterator, Tuple

class ExpandingWindowCV:
    """
    Expanding window time series cross‑validator for Polars DataFrames.

    For each fold i, the training set consists of all data before cut_point_i,
    and the validation set is the fixed‑length window starting at cut_point_i.

    Parameters
    ----------
    df : pl.DataFrame or pl.LazyFrame
        The input data.
    datetime_col : str
        Name of the column containing the datetime/timestamp.
    window_size : timedelta
        Length of the validation window.
    n_folds : int
        Number of folds (validation windows) to generate.
    start_date : Optional[datetime], default=None
        Start date of the first validation window.
        If None, the first cut point is set to the earliest date in the data.
    gap : timedelta, default=timedelta(0)
        Gap between the end of the training set and the start of the validation window.
        Training set includes data < cut_point - gap.
    lazy : bool, default=False
        If True, yield LazyFrames instead of DataFrames.
    """
    def __init__(
        self,
        df: Union[pl.DataFrame, pl.LazyFrame],
        datetime_col: str,
        window_size: timedelta,
        n_folds: int,
        start_date: Optional[pl.datetime] = None,
        gap: timedelta = timedelta(0),
        lazy: bool = False,
    ):
        # Ensure we have a DataFrame (or LazyFrame) and sort by time
        self.df = df
        self.datetime_col = datetime_col
        self.window_size = window_size
        self.n_folds = n_folds
        self.gap = gap
        self.lazy = lazy

        # If LazyFrame is given, collect it once to compute cut points
        if isinstance(self.df, pl.LazyFrame):
            self._eager_df = self.df.collect()
        else:
            self._eager_df = self.df

        # Ensure datetime column exists and is sorted
        self._eager_df = self._eager_df.sort(self.datetime_col)

        # Compute cut points
        self.cut_points = self._compute_cut_points(start_date)

    def _compute_cut_points(self, start_date: Optional[pl.datetime]) -> list:
        """Compute the list of cut points (start of each validation window)."""
        # Determine the earliest date in the data
        min_date = self._eager_df[self.datetime_col].min()
        if min_date is None:
            raise ValueError("DataFrame is empty")

        # If no start date given, start at the earliest date
        if start_date is None:
            start_date = min_date

        cut_points = []
        for i in range(self.n_folds):
            cut = start_date + i * (self.window_size + self.gap)
            cut_points.append(cut)

        # Optional: verify that all cut points are within data range
        max_date = self._eager_df[self.datetime_col].max()
        if any(cp > max_date for cp in cut_points):
            raise ValueError("Some cut points exceed the last date in the data")

        return cut_points

    def split(self) -> Iterator[Tuple[Union[pl.DataFrame, pl.LazyFrame], ...]]:
        """
        Generate (train, val) pairs for each fold.

        Yields:
            Tuple[DataFrame/LazyFrame, DataFrame/LazyFrame]
        """
        for cut in self.cut_points:
            # Training: all data before (cut - gap)
            train_mask = pl.col(self.datetime_col) < (cut - self.gap)
            # Validation: data in [cut, cut + window_size)
            val_mask = (pl.col(self.datetime_col) >= cut) & (pl.col(self.datetime_col) < cut + self.window_size)

            if self.lazy:
                # Work with lazy frames
                lf = self.df if isinstance(self.df, pl.LazyFrame) else self.df.lazy()
                train = lf.filter(train_mask)
                val = lf.filter(val_mask)
            else:
                # Work with eager frames
                train = self._eager_df.filter(train_mask)
                val = self._eager_df.filter(val_mask)

            yield train, val

    def __iter__(self):
        return self.split()
