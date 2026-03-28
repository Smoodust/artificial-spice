import polars as pl
from datetime import timedelta
from typing import Optional, Union, Iterator, Tuple, List

class ExpandingWindowCV:
    """
    Time series cross‑validator with a fixed validation window.

    For each fold, training = all data before cut_point (optionally minus a gap),
    and validation = [cut_point, cut_point + window_size).

    Parameters
    ----------
    df : pl.DataFrame or pl.LazyFrame
        Input data.
    datetime_col : str
        Name of the datetime column.
    window_size : timedelta
        Length of the validation window.
    n_folds : int, optional
        Number of folds. If None, all possible folds (with non‑empty training) are used.
    start_date : Optional[pl.datetime], default=None
        First cut point when direction='forward'. If None, the earliest date is used,
        but will be adjusted to avoid empty training.
    gap : timedelta, default=timedelta(0)
        Gap between the training set and the validation window.
        Training set contains data < cut_point - gap.
    direction : {'forward', 'backward'}, default='forward'
        - 'forward': cut points increase; training set expands (first fold may be empty).
        - 'backward': cut points decrease; training set shrinks (first fold is the largest).
    lazy : bool, default=False
        If True, yield LazyFrames instead of DataFrames.
    """
    def __init__(
        self,
        df: Union[pl.DataFrame, pl.LazyFrame],
        datetime_col: str,
        window_size: timedelta,
        n_folds: Optional[int] = None,
        start_date: Optional[pl.datetime] = None,
        gap: timedelta = timedelta(0),
        direction: str = 'forward',
        lazy: bool = False,
    ):
        self.df = df
        self.datetime_col = datetime_col
        self.window_size = window_size
        self.n_folds = n_folds
        self.gap = gap
        self.direction = direction
        self.lazy = lazy

        # Collect once to compute cut points and check data
        if isinstance(self.df, pl.LazyFrame):
            self._eager_df = self.df.collect()
        else:
            self._eager_df = self.df

        self._eager_df = self._eager_df.sort(self.datetime_col)

        # Compute cut points
        self.cut_points = self._compute_cut_points(start_date)

    def _compute_cut_points(self, start_date: Optional[pl.datetime]) -> List[pl.datetime]:
        min_date = self._eager_df[self.datetime_col].min()
        max_date = self._eager_df[self.datetime_col].max()

        if self.direction == 'forward':
            # Forward: cut points increase, training set expands
            if start_date is None:
                start_date = min_date
            else:
                start_date = max(start_date, min_date)

            cut_points = []
            current = start_date
            while True:
                # Stop if we exceed data or if we have enough folds
                if current + self.window_size > max_date:
                    break
                # Skip if training would be empty
                if self._has_training_data(current):
                    cut_points.append(current)
                if self.n_folds is not None and len(cut_points) == self.n_folds:
                    break
                current += (self.window_size + self.gap)

            if not cut_points:
                raise ValueError("No valid cut points found (training would be empty for all).")
            if self.n_folds is not None and len(cut_points) < self.n_folds:
                print(f"Warning: Only {len(cut_points)} folds available (requested {self.n_folds}).")

        else:  # backward
            # Backward: cut points decrease, training set shrinks
            # Start from the latest possible cut point such that validation fits
            last_cut = max_date - self.window_size
            cut_points = []
            current = last_cut
            while True:
                # Stop if we go too early or have enough folds
                if current < min_date:
                    break
                if self._has_training_data(current):
                    cut_points.append(current)
                if self.n_folds is not None and len(cut_points) == self.n_folds:
                    break
                current -= (self.window_size + self.gap)

            if not cut_points:
                raise ValueError("No valid cut points found (training would be empty for all).")
            if self.n_folds is not None and len(cut_points) < self.n_folds:
                print(f"Warning: Only {len(cut_points)} folds available (requested {self.n_folds}).")

        return cut_points

    def _has_training_data(self, cut_point: pl.datetime) -> bool:
        """Check if there is at least one row with datetime < cut_point - gap."""
        bound = cut_point - self.gap
        return self._eager_df.filter(pl.col(self.datetime_col) < bound).height > 0

    def split(self) -> Iterator[Tuple[Union[pl.DataFrame, pl.LazyFrame], ...]]:
        """
        Generate (train, val) pairs for each fold.

        Yields:
            Tuple[DataFrame/LazyFrame, DataFrame/LazyFrame]
        """
        for cut in self.cut_points:
            train_mask = pl.col(self.datetime_col) < (cut - self.gap)
            val_mask = (pl.col(self.datetime_col) >= cut) & (pl.col(self.datetime_col) < cut + self.window_size)

            if self.lazy:
                lf = self.df if isinstance(self.df, pl.LazyFrame) else self.df.lazy()
                train = lf.filter(train_mask)
                val = lf.filter(val_mask)
            else:
                train = self._eager_df.filter(train_mask)
                val = self._eager_df.filter(val_mask)

            yield train, val

    def __iter__(self):
        return self.split()
