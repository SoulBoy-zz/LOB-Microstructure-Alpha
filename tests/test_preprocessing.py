"""Regression check for the packaged checkpoint and trailing-window preprocessing."""

import unittest

import numpy as np
import torch

from deployment.Predictor import Predictor
from scripts.quickstart_demo import generate_synthetic_lob_session
from src.features import _clean_feature_array, add_engineered_features, normalize_window


class PreprocessingTest(unittest.TestCase):
    def test_complete_and_missing_quotes_match_training(self):
        predictor = Predictor()
        clean = generate_synthetic_lob_session(n_ticks=125)
        gaps = clean.copy()
        # A gap at the start of the trailing 100 rows needs history from before the slice.
        gaps.loc[25:30, "ask1"] = np.nan
        gaps.loc[55, "bsize1"] = np.nan
        windows = [clean, gaps]
        expected = []
        for window in windows:
            columns = _clean_feature_array(add_engineered_features(window), predictor.feature_cols)
            expected.append(normalize_window(columns[-predictor.seq_len :], predictor.normalize))

        expected = np.stack(expected)
        np.testing.assert_allclose(predictor._prepare_batch(windows), expected, atol=1e-4, rtol=1e-4)
        with torch.inference_mode():
            logits = predictor.model(torch.from_numpy(expected).to(predictor.device))
            probabilities = logits.softmax(dim=1).cpu().numpy()
        np.testing.assert_allclose(predictor.predict_proba(windows), probabilities, atol=1e-5, rtol=1e-4)
