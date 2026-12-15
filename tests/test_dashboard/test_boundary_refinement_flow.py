# Licence: BSD-3-Clause
"""When the dashboard chooses whether to refine the predicted bounds."""
import types

import pandas as pd

from dashboard.controler.base import Controler


class FakeAnnotator:
    refinement_window = None

    def __init__(self):
        self.calls = []

    def fit(self, corpus):
        self.calls.append("fit")
        self.refinement_window = None

    def predict(self, corpus, return_raw=False):
        self.calls.append("predict")
        return "predictions"

    def tune_refinement(self, train_corpus, predictions):
        self.calls.append("tune")
        self.refinement_window = 0.1
        return "refined " + predictions


class FakeCorpus:
    dataset = pd.DataFrame({"train": [True, False]})

    def __getitem__(self, item):
        return self


def _controler():
    annotator = FakeAnnotator()
    ctl = types.SimpleNamespace(
        annotators=["syn-esn"], _annotators={"syn-esn": annotator},
        corpus=FakeCorpus(), _pred_corpora=dict(train={}, test={}),
    )
    for name in ("train", "annotate", "annotate_syn"):
        setattr(ctl, name, getattr(Controler, name).__get__(ctl))
    return ctl, annotator


def test_tuned_on_the_train_predictions_before_the_test_set():
    ctl, annotator = _controler()
    ctl.annotate_syn()
    assert annotator.calls == ["predict", "tune", "predict"]
    assert ctl._pred_corpora["train"]["syn-esn"] == "refined predictions"


def test_the_export_keeps_the_choice():
    ctl, annotator = _controler()
    ctl.annotate_syn()
    ctl.train("syn-esn", export=True)
    assert annotator.refinement_window == 0.1

    ctl.train("syn-esn")
    assert annotator.refinement_window is None
