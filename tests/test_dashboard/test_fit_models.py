# Licence: BSD-3-Clause
"""Choosing which models the Fit page trains."""
import types

import pytest

from dashboard.controler.base import Controler
from dashboard.view.train.train_dash import AnnotatorDashboard, TrainerDashboard

ALL = ["syn-esn", "nsyn-esn", "ensemble"]


def _controler(annotators=ALL, fit_models=("syn-esn", "nsyn-esn")):
    calls = []
    ctl = types.SimpleNamespace(
        annotators=list(annotators),
        _annotators={name: object() for name in annotators},
        fit_models=list(fit_models),
        _iter=1, _came_from_eval=False, _config_display_name=None,
        calls=calls,
    )
    for name in ("train_syn", "train_nsyn", "annotate_syn", "annotate_nsyn",
                 "annotate_ensemble"):
        setattr(ctl, name, lambda name=name: calls.append(name))
    ctl.fittable_models = Controler.fittable_models.fget(ctl)
    for name in ("models_to_fit", "fits_ensemble"):
        setattr(ctl, name, getattr(Controler, name).__get__(ctl))
    return ctl


def _page(ctl):
    parent = types.SimpleNamespace(controler=ctl,
                                   sidebar=types.SimpleNamespace(enable_next=lambda: None))
    parent.traindash = TrainerDashboard(parent)
    parent.annotdash = AnnotatorDashboard(parent)
    return parent.traindash


@pytest.mark.parametrize("chosen, expected", [
    (["syn-esn", "nsyn-esn"],
     ["train_syn", "train_nsyn", "annotate_syn", "annotate_nsyn", "annotate_ensemble"]),
    (["syn-esn"], ["train_syn", "annotate_syn"]),
    (["nsyn-esn"], ["train_nsyn", "annotate_nsyn"]),
])
def test_only_the_chosen_models_run(chosen, expected):
    ctl = _controler()
    page = _page(ctl)
    page.models_select.value = chosen

    page.on_click_train(None)

    assert ctl.calls == expected
    assert page.models_select.disabled


def test_both_models_are_trained_by_default():
    ctl = _controler()
    ctl.fit_models = Controler(dashboard=None).fit_models
    assert _page(ctl).models_select.value == ["syn-esn", "nsyn-esn"]


def test_the_choice_reaches_the_controler_and_survives_a_new_page():
    ctl = _controler()
    _page(ctl).models_select.value = ["nsyn-esn"]
    assert ctl.fit_models == ["nsyn-esn"]
    assert _page(ctl).models_select.value == ["nsyn-esn"]


def test_nothing_chosen_disables_training():
    ctl = _controler()
    page = _page(ctl)
    page.models_select.value = []

    assert page.train_btn.disabled
    page.on_click_train(None)
    assert ctl.calls == []

    page.models_select.value = ["syn-esn"]
    assert not page.train_btn.disabled


def test_left_out_stages_say_so():
    page = _page(_controler(fit_models=["syn-esn"]))
    assert "Skipped" in page.nsyn_train_status.object
    assert "Skipped" in page.ens_annot_status.object
    assert "Idle" in page.syn_train_status.object


def test_a_session_without_nsyn_offers_no_choice():
    ctl = _controler(annotators=["syn-esn"])
    page = _page(ctl)

    assert not page.models_row.visible
    page.on_click_train(None)
    assert ctl.calls == ["train_syn", "annotate_syn"]
