# Author: Axel Arnaud
# Licence: BSD-3-Clause
# Copyright: Axel Arnaud
import logging
import os
from pathlib import Path
from typing import List, Optional

import attr
import panel as pn

from canapy.utils import as_path
from .controler import Controler
from .view.train.train_dash import TrainDashboard
from .view.eval.eval_dash import EvalDashboard
from .view.export.export_dash import ExportDashboard
from .view.helpers import Registry
from .view.theme import restore_theme
from .view.preprocess.preprocess_dash import PreprocessDashboard
from .view.home.home_dash import HomeDashboard
from .view.annotate.annotate_dash import AnnotateDashboard
from .view.loaddata.load_data_dash import LoadDataDashboard
from .view.settings.settings_dash import SettingsDashboard

MAX_SAMPLE_DISPLAY = 10
logger = logging.getLogger("canapy-dashboard")

@attr.define
class CanapyDashboard(pn.viewable.Viewer):
    annots_directory: Optional[Path] = attr.field(default=None, converter=as_path)
    audio_directory: Optional[Path] = attr.field(default=None, converter=as_path)
    output_directory: Optional[Path] = attr.field(default=None, converter=as_path)
    spec_directory: Optional[Path] = attr.field(default=None, converter=as_path)
    config_path: Optional[Path] = attr.field(default=None, converter=as_path)
    working_directory: Optional[Path] = attr.field(default=None, converter=as_path)
    model_path: Optional[Path] = attr.field(default=None, converter=as_path)
    port: Optional[int] = attr.field(default=None)
    annot_format: str = attr.field(default="marron1csv")
    audio_ext: str = attr.field(default=".wav")
    annotators: List = attr.field(default=["syn-esn", "nsyn-esn", "ensemble"])

    def __attrs_post_init__(self):
        if self.output_directory is None and self.working_directory is not None:
            self.output_directory = Path(self.working_directory) / "canapy_output"
        elif self.output_directory is None:
            self.output_directory = Path.cwd() / "canapy_output"

        self.spec_directory = (
            self.output_directory / "spectrograms"
            if self.spec_directory is None
            else self.spec_directory
        )

        self.controler = Controler(
            annots_directory=self.annots_directory,
            audio_directory=self.audio_directory,
            output_directory=self.output_directory,
            spec_directory=self.spec_directory,
            config_path=self.config_path,
            working_directory=self.working_directory,
            model_root=self.model_path,
            dashboard=self,
            annot_format=self.annot_format,
            audio_ext=self.audio_ext,
            annotators=self.annotators,
        )

        self.views = {
            "preprocess": PreprocessDashboard,
            "train": TrainDashboard,
            "eval": EvalDashboard,
            "export": ExportDashboard,
            "home": HomeDashboard,
            "annotate": AnnotateDashboard,
            "loaddata": LoadDataDashboard,
            "settings": SettingsDashboard,
        }

        self.subdash = None
        self._kept_views = {}
        self.current_view = pn.Row(
            pn.Spacer(sizing_mode="stretch_both"), sizing_mode="stretch_both"
        )
        self.switch_panel()

    def __panel__(self):
        restore_theme()
        return self.current_view

    def switch_panel(self):
        Registry.clean_all()
        self.subdash = self._view_for(self.controler.step)
        self.current_view[0] = self.subdash.layout

        if self.controler.step == "export" and not self.controler.export_done:
            self.subdash.begin()

    def _view_for(self, step):
        """Build the page, or reuse it when nothing it was built from changed.

        Only views defining ``dependencies(controler)`` are kept.
        """
        view_cls = self.views[step]
        if not hasattr(view_cls, "dependencies"):
            return view_cls(self)
        deps = view_cls.dependencies(self.controler)
        cached = self._kept_views.get(step)
        if cached is not None and cached[0] == deps:
            cached[1].refresh()
            return cached[1]
        view = view_cls(self)
        self._kept_views[step] = (deps, view)
        return view

    def switch_to_load_data(self):
        self.controler._step = "loaddata"
        self.switch_panel()

    def switch_to_home(self):
        self.controler._step = "home"
        self.switch_panel()

    def show(self, **kwargs):
        logger.info("Starting server...")
        # Run the server in the main thread (blocking) rather than threaded=True.
        # (a function: it is called in each browser session, which restore_theme needs)
        pn.serve(self.__panel__, title="Canapy", port=self.port, threaded=False, show=True)

    def stop(self):
        logger.info("Server shut down.")
        os._exit(0)
