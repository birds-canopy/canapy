# Author: Nathan Trouvain at 10/07/2023 <nathan.trouvain<at>inria.fr>
# Licence: BSD-3-Clause
# Copyright: Nathan Trouvain
import logging
import shutil
from pathlib import Path
from typing import Dict, Optional, List, Mapping
from collections import defaultdict, OrderedDict
import os
import attr
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import panel

from canapy.corpus import Corpus
from canapy.annotator import get_annotator, get_annotator_names, Annotator
from canapy.correction import (
    Corrector, apply_bounds_plan, match_annotation, plan_bounds,
)
from canapy.metrics import (
    sklearn_confusion_matrix,
    sklearn_classification_report,
    segment_error_rate,
    frame_error_rate,
    compute_sklearn_metrics,
)
from canapy.plots import plot_segment_melspectrogram
from canapy.utils import as_path
from canapy.annotator.commons.postprocess import extract_vocab
from canapy.transforms.commons.training import split_train_test, encode_labels
from canapy.utils.tempstorage import close_tempfiles
from canapy.transforms.commons.annots import sort_annotations, merge_labels, tag_silences, remove_short_labels
from canapy.transforms.commons.audio import compute_mfcc
from canapy.segmentation import segmentation_params, to_syllable_level
from .segments import fetch_misclassified_samples
from .corpusutils import mark_whole_corpus_as_train, query_split
from canapy.optimization import optimize_hyperparameters_isolated

logger = logging.getLogger("canapy")


def _sort_annotators(annotators: List):
    if "ensemble" in annotators:
        annotators.remove("ensemble")
        sorted_annots = ["ensemble"]
    else:
        sorted_annots = []
    sorted_annots = annotators.copy() + sorted_annots
    return sorted_annots


# the models the Fit page can train; the ensemble votes over both
FIT_MODELS = ("syn-esn", "nsyn-esn")

VALID_STEPS = {"home", "preprocess", "train", "eval", "export", "annotate", "loaddata", "settings"}

# how many repertoire samples stay in memory. Each holds a matplotlib figure
# and two audio arrays, so this caps what paging through a class retains.
REPERTOIRE_CACHE_SAMPLES = 120

# rebuilt from the annotations at training time, so a correction invalidates
# them. `syn_mfcc` is not here: it is per file and does not depend on labels.
TRAINING_DERIVED_RESOURCES = (
    "dataset", "balanced_dataset", "balanced_dataset-train", "mfcc_dataset",
)

# Read-only config/ directory shipped inside the package (presets + defaults).
# Used as a fallback when no working directory has been selected (e.g. headless CLI).
_PACKAGE_CONFIG_DIR = Path(__file__).resolve().parents[2] / "config"


def next_versioned_dir(parent: Path, base_name: str) -> Path:
    """Return the first non-existing directory among ``base_name``, ``base_name_2``,
    ``base_name_3``… inside ``parent``. Used to keep successive runs from mixing
    (e.g. canapy_opt / canapy_opt_2, canapy_output / canapy_output_2)."""
    parent = Path(parent)
    candidate = parent / base_name
    if not candidate.exists():
        return candidate
    n = 2
    while (parent / f"{base_name}_{n}").exists():
        n += 1
    return parent / f"{base_name}_{n}"


@attr.define
class Controler:
    dashboard: panel.viewable.Viewer = attr.field()
    annot_format: str = attr.field(default="marron1csv")
    audio_ext: str = attr.field(default=".wav")
    annotators: List[str] = attr.field(default=["syn-esn", "nsyn-esn", "ensemble"], converter=list)
    annots_directory: Optional[Path] = attr.field(default=None, converter=as_path)
    audio_directory: Optional[Path] = attr.field(default=None, converter=as_path)
    output_directory: Optional[Path] = attr.field(default=None, converter=as_path)
    spec_directory: Optional[Path] = attr.field(default=None, converter=as_path)
    config_path: Optional[Path] = attr.field(default=None, converter=as_path)
    working_directory: Optional[Path] = attr.field(default=None, converter=as_path)

    corpus: Optional[Corpus] = attr.field(default=None)
    config: Optional[Mapping] = attr.field(default=None)
    model_root: Optional[Path] = attr.field(default=None)
    home_path: Optional[str] = attr.field(default=None)
    preprocess_done: Optional[bool] = attr.field(default=False)
    corrector: Optional[Corrector] = attr.field(default=None)
    _iter: Optional[int] = attr.field(alias="_iter", default=1)
    _step: Optional[str] = attr.field(alias="_step", default="train")
    _is_ready: bool = attr.field(default=False, init=False)
    _annotators: Optional[Dict[str, Annotator]] = attr.field(
        alias="_annotators", default=dict()
    )
    _pred_corpora: Optional[Dict[str, Dict]] = attr.field(
        alias="_pred_corpora", default=dict()
    )
    _metrics_store: Optional[Dict[str, Dict]] = attr.field(
        alias="_metrics_store", default=dict()
    )
    _correction_store: Optional[Dict] = attr.field(
        alias="_correction_store", default=dict()
    )
    _classes: Optional[List[str]] = attr.field(alias="_classes", default=None)
    _external_accum: Optional[Dict[str, Corpus]] = attr.field(factory=dict, init=False)
    _external_vocab: Optional[List[str]] = attr.field(default=None, init=False)
    _repertoire_cache: Dict = attr.field(factory=OrderedDict, init=False)
    _settings_return_step: Optional[str] = attr.field(alias="_settings_return_step", default="home")
    fit_done: bool = attr.field(default=False)
    eval_done: bool = attr.field(default=False)
    export_done: bool = attr.field(default=False)
    _original_audio_directory: Optional[Path] = attr.field(alias="_original_audio_directory", default=None)
    _original_annots_directory: Optional[Path] = attr.field(alias="_original_annots_directory", default=None)
    _came_from_eval: bool = attr.field(alias="_came_from_eval", default=False)
    _came_from_eval_export: bool = attr.field(alias="_came_from_eval_export", default=False)
    _audio_params_dirty: bool = attr.field(alias="_audio_params_dirty", default=False)
    _training_params_dirty: bool = attr.field(alias="_training_params_dirty", default=False)
    # rate the audio is loaded at, whatever the rate a preset was tuned on
    files_sampling_rate: Optional[int] = attr.field(default=None)
    _settings_dirty: bool = attr.field(alias="_settings_dirty", default=False)
    _config_display_name: Optional[str] = attr.field(alias="_config_display_name", default=None)
    opt_parallel: bool = attr.field(default=True)
    fit_models: List[str] = attr.field(factory=lambda: list(FIT_MODELS))
    opt_max_percentage: float = attr.field(default=1)
    opt_n_jobs: int = attr.field(default=os.cpu_count() or 8)
    opt_max_evals: int = attr.field(default=100)
    opt_hp_val_ratio: float = attr.field(default=0.2)
    opt_seed: int = attr.field(default=42)
    min_class_count: int = attr.field(default=10)
    _opt_pgid: Optional[int] = attr.field(default=None, init=False)

    def __attrs_post_init__(self):
        # A working directory may be provided up-front (deduced from CLI args).
        # In that case, prepare its config/ folder immediately so presets and
        # exported configs are read/written from there rather than site-packages.
        if self.working_directory is not None:
            self.working_directory = Path(self.working_directory).expanduser().resolve()
            try:
                self.working_directory.mkdir(parents=True, exist_ok=True)
                self._sync_working_config()
            except OSError as e:
                logger.warning(f"Could not initialize working directory config: {e}")

        if (
            self.audio_directory is None
            or self.annots_directory is None
            or self.output_directory is None
            or self.spec_directory is None
        ):
            self.annotators = _sort_annotators(self.annotators)
            self._step = "home"
            self._is_ready = False
            return

        # config_path is always a file (TOML/YAML); model_root is always a directory.
        config_path = Path(self.config_path) if self.config_path is not None else None
        if config_path is not None and not config_path.is_file():
            raise ValueError(f"Invalid -c value: expected a config file, got: {config_path}")

        self.corpus = Corpus.from_directory(
            audio_directory=self.audio_directory,
            spec_directory=self.spec_directory,
            annots_directory=self.annots_directory,
            config_path=config_path,
            annot_format=self.annot_format,
            audio_ext=self.audio_ext,
        )
        self.config = self.corpus.config

        self.corrector = Corrector(
            self.output_directory / "checkpoints",
            [{"class": dict(), "annot": dict()}],
        )

        self.home_path = None
        self.preprocess_done = False
        self._iter = 1
        self._step = "home"
        self._external_accum = {}
        self._external_vocab = None
        self._settings_return_step = "home"

        self.annotators = _sort_annotators(self.annotators)

        self.initialize_output()
        self.initialize_models()
        self.initialize_annots()

        self.corpus = split_train_test(self.corpus, redo=True)
        self.compute_classes()
        self._is_ready = True

    @property
    def iter(self):
        return self._iter

    @property
    def step(self):
        return self._step

    @property
    def metrics(self):
        return {k: v for k, v in self._metrics_store.items() if k in ["train", "test"]}

    @property
    def misclassified_segments(self):
        return self._metrics_store["misclass"]

    @property
    def classes(self):
        return self._classes

    @property
    def is_ready(self) -> bool:
        return self._is_ready

    @property
    def working_directory_set(self) -> bool:
        """True once the user has chosen (or the CLI has deduced) a working directory."""
        return self.working_directory is not None

    @property
    def base_dir(self) -> Path:
        """Directory file/folder pickers should open in by default: the working
        directory once chosen, otherwise the launch directory."""
        return self.working_directory if self.working_directory is not None else Path.cwd()

    @property
    def config_dir(self) -> Path:
        """Directory holding presets and user-exported configs.

        Points to ``<working_directory>/config`` once a working directory is set,
        otherwise falls back to the read-only ``config/`` shipped in the package
        (used by the headless CLI which has no working directory).
        """
        if self.working_directory is not None:
            return self.working_directory / "config"
        return _PACKAGE_CONFIG_DIR

    def _sync_working_config(self):
        """Populate ``<working_directory>/config`` from the package.

        Presets are always refreshed from the shipped package (so version updates
        propagate), while ``user/`` (the user's exported configs) is created if
        missing but never overwritten.
        """
        dst = self.working_directory / "config"

        # If the chosen working directory IS the package root (its config/ is the
        # package's own config/), there is nothing to copy. Presets already are there
        if dst.resolve() == _PACKAGE_CONFIG_DIR.resolve():
            (dst / "user").mkdir(parents=True, exist_ok=True)
            return

        (dst / "user").mkdir(parents=True, exist_ok=True)

        src_presets = _PACKAGE_CONFIG_DIR / "presets"
        if src_presets.is_dir():
            dst_presets = dst / "presets"
            dst_presets.mkdir(parents=True, exist_ok=True)
            for f in src_presets.iterdir():
                if not f.is_file():
                    continue
                target = dst_presets / f.name
                # Guard against copying a file onto itself.
                if target.exists() and target.resolve() == f.resolve():
                    continue
                shutil.copy2(f, target)

    def set_working_directory(self, path):
        """Select the working directory and prepare its config/ folder.

        Called from the Home page once the user validates a directory. Also sets a
        default output directory (``<working_directory>/output``) when none is set.
        """
        path = Path(path).expanduser().resolve()
        path.mkdir(parents=True, exist_ok=True)
        self.working_directory = path
        self._sync_working_config()
        # Before any dataset is loaded, the output directory is only a placeholder
        # default, so point it inside the freshly chosen working directory. Once data
        # is loaded, the user output choice is left untouched.
        if not self.is_ready:
            self.output_directory = path / "canapy_output"
            self.spec_directory = self.output_directory / "spectrograms"
        logger.info(f"Working directory set to {path}")

    def go_settings(self):
        self._settings_return_step = self._step
        self._step = "settings"
        self.dashboard.switch_panel()

    def leave_settings(self):
        if getattr(self, "_audio_params_dirty", False):
            self._clear_audio_cache()
            self._audio_params_dirty = False
        if getattr(self, "_training_params_dirty", False):
            self._clear_training_cache()
        self._step = self._settings_return_step
        self.dashboard.switch_panel()

    def initialize_models(self):
        for name in self.annotators:
            try:
                annot_cls = get_annotator(name)
                annot_obj = annot_cls(self.config)
                self._annotators[name] = annot_obj

                if name == "ensemble":
                    annot_obj.fit(self.corpus)

            except KeyError:
                logger.warning(
                    f"Annotator model '{name}' not found in registry. Skipping."
                )

        if len(self._annotators) == 0:
            logger.error(
                f"No Annotator provided! All requested Annotator models "
                f"({self.annotators}) are probably invalid, or the list is"
                f" empty. Valid annotators are: {get_annotator_names()}."
            )

    def initialize_output(self, output=None):
        try:
            self.output_directory.mkdir(parents=True, exist_ok=True)
            self._cleanup_trimmed_dirs()
        except OSError as e:
            logger.critical(e)

        try:
            (self.output_directory / "spectrograms").mkdir(parents=True, exist_ok=True)

            logger.info(
                f"All results will be stored in {self.output_directory}. "
                f"Audio transformations (spectrograms, MFCC...) will be "
                f"stored in "
                f"{self.output_directory / 'spectrograms'}."
            )
        except OSError as e:
            logger.critical(e)

    def initialize_annots(self):
        self._pred_corpora = dict(all=dict(), train=dict(), test=dict())
        logger.info("Annotators predictions (re)initialized.")
        self._metrics_store = dict(
            all=defaultdict(dict), train=defaultdict(dict), test=defaultdict(dict)
        )
        logger.info("Metrics and scores (re)initialized.")
        self._correction_store = dict({"class": dict(), "annot": dict(), "bounds": dict()})
        logger.info("Current corrections (re)initialized.")

    def next_iter(self):
        self.initialize_models()
        self.initialize_annots()

        self.corpus = split_train_test(self.corpus, redo=True)

        self._iter += 1
        self.fit_done = False
        self.eval_done = False
        self.export_done = False
        logger.info(f"Current training iteration : {self.iter}")

    def checkpoint(self):
        try:
            ckpt_dir = self.output_directory / "model" / "checkpoints" / str(self.iter)
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            for name, model in self._annotators.items():
                model.to_disk(ckpt_dir / name)
                logger.info(f"Annotator checkpoint created at {ckpt_dir / name}.")
        except OSError as e:
            logger.critical("Failed to create checkpoint.")
            logger.critical(e)

    def upload_corrections(self, corrections, target):
        self._correction_store[target].update(corrections)
        logger.info(f"Uploaded corrections {target}: {corrections} to store.")

    def _compute_original_silence_ratio(self):
        """Return silence ratio of the original (pre-trim) corpus, or current corpus if never trimmed."""
        if self._original_audio_directory is None:
            return self._compute_silence_ratio()
        config_path = Path(self.config_path) if self.config_path is not None else None
        orig_corpus = Corpus.from_directory(
            audio_directory=self._original_audio_directory,
            spec_directory=self.spec_directory,
            annots_directory=self._original_annots_directory,
            config_path=config_path,
            annot_format=self.annot_format,
            audio_ext=self.audio_ext,
        )
        df = orig_corpus.dataset.copy()
        silence_tag = self.config.transforms.annots.silence_tag
        df["_duration"] = df["offset_s"] - df["onset_s"]
        sil_duration = df.loc[df["label"] == silence_tag, "_duration"].sum()
        df_sorted = df.sort_values(["notated_path", "onset_s"])
        prev_offset = df_sorted.groupby("notated_path")["offset_s"].shift(fill_value=0.0)
        gap_duration = (df_sorted["onset_s"] - prev_offset).clip(lower=0).sum()
        total_sil = sil_duration + gap_duration
        total_dur = df["_duration"].sum() + gap_duration
        ratio = total_sil / total_dur if total_dur > 0 else 0.0
        return ratio, f"{ratio * 100:.1f}%"

    def _compute_silence_ratio(self):
        """Return (ratio, pct_str) of silence (explicit SIL + implicit gaps) in current corpus."""
        df = self.corpus.dataset.copy()
        silence_tag = self.config.transforms.annots.silence_tag
        df["_duration"] = df["offset_s"] - df["onset_s"]
        sil_duration = df.loc[df["label"] == silence_tag, "_duration"].sum()
        df_sorted = df.sort_values(["notated_path", "onset_s"])
        prev_offset = df_sorted.groupby("notated_path")["offset_s"].shift(fill_value=0.0)
        gap_duration = (df_sorted["onset_s"] - prev_offset).clip(lower=0).sum()
        total_sil = sil_duration + gap_duration
        total_dur = df["_duration"].sum() + gap_duration
        ratio = total_sil / total_dur if total_dur > 0 else 0.0
        return ratio, f"{ratio * 100:.1f}%"

    def check_silence_ratio(self, max_silence_ratio=0.2):
        """Show a warning notification if silence ratio exceeds threshold."""
        ratio, pct_str = self._compute_silence_ratio()
        if ratio > max_silence_ratio:
            panel.state.notifications.warning(
                f"High silence ratio detected ({pct_str} of total duration). "
                "Consider trimming silence before training.",
                duration=10000,
            )
            logger.warning(f"High silence ratio: {pct_str}")
        return ratio

    def shift_file_annotations(self, notated_path, shift):
        """Shift in time all the annotations of a file by ``shift`` seconds (annotations
        translated in time), kept within the audio: the annotations moved out of it are
        removed. The label corrections not saved yet of this file follow their segment.

        Returns the number of annotations of the file after the shift.
        """
        import soundfile as sf
        from canapy.correction import make_annot_key, match_annotation

        notated_path = str(notated_path)
        df = self.corpus.dataset.copy()
        rows = df["notated_path"].astype(str) == notated_path
        duration = sf.info(notated_path).duration
        df.loc[rows, "onset_s"] = (df.loc[rows, "onset_s"] + shift).clip(0.0, duration)
        df.loc[rows, "offset_s"] = (df.loc[rows, "offset_s"] + shift).clip(0.0, duration)
        time_precision = self.config.transforms.annots.time_precision
        removed = rows & ((df["offset_s"] - df["onset_s"]) < time_precision)
        df = df[~removed]

        # the label corrections of the file follow their segment (keyed by its onset)
        before = self.corpus.dataset
        annots = self._correction_store.get("annot", {})
        for key in list(annots):
            match = match_annotation(before, key, time_precision)
            if len(match) and str(before.loc[match[0], "notated_path"]) == notated_path:
                onset = float(before.loc[match[0], "onset_s"])
                new_key = make_annot_key(notated_path, min(max(onset + shift, 0.0), duration))
                annots[new_key] = annots.pop(key)

        self.corpus = self.corpus.clone_with_df(df.reset_index(drop=True))
        self._repertoire_cache.clear()
        self.compute_classes()
        n_left = int((df["notated_path"].astype(str) == notated_path).sum())
        logger.info(
            f"Annotations of {Path(notated_path).name} shifted by {shift:+.3f} s "
            f"({int(removed.sum())} moved out of the audio and removed, {n_left} left)."
        )
        return n_left

    def apply_live_corrections(self, corrections, target):
        self.upload_corrections(corrections, target)

        if target == "class":
            self.corpus.dataset['label'] = self.corpus.dataset['label'].replace(corrections)
            self.corpus = merge_labels(self.corpus)

        elif target == "annot":
            time_precision = self.config.transforms.annots.time_precision
            df = self.corpus.dataset
            misclass = self._metrics_store.get("misclass")
            unresolved = []
            for key, new_label in corrections.items():
                matches = match_annotation(df, key, time_precision)
                if len(matches):
                    df.loc[matches, 'label'] = new_label
                else:
                    unresolved.append(key)
                if misclass is not None:
                    m_matches = match_annotation(misclass, key, time_precision)
                    if len(m_matches):
                        misclass.loc[m_matches, 'label'] = new_label
            if unresolved:
                logger.warning(
                    f"{len(unresolved)} live annotation correction(s) could not be "
                    f"located in the current corpus and were skipped: {unresolved}"
                )

        elif target == "bounds":
            time_precision = self.config.transforms.annots.time_precision
            moves, dropped = plan_bounds(
                self.corpus.dataset, corrections, time_precision
            )
            self.corpus = self.corpus.clone_with_df(
                apply_bounds_plan(self.corpus.dataset, moves, dropped, time_precision)
            )
            # the eval page reads a copy of the gold rows, not a view of the
            # corpus, so it has to be told about the same move
            misclass = self._metrics_store.get("misclass")
            if misclass is not None and not misclass.empty:
                self._metrics_store["misclass"] = apply_bounds_plan(
                    misclass, moves, dropped, time_precision
                )

        self._drop_stale_training_resources()
        self.compute_classes()
        logger.info(f"Applied live corrections ({target}) and updated class registry.")

    def apply_corrections(self):
        class_corrections = self._correction_store["class"]
        annot_corrections = self._correction_store["annot"]
        bounds_corrections = self._correction_store.get("bounds", {})
        self.corpus = self.corrector.correct(
            self.corpus,
            class_corrections=class_corrections,
            annot_corrections=annot_corrections,
            bounds_corrections=bounds_corrections,
            checkpoint=True,
        )
        self._drop_stale_training_resources()
        logger.info(
            f"Applied corrections on {self.corpus}:"
            f"\nClass merge:\n{class_corrections}"
            f"\nAnnotation correction:\n{annot_corrections}"
            f"\nBounds correction:\n{bounds_corrections}"
        )

    def segment_syllables(self, group_syllables=None):
        """Move the session corpus from phrase-level to syllable-level annotation.

        Returns the annotation counts before and after. Raises AlreadySegmented
        if this has already been done.
        """
        section = self.config.data.setdefault("segmentation", {})
        if group_syllables is not None:
            section["group_syllables"] = bool(group_syllables)

        before = len(self.corpus.dataset)
        self.corpus = to_syllable_level(self.corpus)

        # without this the postprocessing would absorb the inter-syllable
        # silences and glue the syllables back into phrases
        min_syllable_duration = segmentation_params(self.config)["min_syllable_duration"]
        annots = self.config.data["transforms"]["annots"]
        annots["min_label_duration"] = min_syllable_duration
        annots["min_silence_duration"] = min_syllable_duration
        self.corpus.config = self.config

        self.clear_repertoire_cache()
        self.preprocess_done = False
        self.fit_done = False
        self.eval_done = False
        self.export_done = False
        self.compute_classes()

        after = len(self.corpus.dataset)
        logger.info(f"Corpus segmented into syllables: {before} -> {after} annotations.")
        return before, after

    def clean_corpus_pre_training(self):
        df = self.corpus.dataset.copy()
        silence_tag = self.config.transforms.annots.silence_tag

        # Remove under-represented classes (occurrence-based)
        counts = df[~df["label"].isin([silence_tag, "TRASH"])].groupby("label").size()
        classes_to_remove = counts[counts < self.min_class_count].index.tolist()

        if classes_to_remove:
            df.loc[df["label"].isin(classes_to_remove), "label"] = "TRASH"
            msg = f"Not enough samples for {classes_to_remove} (min. {self.min_class_count}): these classes have been relabeled as TRASH"
            panel.state.notifications.warning(msg, duration=10000)
            logger.warning(msg)

        self.corpus = self.corpus.clone_with_df(df)

    def export_corpus(self, output_dir=None):
        try:
            if hasattr(self, '_correction_store') and self._correction_store:
                self.apply_corrections()

            # When the user picks an explicit export directory, write there;
            # otherwise fall back to <output_directory>/corrected_annotations.
            if output_dir:
                export_dir = Path(output_dir)
            else:
                export_dir = self.output_directory / "corrected_annotations"
            export_dir.mkdir(parents=True, exist_ok=True)
            self.corpus.to_directory(str(export_dir))
            logger.info(f"Dataset exported to: {export_dir}")
        except OSError as e:
            logger.critical("Failed to create export directory for annotations:")
            logger.critical(e)
        except Exception as e:
            logger.critical(f"Failed to export corpus: {e}")
            raise

    def _clear_audio_cache(self):
        """Delete on-disk spectrograms and in-memory caches when audio params change.

        Also re-initializes the ESN models because input_scaling is a vector whose
        length depends on n_mfcc × len(audio_features) — changing either would cause
        a shape mismatch at fit time if the model is not rebuilt.
        """
        self.clear_repertoire_cache()
        self.preprocess_done = False
        self.fit_done = False
        self.eval_done = False
        self.export_done = False
        dirs_to_clear = set()
        if self.spec_directory:
            dirs_to_clear.add(Path(self.spec_directory))
        if self.corpus is not None and getattr(self.corpus, "spec_directory", None):
            dirs_to_clear.add(Path(self.corpus.spec_directory))
        for d in dirs_to_clear:
            if d.exists():
                for f in d.glob("*.npz"):
                    f.unlink(missing_ok=True)
        self.initialize_models()
        self.initialize_annots()
        logger.info("Audio cache cleared and models re-initialized after parameter change.")

    def _clear_training_cache(self):
        """Redo train/test split and invalidate trained models when training params change."""
        self.fit_done = False
        if self.corpus is not None:
            try:
                self.corpus = split_train_test(self.corpus, redo=True)
                logger.info("Train/test split redone after training parameter change.")
            except Exception as e:
                logger.warning(f"Could not redo train/test split: {e}")
        self._training_params_dirty = False

    def load_page(self, page_name: str):
        logger.info(f"Manual navigation request to: {page_name}")

        if page_name not in VALID_STEPS:
            logger.error(f"Unknown page: {page_name}")
            return

        if getattr(self, "_audio_params_dirty", False):
            self._clear_audio_cache()
            self._audio_params_dirty = False
        if getattr(self, "_training_params_dirty", False):
            self._clear_training_cache()

        if page_name == "preprocess":
            self._step = "preprocess"
            if self.home_path == "edit":
                self.compute_classes()
            self.check_silence_ratio()

        elif page_name == "home":
            self._step = "home"
            self.home_path = None

        else:
            self._step = page_name

        self.dashboard.switch_panel()

    def next_step(self, export=False):

        if self.step == "preprocess":
            if self.home_path == "edit":
                logger.info("Quick Edit mode: Applying corrections and exporting.")
                self.apply_corrections()
                self.export_corpus()

                self._step = "home"
                self.home_path = None
                self.dashboard.switch_panel()
                return

            self._step = "train"
            self.apply_corrections()
            self.clean_corpus_pre_training()
            self.compute_classes()
            self.preprocess_done = True
            logger.info('Setting current dashboard to "train".')

        if self.step == "train":
            if self.preprocess_done:
                logger.info("Preprocess was just completed.")
                logger.info("Preparing train/test split.")

                self.preprocess_done = False
                self.corpus = split_train_test(self.corpus, redo=True)

                self.dashboard.switch_panel()
                return

            self._step = "eval"
            self.get_metrics()
            self.eval_done = True
            logger.info('Setting current dashboard to "eval".')

        elif self.step == "eval" and not export:
            self._step = "train"
            self.checkpoint()
            self.apply_corrections()
            self.next_iter()
            logger.info("Setting current dashboard to 'train'.")

        elif export:
            self._step = "export"
            self.checkpoint()
            self.apply_corrections()
            self.next_iter()
            self.export_corpus()
            logger.info("Setting current dashboard to 'export'.")

        elif self.step == "home":
            if self.home_path == "preprocess":
                self._step = "preprocess"
            elif self.home_path == "annotate":
                self._step = "annotate"
            logger.info(f'Setting current dashboard to "{self._step}".')

        self.dashboard.switch_panel()

    def train(self, annotator_name, export=False, save=False):
        annotator = self._annotators[annotator_name]

        if export:
            logger.info("Preparing for exportation.")
            corpus = mark_whole_corpus_as_train(self.corpus)
            logger.info(f"Training Annotator '{annotator_name}'.")
            # same hyperparameters, more data: the choice made on the train set still holds
            refinement_window = annotator.refinement_window
            annotator.fit(corpus)
            annotator.refinement_window = refinement_window
            logger.info(f"Done!")
        else:
            annotator.fit(self.corpus)

        if save:
            try:
                (self.output_directory / "model" / "exported_models").mkdir(parents=True, exist_ok=True)
                annotator.to_disk(self.output_directory / "model" / "exported_models" / annotator_name)
                logger.info(
                    f"Saved Annotator '{annotator_name}' in file "
                    f"{self.output_directory / 'model' / annotator_name}."
                )
            except OSError as e:
                logger.critical(e)

    def annotate(self, annotator_name, split="all"):
        if annotator_name == "ensemble":
            corpora = [c for name, c in self._pred_corpora[split].items() if name != "ensemble"]
        else:
            corpora = query_split(self.corpus, split)

        annotator = self._annotators[annotator_name]
        pred_corpus = annotator.predict(
            corpora, return_raw="ensemble" in self.annotators
        )

        self._pred_corpora[split][annotator_name] = pred_corpus

    def train_syn(self):
        self.train("syn-esn")

    def train_syn_export(self):
        self.train("syn-esn", export=True, save=True)

    def train_nsyn(self):
        self.train("nsyn-esn")

    def train_nsyn_export(self):
        self.train("nsyn-esn", export=True, save=True)

    def annotate_syn(self):
        self.annotate("syn-esn", split="train")
        # before the test set, whose predictions depend on the choice made here
        self._pred_corpora["train"]["syn-esn"] = self._annotators["syn-esn"].tune_refinement(
            query_split(self.corpus, "train"), self._pred_corpora["train"]["syn-esn"]
        )
        self.annotate("syn-esn", split="test")

    def annotate_nsyn(self):
        self.annotate("nsyn-esn", split="train")
        self.annotate("nsyn-esn", split="test")

    def annotate_ensemble(self):
        # Sync ensemble vocab with the preprocessed vocab from a trained sub-annotator.
        # Ensemble._vocab is set at initialize_models() time from the raw corpus, but
        # SynAnnotator._vocab is set after preprocessing (remove_short_labels may drop
        # classes). If they diverge, hard_vote maps argmax indices to wrong labels.
        ensemble = self._annotators.get("ensemble")
        if ensemble is not None:
            for ref_name in ("syn-esn", "nsyn-esn"):
                ref = self._annotators.get(ref_name)
                if ref is not None and ref.trained:
                    ensemble._vocab = list(ref.vocab)
                    logger.info(
                        f"Ensemble vocab synced from '{ref_name}': {ensemble._vocab}"
                    )
                    break
        self.annotate("ensemble", split="train")
        self.annotate("ensemble", split="test")

    @property
    def fittable_models(self):
        """The models the Fit page offers, among those this session runs."""
        return [name for name in FIT_MODELS if name in self.annotators]

    def models_to_fit(self):
        """The chosen models, in training order."""
        return [name for name in self.fittable_models if name in self.fit_models]

    def fits_ensemble(self):
        """The ensemble needs every sub-model it votes over."""
        return ("ensemble" in self._annotators
                and set(FIT_MODELS) <= set(self.models_to_fit()))

    def compute_classes(self):
        self._classes = extract_vocab(
            self.corpus, silence_tag=self.config.transforms.annots.silence_tag
        )

    def get_metrics(self):
        bad_ones = []
        for split in ["train", "test"]:
            predictions = self._pred_corpora[split]

            for annot_name, pred_corpus in predictions.items():
                logger.info(
                    f"Calculating metrics for split: "
                    f"{split} | annotator: {annot_name}."
                )

                gold_corpus = query_split(self.corpus, split)
                classes = extract_vocab(
                    self.corpus, silence_tag=self.config.transforms.annots.silence_tag
                )

                self._classes = classes

                cm, report = compute_sklearn_metrics(gold_corpus, pred_corpus, classes=classes)
                ser = segment_error_rate(gold_corpus, pred_corpus)
                fer = frame_error_rate(gold_corpus, pred_corpus)

                def float_format(x):
                    return f"{x:.3f}"

                logger.info(
                    f"Report <{split}|{annot_name}>:"
                    f"\n{pd.DataFrame(report).to_string(float_format=float_format)}"
                )
                logger.info(
                    f"Syllable error rate (SER): {ser['ser'].mean():.3f} (mean) "
                    f"± {ser['ser'].std():.3f} (std) | "
                    f"Frame error rate (FER): {fer:.3f}"
                )

                self._metrics_store[split]["cm"][annot_name] = cm
                self._metrics_store[split]["report"][annot_name] = report
                self._metrics_store[split]["ser"][annot_name] = ser
                self._metrics_store[split]["fer"][annot_name] = fer

            sampling_rate = self.config.transforms.audio.sampling_rate
            hop_length = self.config.transforms.audio.hop_length
            silence_tag = self.config.transforms.annots.silence_tag
            min_segment_proportion_agreement = (
                self.config.correction.min_segment_proportion_agreement
            )

            gold_corpus = query_split(self.corpus, split)

            misclassified = fetch_misclassified_samples(
                gold_corpus,
                predictions,
                hop_length,
                sampling_rate,
                min_segment_proportion_agreement,
                silence_tag=silence_tag,
            )
            bad_ones.append(misclassified)

        misclassified = pd.concat(bad_ones)

        logger.info(f"Found {len(misclassified)} potentially misclassified samples.")

        self._metrics_store["misclass"] = misclassified

    def load_repertoire(self, selected_samples, with_neighbours=False):
        """The thumbnails of samples; ``with_neighbours`` for the wide ones, showing the
        annotations around each."""
        if selected_samples.empty:
            return []
        cache_key = (
            selected_samples["label"].iloc[0],
            tuple(selected_samples.index.tolist()),
        )
        around = [None] * len(selected_samples)
        if with_neighbours:
            around = [self.annotations_around(s.notated_path, s.onset_s, s.offset_s)
                      for s in selected_samples.itertuples()]
            # in the key: correcting a neighbour changes the picture
            cache_key += (tuple(around),)
        if cache_key in self._repertoire_cache:
            logger.info(f"Repertoire cache hit: {cache_key[0]}")
            self._repertoire_cache.move_to_end(cache_key)
            return self._repertoire_cache[cache_key]
        logger.info(
            f"Loading repertoire samples for label(s): {selected_samples.label.unique()}"
        )
        x_tick_ref_s = self._segment_tick_reference()
        specs = [
            self.render_segment(s.notated_path, s.onset_s, s.offset_s, x_tick_ref_s, annotations)
            for s, annotations in zip(selected_samples.itertuples(), around)
        ]
        self._repertoire_cache[cache_key] = specs
        self._evict_repertoire_cache()
        return specs

    def _drop_stale_training_resources(self):
        """Forget what was derived from the annotations before they changed.

        ``clone_with_df`` carries data resources over, filtering them by file
        only, and ``prepare_dataset_for_training`` returns the corpus untouched
        as soon as a ``dataset`` resource is there. A correction would
        therefore train on the annotations as they were before it: same labels,
        same bounds, same score to five decimals.

        The raw MFCCs are kept. They are computed per file and know nothing of
        the annotations, so a correction leaves them valid.
        """
        if self.corpus is None:
            return
        stale = [name for name in TRAINING_DERIVED_RESOURCES
                 if name in self.corpus.data_resources]
        for name in stale:
            del self.corpus.data_resources[name]
        if stale:
            logger.info(f"Dropped stale training resources: {stale}")

    def _segment_tick_reference(self):
        """Longest annotated segment, so every thumbnail shares a time scale."""
        df = self.corpus.dataset
        silence_tag = self.config.transforms.annots.silence_tag
        non_sil = df[df["label"] != silence_tag]
        durations = non_sil["offset_s"] - non_sil["onset_s"]
        return float(durations[durations > 0].max()) if not durations.empty else 1.0

    def annotations_around(self, notated_path, onset_s, offset_s, margin_s=1.0):
        """``(onset_s, offset_s, label, is_segment)`` of a segment and those near it."""
        df = self.corpus.dataset
        near = df[(df["notated_path"] == notated_path)
                  & (df["label"] != self.config.transforms.annots.silence_tag)
                  & (df["offset_s"] > onset_s - margin_s)
                  & (df["onset_s"] < offset_s + margin_s)]
        rows = [(float(a.onset_s), float(a.offset_s), str(a.label), abs(a.onset_s - onset_s) < 1e-6)
                for a in near.itertuples()]
        return tuple(sorted(rows, key=lambda row: row[3]))  # the segment drawn last, on top

    def render_segment(self, notated_path, onset_s, offset_s, x_tick_ref_s=None,
                       annotations=None):
        """One repertoire thumbnail: the figure, the context audio, the segment.

        Also called on its own when an editor moves a segment's bounds, to
        redraw that card without waiting for the correction to be saved.
        """
        audio_conf = self.config.transforms.audio
        return plot_segment_melspectrogram(
            notated_path,
            onset_s,
            offset_s,
            sampling_rate=audio_conf.sampling_rate,
            hop_length=audio_conf.hop_length,
            n_fft=audio_conf.n_fft,
            win_length=audio_conf.win_length,
            fmin=audio_conf.fmin,
            fmax=audio_conf.fmax,
            return_audio=True,
            show_ticks=True,
            x_tick_ref_s=(self._segment_tick_reference()
                          if x_tick_ref_s is None else x_tick_ref_s),
            annotations=annotations,
        )

    def clear_repertoire_cache(self):
        """Empty the cache and release the figures it holds."""
        for specs in self._repertoire_cache.values():
            for spec in specs:
                plt.close(spec[0])
        self._repertoire_cache.clear()

    def _evict_repertoire_cache(self):
        """Drop the least recently used pages.

        Paging through a whole class caches one entry per page, each holding a
        matplotlib figure and two audio arrays per sample, so without a cap the
        cache grows with every page visited. Dropping the entry is what frees
        them: ``plots/base.py`` builds its figures directly rather than through
        pyplot, so the ``plt.close`` below only matters should that change.
        """
        held = sum(len(specs) for specs in self._repertoire_cache.values())
        while held > REPERTOIRE_CACHE_SAMPLES and len(self._repertoire_cache) > 1:
            _, specs = self._repertoire_cache.popitem(last=False)
            for spec in specs:
                plt.close(spec[0])
            held -= len(specs)

    def load_external_corpus(self, folder: str) -> "Corpus":
        logger.info(f"Loading external corpus from {folder}")
        corpus = Corpus.from_directory(
            audio_directory=folder,
            spec_directory=self.spec_directory,
            annots_directory=None,
            annot_format=self.annot_format,
            audio_ext=self.audio_ext,
        )
        # Annotate the external audio with the session's live config (which matches
        # the trained models' parameters), not a config reloaded from disk.
        corpus.config = self.config
        return corpus

    def _load_annotator_from_disk(self, name: str, model_path: Path):
        logger.info(f"Loading annotator '{name}' from {model_path}")

        annot_cls = get_annotator(name)

        try:
            annot = annot_cls.from_disk(model_path, config=self.config)
            logger.info(f"Successfully loaded annotator '{name}' from disk.")
            return annot
        except Exception as e:
            logger.error(f"Failed loading annotator '{name}' from {model_path}: {e}")
            raise

    def _find_model_on_disk(self, name):
        """Where a saved annotator sits under the model root, if it is there.

        Straight under the root first, then one directory down: an export
        writes into `exported_models/`, an iteration run into `1/`, `2/`...
        """
        model_root = self.model_root or (self.output_directory / "model")
        direct = model_root / name
        if direct.exists():
            return direct
        if model_root.exists():
            subdirs = sorted((d for d in model_root.iterdir() if d.is_dir()),
                             key=lambda p: p.name, reverse=True)
            for subdir in subdirs:
                if (subdir / name).exists():
                    return subdir / name
        return None

    def annotate_external(self, corpus, model_sources=None,
                          use_in_memory=True, return_raw=False):
        model_sources = model_sources or {}
        all_names = list(model_sources.keys()) if model_sources else self.annotators
        logger.info(f"Processing models: {all_names}")

        results = {}
        _sub_annot_vocab = None  # vocab from first successful sub-annotator (for ensemble sync)

        for name in all_names:
            if name == "ensemble":
                continue

            annot = None
            if use_in_memory and name in self._annotators:
                annot = self._annotators[name]
            else:
                direct_path = self._find_model_on_disk(name)
                if direct_path is not None:
                    annot = self._load_annotator_from_disk(name, direct_path)

            if annot is not None:
                if hasattr(annot, 'rpy_model'):
                    annot._trained = True
                    if hasattr(annot.rpy_model, 'readout') and annot.vocab:
                        annot.rpy_model.readout.output_dim = len(annot.vocab)

                logger.info(f"Running prediction for {name}...")
                pred_corpus = annot.predict(corpus, return_raw=True)
                results[name] = pred_corpus
                self._external_accum[name] = pred_corpus
                logger.info(f"Stored {name} in persistent accumulator.")
                if annot.vocab:
                    if _sub_annot_vocab is None:
                        _sub_annot_vocab = list(annot.vocab)
                    self._external_vocab = list(annot.vocab)

        if any("ensemble" in n.lower() for n in all_names):
            ens_name = [n for n in all_names if "ensemble" in n.lower()][0]
            path = self._find_model_on_disk(ens_name)
            if path is not None:
                logger.info(f"Ensemble found at: {path}")
                ens_annot = self._load_annotator_from_disk(ens_name, path)
            else:
                logger.info("No ensemble on disk; rebuilding one from the config.")
                ens_annot = get_annotator(ens_name)(self.config)

            if ens_annot:
                raw_inputs = list(self._external_accum.values())
                logger.info(f"Ensemble voting with {len(raw_inputs)} accumulated corpora.")
                if len(raw_inputs) >= 2:
                    # hard_vote maps argmax indices through this vocabulary
                    vocab = _sub_annot_vocab or self._external_vocab
                    if vocab:
                        ens_annot._vocab = list(vocab)
                        logger.info(f"Ensemble (external) vocab synced: {vocab}")
                    if ens_annot.vocab:
                        ens_annot._trained = True
                        results[ens_name] = ens_annot.predict(raw_inputs)
                        logger.info("Ensemble prediction successful.")
                        self._external_accum = {}
                        self._external_vocab = None
                    else:
                        logger.error(
                            "Ensemble has no vocabulary: none of the annotators "
                            "that produced the accumulated predictions reported "
                            "one, and no saved ensemble carried it."
                        )
                else:
                    logger.error(f"Ensemble needs 2 sub-predictions, has {len(raw_inputs)}.")
            else:
                logger.error(f"Ensemble annotator '{ens_name}' could not be built.")

        return results

    def export_predictions(self, pred_corpus, out_dir: Path):
        try:
            out_dir = Path(out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            pred_corpus.to_directory(str(out_dir))
            logger.info(f"Exported predictions to {out_dir}")
        except Exception as e:
            logger.critical(f"Failed to export predictions to {out_dir}: {e}")
            raise

    def get_default_export_config_name(self) -> str:
        base = self._config_display_name or "default"
        # Strip .toml extension if present in the display name
        if base.endswith(".toml"):
            base = base[:-5]
        user_config_dir = self.config_dir / "user"
        n = 1
        while True:
            candidate = f"{base}_custom_{n}.toml"
            if not (user_config_dir / candidate).exists():
                return candidate
            n += 1

    def export_config(self, filename: str = None) -> str:
        user_config_dir = self.config_dir / "user"
        user_config_dir.mkdir(parents=True, exist_ok=True)
        if not filename:
            filename = self.get_default_export_config_name()
        if not filename.endswith(".toml"):
            filename += ".toml"
        config_path = user_config_dir / filename
        self.config.to_disk(config_path, format="toml")
        logger.info(f"Config exported to {config_path}")
        return str(config_path)

    @property
    def is_optimization_running(self):
        return self._opt_pgid is not None

    def stop_optimization(self):
        pgid = self._opt_pgid
        if pgid is not None:
            from canapy.optimization import _killpg_safe
            _killpg_safe(pgid)
            self._opt_pgid = None
            logger.info(f"Optimization subprocess (pgid={pgid}) killed.")

    def _cleanup_trimmed_dirs(self):
        for name in ("audio_trimmed", "annots_trimmed"):
            d = self.output_directory / name
            if d.exists():
                shutil.rmtree(d)
                logger.info(f"Removed temporary directory: {d}")

    def stop_app(self):
        self.stop_optimization()
        self._cleanup_trimmed_dirs()
        close_tempfiles()
        self.dashboard.stop()

    def trim_silences_hard(self, target_ratio: float, progress_callback=None):
        """
        Hard-trim silence regions (explicit SIL annotations + implicit gaps) from
        audio files by center-cropping each region so that the total silence reaches
        target_ratio.  Writes new WAVs and annotation CSVs under
        output_directory/audio_trimmed/ and output_directory/annots_trimmed/, clears
        the MFCC cache, then reloads the corpus from these new paths.

        Original audio files are never modified.
        """
        import soundfile as sf
        import numpy as np

        if self.audio_directory is None:
            panel.state.notifications.error(
                "No audio directory configured. Cannot trim silences.", duration=10000
            )
            logger.error("trim_silences_hard: audio_directory is None.")
            return

        # Save the original directories on first trim so that re-trimming always
        # operates on the untouched source files, not a previously trimmed version.
        if self._original_audio_directory is None:
            self._original_audio_directory = self.audio_directory
            self._original_annots_directory = self.annots_directory

        # Reload a temporary corpus from the originals to use as trimming source.
        # Only its dataset (annotations / durations) is read below, so its config
        # is irrelevant here.
        source_corpus = Corpus.from_directory(
            audio_directory=self._original_audio_directory,
            spec_directory=self.spec_directory,
            annots_directory=self._original_annots_directory,
            annot_format=self.annot_format,
            audio_ext=self.audio_ext,
        )

        silence_tag = self.config.transforms.annots.silence_tag

        # --- Compute keep_fraction from original corpus ---
        orig_df = source_corpus.dataset.copy()
        orig_df["_dur"] = orig_df["offset_s"] - orig_df["onset_s"]
        sil_dur_orig = orig_df.loc[orig_df["label"] == silence_tag, "_dur"].sum()
        non_sil_dur_orig = orig_df["_dur"].sum() - sil_dur_orig
        orig_df_sorted = orig_df.sort_values(["notated_path", "onset_s"])
        prev_offset_orig = orig_df_sorted.groupby("notated_path")["offset_s"].shift(fill_value=0.0)
        gap_dur_orig = (orig_df_sorted["onset_s"] - prev_offset_orig).clip(lower=0).sum()
        total_sil_orig = sil_dur_orig + gap_dur_orig
        non_sil_dur = non_sil_dur_orig
        total_sil_ratio = total_sil_orig / (total_sil_orig + non_sil_dur_orig) if (total_sil_orig + non_sil_dur_orig) > 0 else 0.0

        ratio = total_sil_ratio
        if ratio <= target_ratio:
            panel.state.notifications.warning(
                f"Silence ratio ({ratio*100:.1f}%) is already at or below "
                f"target ({target_ratio*100:.1f}%). Nothing to do.",
                duration=10000,
            )
            return

        # Use the original corpus dataframe for all trimming computation.
        df = orig_df

        # target_ratio = keep_sil / (non_sil + keep_sil)  =>  keep_sil = target_ratio * non_sil / (1 - target_ratio)
        keep_sil = (target_ratio * non_sil_dur / (1 - target_ratio)) if target_ratio < 1 else float("inf")
        keep_fraction = min(1.0, keep_sil / total_sil_orig) if total_sil_orig > 0 else 1.0

        logger.info(
            f"trim_silences_hard: ratio={ratio*100:.1f}% → target={target_ratio*100:.1f}%, "
            f"keep_fraction={keep_fraction:.3f}"
        )

        # --- Output directories ---
        trimmed_audio_dir = self.output_directory / "audio_trimmed"
        trimmed_annots_dir = self.output_directory / "annots_trimmed"

        # Checked before the previous trim is deleted: the current corpus may read it.
        kept_share = (non_sil_dur + keep_sil) / (non_sil_dur + total_sil_orig)
        needed = kept_share * sum(Path(p).stat().st_size for p in df["notated_path"].unique())
        available = shutil.disk_usage(self.output_directory).free + sum(
            f.stat().st_size for f in trimmed_audio_dir.glob("*")
        )
        if needed > available:
            raise OSError(
                f"not enough disk space in {self.output_directory}: about "
                f"{needed / 1e9:.1f} GB needed, {available / 1e9:.1f} GB available."
            )

        # Clear any leftover files from a previous trim before writing new ones.
        if trimmed_audio_dir.exists():
            for f in trimmed_audio_dir.glob("*"):
                f.unlink(missing_ok=True)
        if trimmed_annots_dir.exists():
            for f in trimmed_annots_dir.glob("*"):
                f.unlink(missing_ok=True)

        trimmed_audio_dir.mkdir(parents=True, exist_ok=True)
        trimmed_annots_dir.mkdir(parents=True, exist_ok=True)

        audio_files = list(df["notated_path"].unique())
        n_files = len(audio_files)

        for file_idx, audio_path_str in enumerate(audio_files):
            if progress_callback:
                progress_callback(file_idx + 1, n_files)

            audio_path = Path(audio_path_str)
            file_df = df[df["notated_path"] == audio_path_str].sort_values("onset_s")

            audio_data, sr = sf.read(str(audio_path))
            audio_total_samples = len(audio_data)
            audio_duration_s = audio_total_samples / sr

            # Build ordered segment list: (start_s, end_s, is_silence, row_or_None)
            segments = []
            prev_end_s = 0.0
            for _, row in file_df.iterrows():
                if row["onset_s"] > prev_end_s + 1e-6:
                    segments.append((prev_end_s, row["onset_s"], True, None))
                segments.append((row["onset_s"], row["offset_s"], row["label"] == silence_tag, row))
                prev_end_s = row["offset_s"]
            if prev_end_s < audio_duration_s - 1e-6:
                segments.append((prev_end_s, audio_duration_s, True, None))

            # Reconstruct audio and collect updated annotation rows
            audio_chunks = []
            updated_annot_rows = []
            current_pos_s = 0.0

            for start_s, end_s, is_silence, row in segments:
                start_sample = int(round(start_s * sr))
                end_sample = min(int(round(end_s * sr)), audio_total_samples)
                chunk = audio_data[start_sample:end_sample]

                if is_silence:
                    n = len(chunk)
                    keep_n = max(0, min(int(round(n * keep_fraction)), n))
                    if keep_n == 0:
                        chunk = chunk[0:0]
                    elif keep_n < n:
                        # Keep start & end, trim middle
                        keep_start = keep_n // 2
                        keep_end = keep_n - keep_start
                        chunk = np.concatenate([chunk[:keep_start], chunk[n - keep_end:]])

                chunk_dur_s = len(chunk) / sr

                if len(chunk) > 0:
                    audio_chunks.append(chunk)

                if row is not None:
                    new_row = row.copy()
                    new_row["onset_s"] = current_pos_s
                    new_row["offset_s"] = current_pos_s + chunk_dur_s
                    updated_annot_rows.append(new_row)

                current_pos_s += chunk_dur_s

            # Write new WAV
            if audio_chunks:
                new_audio = np.concatenate(audio_chunks, axis=0) if len(audio_chunks) > 1 else audio_chunks[0]
                sf.write(str(trimmed_audio_dir / audio_path.name), new_audio, sr)

            # Write updated annotation CSV (marron1csv: wave, start, end, syll)
            if updated_annot_rows:
                rows_df = pd.DataFrame(updated_annot_rows)
                csv_out = pd.DataFrame({
                    "wave": audio_path.name,
                    "start": rows_df["onset_s"].values,
                    "end": rows_df["offset_s"].values,
                    "syll": rows_df["label"].values,
                })
                orig_annot_name = Path(str(file_df["annot_path"].iloc[0])).name
                csv_out.to_csv(str(trimmed_annots_dir / orig_annot_name), index=False)

            logger.info(f"Trimmed {audio_path.name} ({file_idx + 1}/{n_files})")

        if progress_callback:
            progress_callback(n_files, n_files)

        # --- Clear MFCC cache ---
        if self.spec_directory and self.spec_directory.exists():
            for f in self.spec_directory.glob("*.npz"):
                f.unlink(missing_ok=True)
            logger.info("MFCC cache cleared.")

        # --- Reload corpus from trimmed directories ---
        self.audio_directory = trimmed_audio_dir
        self.annots_directory = trimmed_annots_dir

        self.corpus = Corpus.from_directory(
            audio_directory=trimmed_audio_dir,
            spec_directory=self.spec_directory,
            annots_directory=trimmed_annots_dir,
            annot_format=self.annot_format,
            audio_ext=self.audio_ext,
        )
        # Keep the live, edited config as the single source of truth: reattach it to
        # the rebuilt corpus instead of reloading from disk (which would discard
        # preset selections and manual parameter changes). This also makes the old
        # HP-param reapply hack unnecessary.
        self.corpus.config = self.config
        self.corpus = split_train_test(self.corpus, redo=True)
        self.compute_classes()
        self.initialize_annots()
        self.preprocess_done = False

        logger.info(f"trim_silences_hard complete. Corpus reloaded from {trimmed_audio_dir}.")

    def optimize_models(self, progress_callback=None, memory_warning_callback=None):
        logger.info("Starting optimization from Controller...")

        target_name = "syn-esn"
        if target_name not in self._annotators:
            logger.error(f"Annotator '{target_name}' not found.")
            return

        syn_annotator = self._annotators[target_name]

        # Shallow-copy the corpus so annotation transforms and MFCC registration
        # don't affect the live corpus used by the rest of the dashboard.
        # Only dataset (modified in-place by transforms) and data_resources (new
        # entries added) need their own copies; config and annotations are read-only.
        import copy
        c = copy.copy(self.corpus)
        c.dataset = self.corpus.dataset.copy()
        c.data_resources = dict(self.corpus.data_resources)

        logger.info("Step 1: Stabilizing labels and split...")
        c = sort_annotations(c)
        c = merge_labels(c)
        c = tag_silences(c, silence_tag=syn_annotator.config.transforms.annots.silence_tag)
        c = remove_short_labels(c, min_label_duration=syn_annotator.config.transforms.annots.min_label_duration)
        # redo=False : preserve the original split to stay consistent with the main pipeline
        c = split_train_test(c, redo=False)
        # encode_labels is required by load_mfccs_and_repeat_labels (encoded_label column)
        c = encode_labels(c, resource_name=None)

        # Dedicated temp directory so we don't overwrite shared .npz files
        import tempfile
        optim_spec_dir = Path(tempfile.mkdtemp(prefix="canapy_optim_"))
        logger.info(f"Step 2: Computing MFCCs in isolated directory: {optim_spec_dir}")

        c = compute_mfcc(
            c,
            output_directory=optim_spec_dir,
            resource_name="syn_mfcc",
            redo=True,
        )

        if "syn_mfcc" not in c.data_resources:
            logger.error("Critical: 'syn_mfcc' still missing from resources!")
            return

        import shutil
        logger.info("Step 3: Launching optimization (isolated subprocess)...")

        def _set_pgid(pgid):
            self._opt_pgid = pgid

        # Give each search its own versioned folder at the working-directory root
        # (canapy_opt, canapy_opt_2, …) so trial logs from different runs never mix.
        opt_report_path = None
        if self.working_directory is not None:
            opt_report_path = str(next_versioned_dir(self.working_directory, "canapy_opt"))

        try:
            best_params = optimize_hyperparameters_isolated(
                c,
                syn_annotator.config,
                n_iter=self.opt_max_evals,
                max_percentage=self.opt_max_percentage,
                parallel=self.opt_parallel,
                n_jobs=self.opt_n_jobs,
                hp_val_ratio=self.opt_hp_val_ratio,
                seed=self.opt_seed,
                progress_callback=progress_callback,
                pgid_callback=_set_pgid,
                report_path=opt_report_path,
                memory_warning_callback=memory_warning_callback,
            )
        finally:
            self._opt_pgid = None
            shutil.rmtree(optim_spec_dir, ignore_errors=True)

        if not best_params:
            logger.error(
                "Optimization returned no results — subprocess may have crashed or timed out."
            )
            return None

        logger.info(f"Optimization finished. Best params: {best_params}")
        # _BaseConfig.__getattr__ returns a COPY on every attribute access,
        # so `setattr(config.model.syn, k, v)` writes to a throwaway object.
        # Write directly into the underlying dict to actually persist the values.
        for k, v in best_params.items():
            syn_annotator.config.data["model"]["syn"][k] = v

        # Rebuild the ESN model with the new HP params.
        # The rpy_model was created at annotator init time (before optimization),
        # so updating the config alone has no effect on the existing model.
        syn_annotator.rpy_model = syn_annotator.initialize()
        logger.info("ESN model reinitialized with optimized hyperparameters.")

        return best_params

