import os
from abc import ABC, abstractmethod
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from typing_extensions import Any, Hashable, Sequence, cast, overload, override

from ncteqpy._typing import SequenceNotStr
import ncteqpy.jaml as jaml
from ncteqpy.data_groupby import DatasetsGroupBy
from ncteqpy.plot.grid import AxesGrid
from ncteqpy.plot.scan import plot_scan_1d, plot_scan_2d
from ncteqpy.util import update_kwargs


def _all_equal(s: Sequence[Any]) -> bool:
    """Returns True if all elements of `s` are equal"""
    return s.count(s[0]) == len(s)


class ParameterScan(ABC, jaml.YAMLWrapper):
    """Abstract base class for parameter scans. Subclasses must override `_load_ranges` and `_load_profile`, and should implement the properties `parameters_scanned` and `parameters_scanned_indices`"""

    _parameters_all: list[str] | None = None
    _parameters_all_indices: dict[str, int] | None = None

    _target_delta_chi2: float | None = None
    _margin: float | None = None
    _num_steps: int | None = None

    _parameters_range: pd.DataFrame | None = None

    _profile_params: pd.DataFrame | None = None
    _profile_chi2: pd.DataFrame | None = None
    _profile_chi2_per_data: pd.DataFrame | None = None
    _profile_penalty_per_data: pd.DataFrame | None = None
    _minimum_params: pd.DataFrame | None = None
    _minimum_chi2: float | None = None

    def __init__(
        self,
        paths: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
        cache_path: str | os.PathLike[str] = "./.jaml_cache",
        retain_yaml: bool = False,
    ) -> None:
        super().__init__(paths, cache_path, retain_yaml)

    def _load_params(self) -> None:
        """Initialize `_parameters_names` and `_parameters_indices` by reading `Chi2Fcn: IndexOfInputParams` and `Chi2Fcn: ParamIndices`"""

        pattern = jaml.Pattern(
            {"Chi2Fcn": {"IndexOfInputParams": None, "ParamIndices": None}}
        )
        yaml = cast(
            dict[str, jaml.YAMLType] | list[tuple[Path, dict[str, jaml.YAMLType]]],
            self._load_yaml(pattern),
        )

        if not isinstance(yaml, list):
            yaml = [(Path(), yaml)]

        # read parameter names and indices
        index_of_input_params: list[list[int]] = []
        param_indices: list[dict[str, int]] = []
        for y in map(lambda x: x[1], yaml):
            index_of_input_params.append(
                cast(list[int], jaml.nested_get(y, ["Chi2Fcn", "IndexOfInputParams"]))
            )
            param_indices.append(
                cast(dict[str, int], jaml.nested_get(y, ["Chi2Fcn", "ParamIndices"]))
            )

        # check that all files have the same parameter names and indices
        if not _all_equal(index_of_input_params) or not _all_equal(param_indices):
            raise ValueError(
                "Incompatible scans: All files must have the same parameter names and indices"
            )

        # order the parameter name to parameter index mapping by the index (dicts preserve ordering in Python 3.7+)
        self._parameters_all_indices = {
            p: i_p
            for i in index_of_input_params[0]
            for p, i_p in param_indices[0].items()
            if i_p == i
        }
        self._parameters_all = list(self._parameters_all_indices.keys())

    def _load_scan_info(self) -> None:
        """Initialize `_target_delta_chi2`, `_margin`, `_num_steps`, and `_minimum_chi2`"""

        pattern = jaml.Pattern(
            {
                "Scans": {
                    "targetDeltaChi2": None,
                    "rangeMargin": None,
                    "numberOfSteps": None,
                    "Chi2AtMinimum": None,
                }
            }
        )

        yaml = cast(
            dict[str, jaml.YAMLType] | list[tuple[Path, dict[str, jaml.YAMLType]]],
            self._load_yaml(pattern),
        )

        if not isinstance(yaml, list):
            yaml = [(Path(), yaml)]

        target_delta_chi2: list[float] = []
        margin: list[float] = []
        num_steps: list[int] = []
        min_chi2: list[float] = []
        for y in map(lambda x: x[1], yaml):
            target_delta_chi2.append(
                cast(float, jaml.nested_get(y, ["Scans", "targetDeltaChi2"]))
            )
            margin.append(cast(float, jaml.nested_get(y, ["Scans", "rangeMargin"])))
            num_steps.append(cast(int, jaml.nested_get(y, ["Scans", "numberOfSteps"])))
            min_chi2.append(cast(float, jaml.nested_get(y, ["Scans", "Chi2AtMinimum"])))

        # check that all files have the same values
        # TODO: support multiple values per parameter?
        if (
            not _all_equal(target_delta_chi2)
            or not _all_equal(margin)
            or not _all_equal(num_steps)
            or not _all_equal(min_chi2)
        ):
            raise ValueError(
                "Incompatible scans: All files must have the same targetDeltaChi2, rangeMargin, numberOfSteps and chi2AtMinimum"
            )

        self._target_delta_chi2 = target_delta_chi2[0]
        self._margin = margin[0]
        self._num_steps = num_steps[0]
        self._minimum_chi2 = min_chi2[0]

    @abstractmethod
    def _load_ranges(self) -> None:
        pass

    @abstractmethod
    def _load_profile(self) -> None:
        pass

    @property
    def parameters_all(self) -> list[str]:
        if self._parameters_all is None or self._yaml_changed():
            self._load_params()

        assert self._parameters_all is not None

        return self._parameters_all

    @property
    def parameters_all_indices(self) -> dict[str, int]:
        if self._parameters_all_indices is None or self._yaml_changed():
            self._load_params()

        assert self._parameters_all_indices is not None

        return self._parameters_all_indices

    @property
    def target_delta_chi2(self) -> float:
        if self._target_delta_chi2 is None or self._yaml_changed():
            self._load_scan_info()

        assert self._target_delta_chi2 is not None

        return self._target_delta_chi2

    @property
    def margin(self) -> float:
        if self._margin is None or self._yaml_changed():
            self._load_scan_info()

        assert self._margin is not None

        return self._margin

    @property
    def num_steps(self) -> int:
        if self._num_steps is None or self._yaml_changed():
            self._load_scan_info()

        assert self._num_steps is not None

        return self._num_steps

    @property
    def minimum_chi2(self) -> float:
        if self._minimum_chi2 is None or self._yaml_changed():
            self._load_scan_info()

        assert self._minimum_chi2 is not None

        return self._minimum_chi2

    @property
    def minimum_params(self) -> pd.DataFrame:
        if self._minimum_params is None or self._yaml_changed():
            self._load_ranges()

        assert self._minimum_params is not None

        return self._minimum_params

    @property
    def parameters_range(self) -> pd.DataFrame:
        if self._parameters_range is None or self._yaml_changed():
            self._load_ranges()

        assert self._parameters_range is not None

        return self._parameters_range

    @property
    def profile_params(self) -> pd.DataFrame:
        if self._profile_params is None or self._yaml_changed():
            self._load_profile()

        assert self._profile_params is not None

        return self._profile_params

    @property
    def profile_chi2(self) -> pd.DataFrame:
        if self._profile_chi2 is None or self._yaml_changed():
            self._load_profile()

        assert self._profile_chi2 is not None

        return self._profile_chi2

    @property
    def profile_chi2_per_data(self) -> pd.DataFrame:
        if self._profile_chi2_per_data is None or self._yaml_changed():
            self._load_profile()

        assert self._profile_chi2_per_data is not None

        return self._profile_chi2_per_data


class ParameterScan1D(ParameterScan):

    _parameters_scanned: list[str] | None = None
    _parameters_scanned_indices: dict[str, int] | None = None

    _datasets: set[int] | None = None

    def __init__(
        self,
        paths: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
        cache_path: str | os.PathLike[str] = "./.jaml_cache",
        retain_yaml: bool = False,
    ) -> None:
        super().__init__(paths, cache_path, retain_yaml)

    @override
    def _load_ranges(self) -> None:
        """Initialize `_parameters_scanned`, `_parameters_scanned_indices` and `_parameters_range`"""

        pattern = jaml.Pattern(
            {
                "Scans": {
                    "ParameterScans": [
                        {
                            "parameterIndex": None,
                            "parameterName": None,
                            "upperRange": None,
                            "lowerRange": None,
                            "paramValueInMinimum": None,
                        }
                    ]
                }
            }
        )
        yaml = cast(
            dict[str, jaml.YAMLType] | list[tuple[Path, dict[str, jaml.YAMLType]]],
            self._load_yaml(pattern),
        )

        if not isinstance(yaml, list):
            yaml = [(Path(), yaml)]

        param_indices: list[int] = []
        param_names: list[str] = []
        ranges: list[list[float]] = []
        param_min: list[float] = []
        for _, y in yaml:

            for scan in cast(
                list[dict[str, Any]],
                jaml.nested_get(y, ["Scans", "ParameterScans"]),
            ):
                param_indices_i = cast(int, scan["parameterIndex"])
                param_names_i = cast(str, scan["parameterName"])
                ranges_upper_i = cast(float, scan["upperRange"])
                ranges_lower_i = cast(float, scan["lowerRange"])
                param_min_i = cast(float, scan["paramValueInMinimum"])

                param_indices.append(param_indices_i)
                param_names.append(param_names_i)
                ranges.append([ranges_lower_i, ranges_upper_i])
                param_min.append(param_min_i)

        assert _all_equal(
            [
                len(param_indices),
                len(param_names),
                len(ranges),
                len(param_min),
            ]
        )

        for i, p in zip(param_indices, param_names):
            # check that the parameter indices match the ones in Chi2Fcn
            if self.parameters_all_indices[p] != i:
                raise ValueError(
                    f"Parameter index mismatch: {p} is at index {self.parameters_all_indices[p]} in `Scans` but at index {i} in `Chi2Fcn`"
                )

            # check for duplicates
            if param_indices.count(i) > 1:
                raise ValueError(f"Duplicate parameter {p} (index {i})")

        # sort the columns by the parameter indices
        param_indices, param_names, ranges, param_min = zip(
            *sorted(
                zip(param_indices, param_names, ranges, param_min),
                key=lambda x: x[0],
            )
        )

        self._parameters_scanned = list(param_names)
        self._parameters_scanned_indices = {p: i for i, p in enumerate(param_names)}
        self._parameters_range = pd.DataFrame(np.array(ranges).T, columns=param_names)
        self._minimum_params = pd.DataFrame([param_min], columns=param_names)

    @property
    def parameters_scanned(self) -> list[str]:
        if self._parameters_scanned is None or self._yaml_changed():
            self._load_ranges()

        assert self._parameters_scanned is not None

        return self._parameters_scanned

    @override
    def _load_profile(self) -> None:
        """Initialize `_profile_params`, `_profile_chi2` and `_profile_chi2_per_data`"""

        pattern = jaml.Pattern(
            {
                "Scans": {
                    "ParameterScans": [
                        {
                            "profile": None,
                            "parameterName": None,
                            "snapshots": [
                                {
                                    "par": None,
                                    "outputPerPointBreakdown": None,
                                    "outputPerDataBreakdown": None,
                                    "chi2Value": None,
                                    "perDataBreakdown": None,
                                    "penaltyBreakdown": None
                                }
                            ],
                        }
                    ],
                }
            }
        )

        yaml = cast(
            dict[str, jaml.YAMLType] | list[tuple[Path, dict[str, jaml.YAMLType]]],
            self._load_yaml(pattern),
        )

        if not isinstance(yaml, list):
            yaml = [(Path(), yaml)]

        params: list[str] = []
        datasets: list[list[int]] = []
        profile_params: list[list[float]] = []
        profile_chi2: list[list[float]] = []
        profile_chi2_per_data: list[list[list[float]]] = []
        profile_penalty_per_data: list[list[list[float]]] = []
        for y in map(lambda x: x[1], yaml):

            for scan in cast(
                list[dict[str, Any]],
                jaml.nested_get(y, ["Scans", "ParameterScans"]),
            ):
                params.append(scan["parameterName"])
                profile_params.append(
                    [x[0] for x in cast(list[list[float]], scan["profile"])]
                )
                profile_chi2.append(
                    [x[1] for x in cast(list[list[float]], scan["profile"])]
                )
                snapshots_penalty: list[list[float]] = []
                snapshots_per_data: list[list[float]] = []
                for snapshot in cast(
                    list[dict[str, Any]],
                    scan["snapshots"],
                ):
                    if cast(bool, snapshot["outputPerDataBreakdown"]):
                        datasets.append(
                            list(
                                cast(
                                    dict[int, float], snapshot["perDataBreakdown"]
                                ).keys()
                            )
                        )
                        snapshots_per_data.append(
                            list(
                                cast(
                                    dict[int, float], snapshot["perDataBreakdown"]
                                ).values()
                            )
                        )
                        penalty = dict.fromkeys(
                            cast(dict[int, float], snapshot["perDataBreakdown"]).keys(), 0.0
                        )
                        penalty_breakdown = snapshot.get("penaltyBreakdown")
                        if isinstance(penalty_breakdown, list):
                            for group in cast(list[dict[str, Any]], penalty_breakdown):
                                for id_dataset in group["IDs"]:
                                    if id_dataset in penalty:
                                        penalty[id_dataset] += group["Penalty"] / len(group["IDs"])
                        snapshots_penalty.append(list(penalty.values()))

                # transpose snapshots_per_data before appending to profile_chi2_per_data
                profile_chi2_per_data.append(list(map(list, zip(*snapshots_per_data))))
                profile_penalty_per_data.append(list(map(list, zip(*snapshots_penalty))))

        self._datasets = set(y for x in datasets for y in x)

        # sort the parameter columns by the parameter indices
        params, profile_params, profile_chi2, profile_chi2_per_data, profile_penalty_per_data = zip(
            *sorted(
                zip(params, profile_params, profile_chi2, profile_chi2_per_data, profile_penalty_per_data),
                key=lambda x: self.parameters_all_indices[x[0]],
            )
        )

        self._profile_params = pd.DataFrame(
            np.array(profile_params).T + self.minimum_params.values[0],
            columns=pd.Index(params, name="parameter"),
        )
        self._profile_chi2 = pd.DataFrame(
            np.array(profile_chi2).T, columns=pd.Index(params, name="parameter")
        )
        self._profile_chi2_per_data = pd.DataFrame(
            np.array([y for x in profile_chi2_per_data for y in x]).T,
            columns=pd.MultiIndex.from_tuples(
                [(p, d) for p, ds in zip(params, datasets) for d in ds],
                names=("parameter", "id_dataset"),
            ),
        )
        self._profile_penalty_per_data = pd.DataFrame(
            np.array([y for x in profile_penalty_per_data for y in x]).T,
            columns=self._profile_chi2_per_data.columns,
        )

    @property
    def datasets(self) -> set[int]:
        if self._datasets is None or self._yaml_changed():
            self._load_profile()

        assert (
            self._datasets is not None
        )  # TODO: may be None if no per-data breakdown was loaded

        return self._datasets

    @property
    def profile_chi2_per_data(self) -> pd.DataFrame:
        if self._profile_chi2_per_data is None or self._yaml_changed():
            self._load_profile()

        assert (
            self._profile_chi2_per_data is not None
        )  # TODO: may be None if no per-data breakdown was loaded

        return self._profile_chi2_per_data

    @property
    def profile_penalty_per_data(self) -> pd.DataFrame:
        """Normalization penalty per scan point and data set, same shape as `profile_chi2_per_data`.
        `profile_chi2` contains the penalty, `profile_chi2_per_data` does not."""
        if self._profile_penalty_per_data is None or self._yaml_changed():
            self._load_profile()

        assert self._profile_penalty_per_data is not None

        return self._profile_penalty_per_data

    @overload
    def plot(
        self,
        parameter: str | Sequence[str] | None = ...,
        profile_groupby: DatasetsGroupBy | None = ...,
        highlight_groups: Hashable | SequenceNotStr[Hashable] | None = ...,
        highlight_important_groups: int | None = ...,
        legend: bool = True,
        kwargs_subplots: dict[str, Any] | None = ...,
        kwargs_chi2_profile_total: dict[str, Any] = {},
        kwargs_chi2_profiles: dict[str, Any] | list[dict[str, Any] | None] = {},
        kwargs_chi2_profiles_not_highlighted: (
            dict[str, Any] | list[dict[str, Any] | None]
        ) = {},
        kwargs_chi2_minimum: dict[str, Any] = {},
        kwargs_legend: dict[str, Any] = {},
        add_norm_penalty: bool = True,
        *,
        ax: plt.Axes | Sequence[plt.Axes],
    ) -> AxesGrid:
        """Plot 1D parameter scan(s).

        Parameters
        ----------
        parameter : str | Sequence[str] | None, optional
            The parameter(s) whose scan(s) to plot, by default None, meaning all scanned parameters.
        profile_groupby : DatasetsGroupBy | None, optional
            How to group the profiles, by default None, meaning no grouping. Profiles of data sets in the same group are summed.
        highlight_groups : Hashable | SequenceNotStr[Hashable] | None, optional
            Keys of the groups that are highlighted, by default None, meaning all groups are highlighted. Groups not highlighted are, by default, grayed out.
        highlight_important_groups : int | None, optional
            How many groups with the largest Δχ² to highlight, by default None, meaning all groups are highlighted. The "importance" of a group is determined by the maximum of the absolute Δχ² of the profile.
        legend : bool, optional
            If a legend of the group labels is shown, by default True.
        kwargs_subplots : dict[str, Any], optional
            Keyword arguments to pass to `AxesGrid` in case `ax` is None.
        kwargs_chi2_profile_total : dict[str, Any], optional
            Keyword arguments to pass to `plt.Axes.plot` for the profile of the total Δχ².
        kwargs_chi2_profiles : dict[str, Any] | list[dict[str, Any] | None], optional
            Keyword arguments to pass to `plt.Axes.plot` for the grouped Δχ² profiles. In case `highlight_groups` or `highlight_important_groups` is passed, these are the highlighted profiles.
        kwargs_chi2_profiles_not_highlighted : dict[str, Any] | list[dict[str, Any] | None], optional
            Keyword arguments to pass to `plt.Axes.plot` for the grouped, non-highlighted Δχ² profiles.
        kwargs_chi2_minimum : dict[str, Any], optional
            Keyword arguments to pass to `plt.Axes.plot` for the parameter minimum point shown at Δχ² = 0.
        kwargs_legend : dict[str, Any], optional
            Keyword arguments to pass to `plt.Axes.legend` for the legend of the group labels.
        add_norm_penalty : bool, optional
            If the normalization penalty is added to the grouped profiles, by default False. With True the grouped profiles sum up to the total Δχ².
        ax : plt.Axes | Sequence[plt.Axes] | None, optional
            The axes to plot on, by default None, meaning an `AxesGrid` is created and returned.

        Returns
        -------
        AxesGrid
            The `AxesGrid` that is created when `ax` is None.
        """

    @overload
    def plot(
        self,
        parameter: str | Sequence[str] | None = ...,
        profile_groupby: DatasetsGroupBy | None = ...,
        highlight_groups: Hashable | SequenceNotStr[Hashable] | None = ...,
        highlight_important_groups: int | None = ...,
        legend: bool = True,
        kwargs_subplots: dict[str, Any] | None = ...,
        kwargs_chi2_profile_total: dict[str, Any] = {},
        kwargs_chi2_profiles: dict[str, Any] | list[dict[str, Any] | None] = {},
        kwargs_chi2_profiles_not_highlighted: (
            dict[str, Any] | list[dict[str, Any] | None]
        ) = {},
        kwargs_chi2_minimum: dict[str, Any] = {},
        kwargs_legend: dict[str, Any] = {},
        add_norm_penalty: bool = True,
        *,
        ax: None = ...,
    ) -> None:
        """Plot 1D parameter scan(s).

        Parameters
        ----------
        parameter : str | Sequence[str] | None, optional
            The parameter(s) whose scan(s) to plot, by default None, meaning all scanned parameters.
        profile_groupby : DatasetsGroupBy | None, optional
            How to group the profiles, by default None, meaning no grouping. Profiles of data sets in the same group are summed.
        highlight_groups : Hashable | SequenceNotStr[Hashable] | None, optional
            Keys of the groups that are highlighted, by default None, meaning all groups are highlighted. Groups not highlighted are, by default, grayed out.
        highlight_important_groups : int | None, optional
            How many groups with the largest Δχ² to highlight, by default None, meaning all groups are highlighted. The "importance" of a group is determined by the maximum of the absolute Δχ² of the profile.
        legend : bool, optional
            If a legend of the group labels is shown, by default True.
        kwargs_subplots : dict[str, Any], optional
            Keyword arguments to pass to `AxesGrid` in case `ax` is None.
        kwargs_chi2_profile_total : dict[str, Any], optional
            Keyword arguments to pass to `plt.Axes.plot` for the profile of the total Δχ².
        kwargs_chi2_profiles : dict[str, Any] | list[dict[str, Any] | None], optional
            Keyword arguments to pass to `plt.Axes.plot` for the grouped Δχ² profiles. In case `highlight_groups` or `highlight_important_groups` is passed, these are the highlighted profiles.
        kwargs_chi2_profiles_not_highlighted : dict[str, Any] | list[dict[str, Any] | None], optional
            Keyword arguments to pass to `plt.Axes.plot` for the grouped, non-highlighted Δχ² profiles.
        kwargs_chi2_minimum : dict[str, Any], optional
            Keyword arguments to pass to `plt.Axes.plot` for the parameter minimum point shown at Δχ² = 0.
        kwargs_legend : dict[str, Any], optional
            Keyword arguments to pass to `plt.Axes.legend` for the legend of the group labels.
        add_norm_penalty : bool, optional
            If the normalization penalty is added to the grouped profiles, by default False. With True the grouped profiles sum up to the total Δχ².
        ax : plt.Axes | Sequence[plt.Axes] | None, optional
            The axes to plot on, by default None, meaning an `AxesGrid` is created and returned.
        """
        ...

    def plot(
        self,
        parameter: str | Sequence[str] | None = None,
        profile_groupby: DatasetsGroupBy | None = None,
        highlight_groups: Hashable | SequenceNotStr[Hashable] | None = None,
        highlight_important_groups: int | None = None,
        legend: bool = True,
        kwargs_subplots: dict[str, Any] | None = None,
        kwargs_chi2_profile_total: dict[str, Any] = {},
        kwargs_chi2_profiles: dict[str, Any] | list[dict[str, Any] | None] = {},
        kwargs_chi2_profiles_not_highlighted: (
            dict[str, Any] | list[dict[str, Any] | None]
        ) = {},
        kwargs_chi2_minimum: dict[str, Any] = {},
        kwargs_legend: dict[str, Any] = {},
        add_norm_penalty: bool = True,
        *,
        ax: plt.Axes | Sequence[plt.Axes] | None = None,
    ) -> AxesGrid | None:
        """Plot 1D parameter scan(s).

        Parameters
        ----------
        parameter : str | Sequence[str] | None, optional
            The parameter(s) whose scan(s) to plot, by default None, meaning all scanned parameters.
        profile_groupby : DatasetsGroupBy | None, optional
            How to group the profiles, by default None, meaning no grouping. Profiles of data sets in the same group are summed.
        highlight_groups : Hashable | SequenceNotStr[Hashable] | None, optional
            Keys of the groups that are highlighted, by default None, meaning all groups are highlighted. Groups not highlighted are, by default, grayed out.
        highlight_important_groups : int | None, optional
            How many groups with the largest Δχ² to highlight, by default None, meaning all groups are highlighted. The "importance" of a group is determined by the maximum of the absolute Δχ² of the profile.
        legend : bool, optional
            If a legend of the group labels is shown, by default True.
        kwargs_subplots : dict[str, Any], optional
            Keyword arguments to pass to `AxesGrid` in case `ax` is None.
        kwargs_chi2_profile_total : dict[str, Any], optional
            Keyword arguments to pass to `plt.Axes.plot` for the profile of the total Δχ².
        kwargs_chi2_profiles : dict[str, Any] | list[dict[str, Any] | None], optional
            Keyword arguments to pass to `plt.Axes.plot` for the grouped Δχ² profiles. In case `highlight_groups` or `highlight_important_groups` is passed, these are the highlighted profiles.
        kwargs_chi2_profiles_not_highlighted : dict[str, Any] | list[dict[str, Any] | None], optional
            Keyword arguments to pass to `plt.Axes.plot` for the grouped, non-highlighted Δχ² profiles.
        kwargs_chi2_minimum : dict[str, Any], optional
            Keyword arguments to pass to `plt.Axes.plot` for the parameter minimum point shown at Δχ² = 0.
        kwargs_legend : dict[str, Any], optional
            Keyword arguments to pass to `plt.Axes.legend` for the legend of the group labels.
        add_norm_penalty : bool, optional
            If the normalization penalty is added to the grouped profiles, by default False. With True the grouped profiles sum up to the total Δχ².
        ax : plt.Axes | Sequence[plt.Axes] | None, optional
            The axes to plot on, by default None, meaning an `AxesGrid` is created and returned.

        Returns
        -------
        AxesGrid | None
            The `AxesGrid` that is created when `ax` is None, otherwise None.
        """

        if isinstance(ax, plt.Axes):
            ax = [ax]

        if parameter is None:
            parameter = self.profile_params.columns.to_list()
        elif isinstance(parameter, str):
            parameter = [parameter]

        kwargs_subplots_default = {
            "sharey": True,
            "layout": "constrained",
        }
        kwargs_subplots_updated = update_kwargs(
            kwargs_subplots_default, kwargs_subplots
        )

        if ax is None:
            ax_grid = AxesGrid(n_real=len(parameter), **kwargs_subplots_updated)
            ax_parameters = ax_grid.ax_real
        else:
            if len(ax) != len(parameter):
                raise ValueError(f"len(ax) must be {len(parameter)}")

            ax_grid = None
            ax_parameters = np.asarray(ax)

        minimum = self.minimum_params.copy()
        minimum["chi2"] = self.minimum_chi2

        profile_chi2_per_data = self.profile_chi2_per_data
        if add_norm_penalty:
            profile_chi2_per_data = profile_chi2_per_data + self.profile_penalty_per_data

        plot_scan_1d(
            ax=ax_parameters,  # pyright: ignore[reportArgumentType]
            profile_params=self.profile_params,
            profile_chi2_total=self.profile_chi2,
            profile_chi2_per_data=profile_chi2_per_data,
            parameter=parameter,
            profile_groupby=profile_groupby,
            minimum=minimum,
            legend=legend,
            highlight_groups=highlight_groups,
            highlight_important_groups=highlight_important_groups,
            kwargs_chi2_profile_total=kwargs_chi2_profile_total,
            kwargs_chi2_minimum=kwargs_chi2_minimum,
            kwargs_chi2_profiles=kwargs_chi2_profiles,
            kwargs_legend=kwargs_legend,
            kwargs_chi2_profiles_not_highlighted=kwargs_chi2_profiles_not_highlighted,
        )

        if ax_grid is not None:
            ax_grid.prune_labels()

        return ax_grid


class ParameterScan2D(ParameterScan):

    _parameters_scanned: list[tuple[str, str]] | None = None
    _parameters_scanned_indices: dict[tuple[str, str], int] | None = None

    _pattern_all = jaml.Pattern(
        {
            "Chi2Fcn": {"IndexOfInputParams": None, "ParamIndices": None},
            "Scans": {
                "targetDeltaChi2": None,
                "rangeMargin": None,
                "numberOfSteps": None,
                "Chi2AtMinimum": None,
                "ParameterScans2D": {
                    None: {
                        "upperRange1": None,
                        "lowerRange1": None,
                        "upperRange2": None,
                        "lowerRange2": None,
                        "parameterIndex1": None,
                        "parameterIndex2": None,
                        "parameterName1": None,
                        "parameterName2": None,
                        "paramValueInMinimum1": None,
                        "paramValueInMinimum2": None,
                        "ParamValues": None,
                        "Chi2Values": None,
                    }
                },
            },
        }
    )

    def __init__(
        self,
        paths: str | os.PathLike[str] | Sequence[str | os.PathLike[str]],
        cache_path: str | os.PathLike[str] = "./.jaml_cache",
        retain_yaml: bool = False,
    ) -> None:
        super().__init__(paths, cache_path, retain_yaml)

    @override
    def _load_ranges(self) -> None:
        """Initialize `_parameters_scanned`, `_parameters_scanned_indices`, `_range_upper` and `_range_lower`"""

        pattern = jaml.Pattern(
            {
                "Scans": {
                    "ParameterScans2D": {
                        None: {
                            "upperRange1": None,
                            "lowerRange1": None,
                            "upperRange2": None,
                            "lowerRange2": None,
                            "parameterIndex1": None,
                            "parameterIndex2": None,
                            "parameterName1": None,
                            "parameterName2": None,
                            "paramValueInMinimum1": None,
                            "paramValueInMinimum2": None,
                        }
                    }
                }
            }
        )

        yaml = cast(
            dict[str, jaml.YAMLType] | list[tuple[Path, dict[str, jaml.YAMLType]]],
            self._load_yaml(pattern),
        )

        if not isinstance(yaml, list):
            yaml = [(Path(), yaml)]

        param_indices: list[tuple[int, int]] = []
        param_names: list[tuple[str, str]] = []
        param_min: dict[str, float] = {}
        ranges: list[list[tuple[float, float]]] = []
        for y in map(lambda x: x[1], yaml):

            for scan in cast(
                dict[str, dict[str, Any]],
                jaml.nested_get(y, ["Scans", "ParameterScans2D"]),
            ).values():
                param_indices_i = cast(
                    tuple[int, int], (scan["parameterIndex1"], scan["parameterIndex2"])
                )
                param_names_i = cast(
                    tuple[str, str], (scan["parameterName1"], scan["parameterName2"])
                )
                param_min_i = cast(
                    tuple[float, float],
                    (scan["paramValueInMinimum1"], scan["paramValueInMinimum2"]),
                )
                ranges_upper_i = cast(
                    tuple[float, float], (scan["upperRange1"], scan["upperRange2"])
                )
                ranges_lower_i = cast(
                    tuple[float, float], (scan["lowerRange1"], scan["lowerRange2"])
                )

                for i in range(2):
                    if not param_names_i[i] in param_min:
                        param_min[param_names_i[i]] = param_min_i[i]
                    elif param_min[param_names_i[i]] != param_min_i[i]:
                        raise ValueError(
                            f"Multiple minimum values for parameter {param_names_i[i]}"
                        )

                # sort the parameter column levels by the parameter indices
                param_indices_i, param_names_i, ranges_upper_i, ranges_lower_i = zip(
                    *sorted(
                        zip(
                            param_indices_i,
                            param_names_i,
                            ranges_upper_i,
                            ranges_lower_i,
                        ),
                        key=lambda x: x[0],
                    )
                )

                param_indices.append(param_indices_i)
                param_names.append(param_names_i)
                ranges.append(list(zip(ranges_lower_i, ranges_upper_i)))

        assert _all_equal(
            [
                len(param_indices),
                len(param_names),
                len(ranges),
            ]
        )

        for (i1, i2), (p1, p2) in zip(param_indices, param_names):
            # check that the parameter indices match the ones in Chi2Fcn
            for i, p in (i1, p1), (i2, p2):
                if self.parameters_all_indices[p] != i:
                    raise ValueError(
                        f"Parameter index mismatch: {p} is at index {self.parameters_all_indices[p]} in `Scans` but at index {i} in `Chi2Fcn`"
                    )

            # check for duplicates
            if param_indices.count((i1, i2)) > 1:
                raise ValueError(f"Duplicate parameters {(p1, p2)} (index {(i1, i2)})")

        # sort the columns by the parameter indices
        param_indices, param_names, ranges = zip(
            *sorted(
                zip(param_indices, param_names, ranges),
                key=lambda x: x[0],
            )
        )

        self._parameters_scanned = list(param_names)
        self._parameters_scanned_indices = {
            p: i for i, p in enumerate(self._parameters_scanned)
        }
        param_names_flat = sorted(
            set(y for x in param_names for y in x),
            key=lambda x: self.parameters_all_indices[x],
        )
        self._minimum_params = pd.DataFrame([param_min], columns=param_names_flat)
        self._parameters_range = pd.DataFrame(
            np.array([y for x in ranges for y in x]).T,
            columns=pd.MultiIndex.from_tuples(
                [(p1, p2, i) for p1, p2 in param_names for i in range(2)]
            ),
        )

    @override
    def _load_profile(self) -> None:
        """Initialize `_profile_params` and `_profile_chi2`"""

        pattern = jaml.Pattern(
            {
                "Scans": {
                    "ParameterScans2D": {
                        None: {
                            "parameterName1": None,
                            "parameterName2": None,
                            "ParamValues": None,
                            "Chi2Values": None,
                        }
                    }
                }
            }
        )

        yaml = cast(
            dict[str, jaml.YAMLType] | list[tuple[Path, dict[str, jaml.YAMLType]]],
            self._load_yaml(pattern),
        )

        if not isinstance(yaml, list):
            yaml = [(Path(), yaml)]

        params: list[tuple[str, str]] = []
        profile_params: list[list[float]] = []
        profile_chi2: list[list[float]] = []
        for y in map(lambda x: x[1], yaml):

            for scan in cast(
                dict[str, dict[str, Any]],
                jaml.nested_get(y, ["Scans", "ParameterScans2D"]),
            ).values():

                params_i = cast(
                    tuple[str, str], (scan["parameterName1"], scan["parameterName2"])
                )
                profile_params_i = list(
                    map(
                        list,
                        zip(
                            *(
                                y
                                for x in cast(
                                    list[list[list[int]]], scan["ParamValues"]
                                )
                                for y in x
                            )
                        ),
                    )
                )
                profile_chi2_i = [
                    y for x in cast(list[list[float]], scan["Chi2Values"]) for y in x
                ]

                # sort the parameter column levels by the parameter indices
                params_i, profile_params_i = zip(
                    *sorted(
                        zip(params_i, profile_params_i),
                        key=lambda x: self.parameters_all_indices[x[0]],
                    )
                )

                params.append(params_i)
                profile_params.append(profile_params_i)
                profile_chi2.append(profile_chi2_i)

        assert _all_equal([len(params), len(profile_params), len(profile_chi2)])

        # sort the columns by the parameter indices
        params, profile_params, profile_chi2 = zip(
            *sorted(
                zip(params, profile_params, profile_chi2),
                key=lambda x: self.parameters_scanned_indices[x[0]],
            )
        )

        self._profile_params = pd.DataFrame(
            np.array([y for x in profile_params for y in x]).T,
            columns=pd.MultiIndex.from_tuples(
                [(p1, p2, i) for p1, p2 in params for i in range(2)],
                names=("parameter1", "parameter2", "parameter_index"),
            ),
        )
        self._profile_chi2 = pd.DataFrame(
            np.array(profile_chi2).T,
            columns=pd.MultiIndex.from_tuples(
                params, names=("parameter1", "parameter2")
            ),
        )

    @property
    def parameters_scanned(self) -> list[tuple[str, str]]:
        if self._parameters_scanned is None or self._yaml_changed():
            self._load_ranges()

        assert self._parameters_scanned is not None

        return self._parameters_scanned

    @property
    def parameters_scanned_indices(self) -> dict[tuple[str, str], int]:
        if self._parameters_scanned_indices is None or self._yaml_changed():
            self._load_ranges()

        assert self._parameters_scanned_indices is not None

        return self._parameters_scanned_indices

    def plot(
        self,
        ax: plt.Axes | Sequence[plt.Axes],
        parameters: tuple[str, str] | list[tuple[str, str]] | None = None,
        minimum: pd.DataFrame | None = None,
        **kwargs,
    ) -> None:

        if minimum is None:
            minimum = self.minimum_params.copy()
            minimum["chi2"] = self.minimum_chi2

        plot_scan_2d(
            ax=ax,
            profile_params=self.profile_params,
            profile_chi2=self.profile_chi2,
            parameters=parameters,
            minimum=minimum,
            tolerance=self.target_delta_chi2,
            **kwargs,
        )
