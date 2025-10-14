"""Object-oriented, stateful labware representations."""


import copy
import logging
import warnings
from typing import Dict, List, Literal, Mapping, Optional, Self, Sequence, Tuple, Union

import numpy as np

import robotools
from robotools.liquidhandling.composition import (
    combine_composition,
    get_initial_composition,
    get_trough_component_names,
)
from robotools.liquidhandling.exceptions import (
    VolumeOverflowError,
    VolumeUnderflowError,
    VolumeUnderflowWarning,
)

_log = logging.getLogger(__name__)


class Labware:
    """Represents an array of liquid cavities."""

    @property
    def history(self) -> List[Tuple[Optional[str], np.ndarray]]:
        """List of label/volumes history."""
        return list(zip(self._labels, self._history))

    @property
    def report(self) -> str:
        """A printable report of the labware history."""
        report = self.name
        for label, state in self.history:
            if label:
                report += f"\n{label}"
            report += f"\n{np.round(state, decimals=1)}"
            report += "\n"
        return report

    @property
    def volumes(self) -> np.ndarray:
        """Current volumes in the labware."""
        return self._volumes.copy()

    @property
    def wells(self) -> np.ndarray:
        """Array of well ids."""
        return self._wells

    @property
    def indices(self) -> Dict[str, Tuple[int, int]]:
        """Mapping of well-ids to numpy indices."""
        return self._indices

    @property
    def n_rows(self) -> int:
        return len(self.row_ids)

    @property
    def n_columns(self) -> int:
        return len(self.column_ids)

    @property
    def shape(self) -> Tuple[int, int]:
        """Number of rows and columns."""
        return self.wells.shape

    @property
    def is_trough(self) -> bool:
        return self.virtual_rows != None

    @property
    def composition(self) -> Dict[str, np.ndarray]:
        """Relative composition of the liquids.

        This dictionary maps liquid names (keys) to arrays of relative amounts in each well.
        """
        return self._composition

    def __init__(
        self,
        name: str,
        rows: int,
        columns: int,
        *,
        min_volume: float,
        max_volume: float,
        initial_volumes: Optional[Union[float, np.ndarray]] = None,
        virtual_rows: Optional[int] = None,
        component_names: Optional[Mapping[str, Optional[str]]] = None,
    ) -> None:
        """Creates a `Labware` object.

        Parameters
        ----------
        name : str
            Label that the labware is identified by.
        rows : int
            Number of rows in the labware
        columns : int
            Number of columns in the labware
        min_volume : float
            Filling volume that must remain after an aspirate operation.
        max_volume : float
            Maximum volume that must not be exceeded after a dispense.
        initial_volumes : float, array-like, optional
            Initial filling volume of the wells (default: 0)
        virtual_rows : int, optional
            When specified to a positive number, the `Labware` is treated as a trough.
            Must be used in combination with `rows=1`.
            For example: A `Labware` with virtual rows can be accessed with 6 Tips,
            but has just one row in the `volumes` array.
        component_names : dict, optional
            A dictionary that names the content of non-empty real wells for composition tracking.
        """
        # sanity checking
        if not isinstance(rows, int) or rows < 1:
            raise ValueError(f"Invalid rows: {rows}")
        if not isinstance(columns, int) or columns < 1:
            raise ValueError(f"Invalid columns: {columns}")
        if min_volume is None or min_volume < 0:
            raise ValueError(f"Invalid min_volume: {min_volume}")
        if max_volume is None or max_volume <= min_volume:
            raise ValueError(f"Invalid max_volume: {max_volume}")
        if virtual_rows is not None and rows != 1:
            raise ValueError("When using virtual_rows, the number of rows must be == 1")
        if virtual_rows is not None and virtual_rows < 1:
            raise ValueError(f"Invalid virtual_rows: {virtual_rows}")
        if virtual_rows and not isinstance(self, Trough):
            warnings.warn(
                "Troughs should be created with the robotools.Trough class.",
                UserWarning,
                stacklevel=2,
            )

        # explode convenience parameters
        if initial_volumes is None:
            initial_volumes = 0
        initial_volumes = np.array(initial_volumes)
        if initial_volumes.shape == ():
            initial_volumes = np.full((rows, columns), initial_volumes)
        else:
            initial_volumes = initial_volumes.reshape((rows, columns))
        assert initial_volumes.shape == (
            rows,
            columns,
        ), f"Invalid shape of initial_volumes: {initial_volumes.shape}"
        if np.any(initial_volumes < 0):
            raise ValueError("initial_volume cannot be negative")
        if np.any(initial_volumes > max_volume):
            raise ValueError("initial_volume cannot be above max_volume")

        # initialize properties
        self.name = name
        self.row_ids = tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ"[: rows if not virtual_rows else virtual_rows])
        self.column_ids = list(range(1, columns + 1))
        self.min_volume = min_volume
        self.max_volume = max_volume
        self.virtual_rows = virtual_rows

        # generate arrays/mappings of well ids
        self._initialize_wells_indices()

        # initialize state variables
        self._volumes = initial_volumes.copy().astype(float)
        self._history: List[np.ndarray] = [self.volumes]
        self._labels: List[Optional[str]] = ["initial"]
        self._composition = get_initial_composition(
            name,
            real_wells=self.wells[[0], :] if virtual_rows else self.wells,
            component_names=component_names or {},
            initial_volumes=initial_volumes,
        )
        super().__init__()

    def _initialize_wells_indices(self):
        # generate arrays/mappings of well ids
        self._wells = np.array([[f"{row}{column:02d}" for column in self.column_ids] for row in self.row_ids])
        if self.virtual_rows is None:
            self._indices = {
                f"{row}{column:02d}": (r, c)
                for r, row in enumerate(self.row_ids)
                for c, column in enumerate(self.column_ids)
            }
        else:
            self._indices = {
                f"{vrow}{column:02d}": (0, c)
                for vr, vrow in enumerate(self.row_ids)
                for c, column in enumerate(self.column_ids)
            }

    def __getitem__(self, key):
        """
        Returns a view on the labware.

        Parameters
        ----------
        key : string, slice
            Indication of which wells to include in the view
            options: ["A01"], ["B03":"D05"], [3:5, 1:6]

        Returns
        -------
        view : Labware
            view of the labware, shares volume, composition and history with the original

        """

        # Handle single well access (e.g., labware["A1"])
        if isinstance(key, str):
            r, c = self.indices[key]
            return self._create_sliced_labware(slice(r, r + 1), slice(c, c + 1))

        # Handle key slices (e.g. labware["A1":"C5"])
        if isinstance(key, slice):
            if key.start is None:
                start_row = 0
                start_col = 0
            else:
                start_row, start_col = self.indices[key.start]
            if key.stop is None:
                end_row, end_col = self.n_columns, self.n_rows
            else:
                end_row, end_col = self.indices[key.stop]
                end_row += 1
                end_col += 1
            return self._create_sliced_labware(slice(start_row, end_row), slice(start_col, end_col))

        # Handle 2D slicing (e.g., labware[0:2, 1:3])
        if isinstance(key, tuple):
            return self._create_sliced_labware(key[0], key[1])

        raise TypeError(f"Invalid key type: {type(key)}")

    def __setitem__(self, key, rhs):
        pass  # can be ignored since slicing generates shallow copy
        # self._volumes are shared between parent and view

    def __iadd__(self, rhs: Union["Labware", "robotools.Transfer"]) -> "Labware":
        """Add liquid from source or execute transfer operation. Only works in worklist context.

        Parameters
        ----------
        rhs : Labware or Transfer
            - If Labware: transfers all volumes from the source labware
            - If Transfer: executes the transfer operation to this labware

        Returns
        -------
        Labware
            Returns self after performing the addition

        Raises
        ------
        RuntimeError
            If no active worklist is available
        TypeError
            If rhs is not a supported type
        """
        worklist = robotools.BaseWorklist._worklist
        if worklist is None:
            raise RuntimeError("No active worklist available. Use a worklist context.")

        if isinstance(rhs, robotools.Transfer):
            # Execute the transfer to this labware (all wells)
            rhs.execute(self)
        elif isinstance(rhs, robotools.Labware):
            # Transfer all volumes from source labware
            worklist.transfer(
                rhs,
                rhs.wells,
                self,
                self.wells,
                rhs.volumes,
            )
        else:
            raise TypeError(f"Unsupported type for += operation: {type(rhs)}")

        return self

    def __mul__(self, other: Union[int, float, np.ndarray]) -> "robotools.Transfer":
        """Handles multiplication with scalar or array from left.

        Returns:
            A single Transfer instance representing the entire operation
        """
        transfer = robotools.Transfer()
        if isinstance(other, (int, float, np.ndarray)):
            return transfer.add_transfer(self, other)
        else:
            raise TypeError(f"Unsupported type for multiplication: {type(other)}")

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        """
        Handles multiplication by array from right.
        """
        if ufunc == np.multiply:
            # inputs[0] is the np.ndarray, inputs[1] is self
            arr, obj = inputs
            # Implement your custom logic here
            result = self.__mul__(arr)
            return result
        else:
            # Fall back to default behavior for other operations
            return NotImplemented

    def __rmul__(self, volume: Union[int, float]) -> "robotools.Transfer":
        """
        Multiplies labware by a scalar from right.
        """
        return self.__mul__(volume)

    def _create_sliced_labware(self, rows, columns) -> Self:
        """Returns new labware based on slices or ints"""
        view = copy.copy(self)

        view.row_ids = as_list(self.row_ids, rows)
        view.column_ids = as_list(self.column_ids, columns)
        delta_row = 1 if type(rows) is int else rows.stop - rows.start

        # Ensure rows and columns are slices (not integers)
        if isinstance(rows, int):
            rows = slice(rows, rows + 1)
        if isinstance(columns, int):
            columns = slice(columns, columns + 1)

        if self.virtual_rows:
            view.virtual_rows = delta_row
            view._volumes = self._volumes[0, columns]
        else:
            view._volumes = self._volumes[rows, columns]
        view._initialize_wells_indices()
        view._composition = {}
        for well in view.wells:
            idx = self.indices[well[0]]
            well_comp = {k: f for k, f in self.composition.items() if f[idx] > 0}
            view._composition.update(well_comp)

        return view

    def get_well_composition(self, well: str) -> Dict[str, float]:
        """Retrieves the relative composition of a well.

        Parameters
        ----------
        well : str
            ID of the well for which to retrieve the composition.

        Returns
        -------
        composition : dict
            Keys: liquid names
            Values: relative amount
        """
        if self._composition is None:
            return None
        idx = self.indices[well]
        well_comp = {k: f[idx] for k, f in self.composition.items() if f[idx] > 0}
        return well_comp

    def add(
        self,
        wells: Union[str, Sequence[str], np.ndarray],
        volumes: Union[float, Sequence[float], np.ndarray],
        label: Optional[str] = None,
        compositions: Optional[Sequence[Optional[Mapping[str, float]]]] = None,
    ) -> None:
        """Adds volumes to wells.

        Parameters
        ----------
        wells : iterable of str
            Well ids
        volumes : float, iterable of float
            Scalar or iterable of volumes
        label : str
            Description of the operation
        compositions : iterable
            List of composition dictionaries ({ name : relative amount })
        """
        wells = np.array(wells).flatten("F")
        volumes = np.array(volumes).flatten("F")
        if len(volumes) == 1:
            volumes = np.repeat(volumes, len(wells))
        assert len(volumes) == len(wells), "Number of volumes must equal the number of wells"
        assert np.all(volumes >= 0), "Volumes must be positive or zero."
        if compositions is not None:
            assert len(compositions) == len(
                wells
            ), "Well compositions must be given for either all or none of the wells."
        else:
            compositions = [None] * len(wells)

        for well, volume, composition in zip(wells, volumes, compositions):
            idx = self.indices[well]
            v_original = self._volumes[idx]
            v_new = v_original + volume

            if v_new > self.max_volume:
                raise VolumeOverflowError(self.name, well, v_original, volume, self.max_volume, label)

            self._volumes[idx] = v_new

            if composition is not None and self._composition is not None:
                assert isinstance(composition, dict), "Well compositions must be given as dicts"
                # update the volumentric composition for this well
                original_composition = self.get_well_composition(well)
                new_composition = combine_composition(v_original, original_composition, volume, composition)
                if new_composition is None:
                    continue
                for k, f in new_composition.items():
                    if not k in self._composition:
                        # a new liquid is being added
                        self._composition[k] = np.zeros_like(self.volumes)
                    self._composition[k][idx] = f

        self.log(label)
        return

    def remove(
        self,
        wells: Union[str, Sequence[str], np.ndarray],
        volumes: Union[float, Sequence[float], np.ndarray],
        label: Optional[str] = None,
        *,
        on_underflow: Literal["debug", "warn", "raise"] = "raise",
    ) -> list[float]:
        """Removes volumes from wells.

        Parameters
        ----------
        wells : iterable of str
            Well ids
        volumes : float, iterable of float
            Scalar or iterable of volumes
        label : str
            Description of the operation
        on_underflow
            What to do about volume underflows (going below ``vmin``) in non-empty wells.

            Options:

            - ``"debug"`` mentions the underflowing wells in a log message at DEBUG level.
            - ``"warn"`` emits an :class:`~robotools.liquidhandling.exceptions.VolumeUnderflowWarning`. This `can be captured in unit tests <https://docs.pytest.org/en/stable/how-to/capture-warnings.html#additional-use-cases-of-warnings-in-tests>`_.
            - ``"raise"`` raises a :class:`~robotools.liquidhandling.exceptions.VolumeUnderflowError` about underflowing wells.

        Returns
        -------
        vaspirated
            List of aspirated volumes according to previous filling volume and minima.
        """
        wells = np.array(wells).flatten("F")
        volumes = np.array(volumes).flatten("F")
        if len(volumes) == 1:
            volumes = np.repeat(volumes, len(wells))
        assert len(volumes) == len(wells), "Number of volumes must number of wells"
        assert np.all(volumes >= 0), "Volumes must be positive or zero."
        vaspirated = []
        for well, volume in zip(wells, volumes):
            idx = self.indices[well]
            v_original = self._volumes[idx]
            v_new = v_original - volume

            if v_new < self.min_volume:
                msg = f'Too little volume in "{self.name}".{well}: {v_original} - {volume} < {self.min_volume} in step {label}'
                match on_underflow:
                    case "debug":
                        _log.debug(msg)
                    case "warn":
                        warnings.warn(msg, VolumeUnderflowWarning, stacklevel=2)
                    case "raise" | _:
                        raise VolumeUnderflowError(
                            self.name, well, v_original, volume, self.min_volume, label
                        )
                volume = v_original - self.min_volume
            self._volumes[idx] -= volume
            vaspirated.append(volume)
        self.log(label)
        return vaspirated

    def log(self, label: Optional[str]) -> None:
        """Logs the current volumes to the history.

        Parameters
        ----------
        label : str
            A label to insert in the history.
        """
        self._history.append(self.volumes)
        self._labels.append(label)
        return

    def condense_log(self, n: int, label: Optional[str] = "last") -> None:
        """Condense the last n log entries.

        Parameters
        ----------
        n : int
            Number of log entries to condense
        label : str
            'first', 'last' or label of the condensed entry (default: label of the last entry in the condensate)
        """
        if label == "first":
            label = self._labels[len(self._labels) - n]
        if label == "last":
            label = self._labels[-1]
        state = self._history[-1]
        # cut away the history
        self._labels = self._labels[:-n]
        self._history = self._history[:-n]
        # append the last state
        self._labels.append(label)
        self._history.append(state)
        return

    def __repr__(self) -> str:
        return f"{self.name}\n{np.round(self.volumes, decimals=1)}"

    def __str__(self) -> str:
        return self.__repr__()


class Trough(Labware):
    """Special type of labware that can be accessed by many pipette tips in parallel."""

    def __init__(
        self,
        name: str,
        virtual_rows: int,
        columns: int,
        *,
        min_volume: float,
        max_volume: float,
        initial_volumes: Union[float, Sequence[float], np.ndarray] = 0,
        column_names: Optional[Sequence[Optional[str]]] = None,
    ) -> None:
        """Creates a `Labware` object.

        Parameters
        ----------
        name : str
            Label that the labware is identified by.
        virtual_rows : int, optional
            Number of tips that may access the trough in parallel.
            For example: A `Labware` with virtual rows can be accessed with 6 Tips,
            but has just one row in the `volumes` array.
        columns : int
            Number of columns in the labware
        min_volume : float
            Filling volume that must remain after an aspirate operation.
        max_volume : float
            Maximum volume that must not be exceeded after a dispense.
        initial_volumes : float, array-like, optional
            Initial filling volume of the wells (default: 0)
        column_names : array-like, optional
            A list/tuple of names for the column-wise contents of the troughs.
            If provided, these names are used for composition tracking.
        """
        # Convert lazily scalar-valued parameters to lists
        if column_names is None:
            column_names = [None] * columns
        if isinstance(column_names, str):
            column_names = [column_names]

        if isinstance(initial_volumes, (int, float)):
            initial_volumes = [initial_volumes] * columns

        # Determine component names with a different default pattern compared to Labware
        component_names = get_trough_component_names(name, columns, column_names, initial_volumes)

        super().__init__(
            name=name,
            rows=1,
            columns=columns,
            min_volume=min_volume,
            max_volume=max_volume,
            initial_volumes=initial_volumes,
            virtual_rows=virtual_rows,
            component_names=component_names,
        )


def as_list(lst, key):
    if isinstance(key, int):
        return [lst[key]]
    elif isinstance(key, slice):
        return lst[key]
    else:
        raise TypeError("Index must be an int or a slice")
