"""
Module providing `DictImportExport` and `PandasImportExport` (requiring a
working installation of pandas).
"""

import numpy as np

from .importexport import ImportExport


class DictImportExport(ImportExport):
    """
    An importer/exporter for variables in format of dict of numpy arrays.
    """

    @property
    def name(self):
        return "dict"

    @staticmethod
    def export_data(group, variables, units=True, level=0):
        data = {}
        for var in variables:
            data[var] = np.array(
                group.state(var, use_units=units, level=level + 1),
                copy=True,
                subok=True,
            )
        return data

    @staticmethod
    def import_data(group, data, units=True, level=0):
        for key, value in data.items():
            if group.variables[key].read_only:
                raise TypeError(f"Variable {key} is read-only.")
            group.state(key, use_units=units, level=level + 1)[:] = value


class PandasImportExport(ImportExport):
    """
    An importer/exporter for variables in pandas DataFrame format.
    """

    @property
    def name(self):
        return "pandas"

    @staticmethod
    def export_data(group, variables, units=True, level=0):
        # pandas is not a default brian2 dependency, only import it here
        try:
            import pandas as pd
        except ImportError as ex:
            raise ImportError(
                "Exporting to pandas needs a working installation"
                " of pandas. Importing pandas failed. "
            ) from ex
        if units:
            raise NotImplementedError(
                "Units not supported when exporting to pandas data frame"
            )
        # we take advantage of the already implemented exporter
        data = DictImportExport.export_data(group, variables, units=units, level=level)
        pandas_data = pd.DataFrame(data)
        return pandas_data

    @staticmethod
    def import_data(group, data, units=True, level=0):
        if units:
            raise NotImplementedError(
                "Units not supported when importing from pandas data frame"
            )
        for colname in data.columns:
            if group.variables[colname].read_only:
                raise TypeError(f"Variable '{colname}' is read-only.")
            # Convert each column on its own to keep its data type
            values = data[colname].to_numpy()
            if group.variables.indices[colname] == "0":
                # Shared variables, and variables linked to a single neuron: the
                # export repeats their value in each row
                if data[colname].nunique(dropna=False) != 1:
                    raise ValueError(
                        f"Variable '{colname}' has a single value, its column has "
                        "to contain the same value in each row."
                    )
                values = values[0]
            state = group.state(colname, use_units=units, level=level + 1)
            state[:] = values
